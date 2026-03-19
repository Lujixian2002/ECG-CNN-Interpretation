from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

AAMI_LABELS = ["N", "S", "V", "F", "Q"]
AAMI_INDEX = {label: idx for idx, label in enumerate(AAMI_LABELS)}

AAMI_MAP = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    ".": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "!": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

PACED_RECORDS = {"102", "104", "107", "217"}

DE_CHAZAL_DS1 = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
]
DE_CHAZAL_DS2 = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
]
DE_CHAZAL_TRAIN = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122"]
DE_CHAZAL_VAL = ["124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]


def get_active_labels(include_q_class: bool = True, include_f_class: bool = True) -> list[str]:
    labels = ["N", "S", "V"]
    if include_f_class:
        labels.append("F")
    if include_q_class:
        labels.append("Q")
    return labels


@dataclass
class DatasetConfig:
    root_dir: str
    processed_dir: str
    dataset_name: str
    split_name: str
    window_size: int
    pre_r_ratio: float
    lead_index: int
    sampling_rate: int
    include_q_class: bool
    include_f_class: bool = True
    segmentation_mode: str = "fixed"
    rr_feature_mode: str = "none"


def get_split_records(split_name: str) -> Dict[str, List[str]]:
    if split_name != "de_chazal":
        raise ValueError(f"Unsupported split scheme: {split_name}")
    return {
        "train": DE_CHAZAL_TRAIN,
        "val": DE_CHAZAL_VAL,
        "test": DE_CHAZAL_DS2,
        "all_train_records": DE_CHAZAL_DS1,
    }


def ensure_dataset_downloaded(root_dir: Path, dataset_name: str) -> Path:
    dataset_dir = root_dir / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    if not any(dataset_dir.glob("*.hea")):
        wfdb.dl_database(dataset_name, dl_dir=str(dataset_dir))
    return dataset_dir


def _resample_segment(segment: np.ndarray, target_size: int) -> np.ndarray:
    source_positions = np.linspace(0.0, 1.0, num=len(segment), dtype=np.float32)
    target_positions = np.linspace(0.0, 1.0, num=target_size, dtype=np.float32)
    return np.interp(target_positions, source_positions, segment).astype(np.float32)


def _compute_rr_features(
    valid_annotations: list[tuple[int, str]],
    beat_index: int,
    sampling_rate: int,
) -> np.ndarray:
    samples = [sample for sample, _ in valid_annotations]
    sample = samples[beat_index]
    prev_sample = samples[beat_index - 1] if beat_index > 0 else None
    next_sample = samples[beat_index + 1] if beat_index + 1 < len(samples) else None

    pre_rr = sample - prev_sample if prev_sample is not None else None
    post_rr = next_sample - sample if next_sample is not None else None
    if pre_rr is None and post_rr is None:
        raise ValueError("RR features require at least one neighboring beat")
    if pre_rr is None:
        pre_rr = post_rr
    if post_rr is None:
        post_rr = pre_rr

    rr_intervals = np.diff(samples)
    start = max(0, beat_index - 5)
    end = min(len(samples) - 1, beat_index + 5)
    local_pool = rr_intervals[start:end]
    if len(local_pool) == 0:
        local_mean_rr = float((pre_rr + post_rr) / 2.0)
    else:
        local_mean_rr = float(np.mean(local_pool))

    pre_rr_sec = float(pre_rr / sampling_rate)
    post_rr_sec = float(post_rr / sampling_rate)
    local_mean_rr_sec = float(local_mean_rr / sampling_rate)
    relative_rr = float(pre_rr / max(local_mean_rr, 1e-6))
    return np.asarray([pre_rr_sec, post_rr_sec, local_mean_rr_sec, relative_rr], dtype=np.float32)


def _extract_beats_from_record(
    dataset_dir: Path,
    record_name: str,
    window_size: int,
    pre_r_ratio: float,
    lead_index: int,
    include_q_class: bool,
    include_f_class: bool,
    segmentation_mode: str,
    sampling_rate: int,
    rr_feature_mode: str,
) -> Dict[str, np.ndarray]:
    record_path = dataset_dir / record_name
    record = wfdb.rdrecord(str(record_path), channels=[lead_index])
    annotation = wfdb.rdann(str(record_path), "atr")

    signal = record.p_signal[:, 0].astype(np.float32)
    beats = []
    labels = []
    rr_features = []
    rows = []
    active_labels = get_active_labels(include_q_class=include_q_class, include_f_class=include_f_class)
    label_to_index = {label: idx for idx, label in enumerate(active_labels)}
    valid_annotations = [
        (int(sample), symbol)
        for sample, symbol in zip(annotation.sample, annotation.symbol)
        if AAMI_MAP.get(symbol) in label_to_index
    ]

    for idx, (sample, symbol) in enumerate(valid_annotations):
        aami_label = AAMI_MAP.get(symbol)
        if segmentation_mode == "fixed":
            pre_r = int(window_size * pre_r_ratio)
            post_r = window_size - pre_r
            start = sample - pre_r
            end = sample + post_r
            r_position = pre_r
        elif segmentation_mode == "adaptive_rr":
            prev_sample = valid_annotations[idx - 1][0] if idx > 0 else None
            next_sample = valid_annotations[idx + 1][0] if idx + 1 < len(valid_annotations) else None
            prev_rr = sample - prev_sample if prev_sample is not None else None
            next_rr = next_sample - sample if next_sample is not None else None
            if prev_rr is None and next_rr is None:
                continue
            if prev_rr is None:
                prev_rr = next_rr
            if next_rr is None:
                next_rr = prev_rr
            pre_span = max(int(prev_rr * pre_r_ratio), 1)
            post_span = max(int(next_rr * (1.0 - pre_r_ratio)), 1)
            start = sample - pre_span
            end = sample + post_span
            raw_length = end - start
            if raw_length < 2:
                continue
            r_position = int(round(((sample - start) / (raw_length - 1)) * (window_size - 1)))
        else:
            raise ValueError(f"Unsupported segmentation mode: {segmentation_mode}")
        if start < 0 or end > len(signal):
            continue
        beat = signal[start:end]
        if segmentation_mode == "fixed":
            if beat.shape[0] != window_size:
                continue
            beat_resampled = beat
        else:
            beat_resampled = _resample_segment(beat, window_size)
        if beat_resampled.shape[0] != window_size:
            continue
        beats.append(beat_resampled)
        labels.append(label_to_index[aami_label])
        if rr_feature_mode == "basic":
            beat_rr_features = _compute_rr_features(valid_annotations, idx, sampling_rate)
            rr_features.append(beat_rr_features)
        elif rr_feature_mode != "none":
            raise ValueError(f"Unsupported RR feature mode: {rr_feature_mode}")
        rows.append(
            {
                "record": record_name,
                "sample": int(sample),
                "symbol": symbol,
                "aami_label": aami_label,
                "start": int(start),
                "end": int(end),
                "raw_segment_length": int(end - start),
                "r_position": int(r_position),
                "segmentation_mode": segmentation_mode,
            }
        )

    if not beats:
        return {
            "beats": np.empty((0, window_size), dtype=np.float32),
            "labels": np.empty((0,), dtype=np.int64),
            "rr_features": np.empty((0, 4), dtype=np.float32),
            "metadata": np.empty((0,), dtype=object),
        }

    beats_array = np.stack(beats).astype(np.float32)
    beats_array = (beats_array - beats_array.mean(axis=1, keepdims=True)) / (
        beats_array.std(axis=1, keepdims=True) + 1e-6
    )
    metadata = np.array(rows, dtype=object)
    rr_feature_array = (
        np.stack(rr_features).astype(np.float32)
        if rr_features
        else np.empty((len(beats_array), 0), dtype=np.float32)
    )
    return {
        "beats": beats_array,
        "labels": np.asarray(labels, dtype=np.int64),
        "rr_features": rr_feature_array,
        "metadata": metadata,
    }


def prepare_processed_dataset(config: DatasetConfig) -> Dict[str, Path]:
    dataset_dir = ensure_dataset_downloaded(Path(config.root_dir), config.dataset_name)
    processed_name = f"{config.dataset_name}_{config.split_name}_{config.segmentation_mode}_w{config.window_size}"
    if config.rr_feature_mode != "none":
        processed_name = f"{processed_name}_rr{config.rr_feature_mode}"
    active_labels = get_active_labels(
        include_q_class=config.include_q_class,
        include_f_class=config.include_f_class,
    )
    if active_labels != AAMI_LABELS:
        processed_name = f"{processed_name}_{''.join(active_labels)}"
    processed_dir = Path(config.processed_dir) / processed_name
    processed_dir.mkdir(parents=True, exist_ok=True)

    split_records = get_split_records(config.split_name)
    manifest = {
        "dataset_name": config.dataset_name,
        "split_name": config.split_name,
        "window_size": config.window_size,
        "pre_r_ratio": config.pre_r_ratio,
        "segmentation_mode": config.segmentation_mode,
        "rr_feature_mode": config.rr_feature_mode,
        "lead_index": config.lead_index,
        "include_q_class": config.include_q_class,
        "include_f_class": config.include_f_class,
        "labels": active_labels,
        "records": split_records,
        "excluded_paced_records": sorted(PACED_RECORDS),
    }

    outputs: Dict[str, Path] = {}
    effective_records = {
        split: [record for record in records if record not in PACED_RECORDS]
        for split, records in split_records.items()
        if split in {"train", "val", "test"}
    }

    for split, records in effective_records.items():
        split_path = processed_dir / f"{split}.npz"
        meta_path = processed_dir / f"{split}_metadata.csv"
        if split_path.exists() and meta_path.exists():
            outputs[split] = split_path
            continue

        beat_batches = []
        label_batches = []
        rr_feature_batches = []
        metadata_rows: List[dict] = []

        for record_name in tqdm(records, desc=f"Preparing {split}", leave=False):
            record_data = _extract_beats_from_record(
                dataset_dir=dataset_dir,
                record_name=record_name,
                window_size=config.window_size,
                pre_r_ratio=config.pre_r_ratio,
                lead_index=config.lead_index,
                include_q_class=config.include_q_class,
                include_f_class=config.include_f_class,
                segmentation_mode=config.segmentation_mode,
                sampling_rate=config.sampling_rate,
                rr_feature_mode=config.rr_feature_mode,
            )
            beat_batches.append(record_data["beats"])
            label_batches.append(record_data["labels"])
            rr_feature_batches.append(record_data["rr_features"])
            metadata_rows.extend(record_data["metadata"].tolist())

        beats = np.concatenate(beat_batches, axis=0)
        labels = np.concatenate(label_batches, axis=0)
        rr_feature_array = np.concatenate(rr_feature_batches, axis=0)
        np.savez_compressed(split_path, beats=beats, labels=labels, rr_features=rr_feature_array)
        pd.DataFrame(metadata_rows).to_csv(meta_path, index=False)
        outputs[split] = split_path

    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return outputs
