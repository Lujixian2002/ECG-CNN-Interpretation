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


def _extract_beats_from_record(
    dataset_dir: Path,
    record_name: str,
    window_size: int,
    pre_r_ratio: float,
    lead_index: int,
    include_q_class: bool,
) -> Dict[str, np.ndarray]:
    record_path = dataset_dir / record_name
    record = wfdb.rdrecord(str(record_path), channels=[lead_index])
    annotation = wfdb.rdann(str(record_path), "atr")

    signal = record.p_signal[:, 0].astype(np.float32)
    pre_r = int(window_size * pre_r_ratio)
    post_r = window_size - pre_r

    beats = []
    labels = []
    rows = []

    for sample, symbol in zip(annotation.sample, annotation.symbol):
        aami_label = AAMI_MAP.get(symbol)
        if aami_label is None:
            continue
        if not include_q_class and aami_label == "Q":
            continue
        start = sample - pre_r
        end = sample + post_r
        if start < 0 or end > len(signal):
            continue
        beat = signal[start:end]
        if beat.shape[0] != window_size:
            continue
        beats.append(beat)
        labels.append(AAMI_INDEX[aami_label])
        rows.append(
            {
                "record": record_name,
                "sample": int(sample),
                "symbol": symbol,
                "aami_label": aami_label,
                "start": int(start),
                "end": int(end),
            }
        )

    if not beats:
        return {
            "beats": np.empty((0, window_size), dtype=np.float32),
            "labels": np.empty((0,), dtype=np.int64),
            "metadata": np.empty((0,), dtype=object),
        }

    beats_array = np.stack(beats).astype(np.float32)
    beats_array = (beats_array - beats_array.mean(axis=1, keepdims=True)) / (
        beats_array.std(axis=1, keepdims=True) + 1e-6
    )
    metadata = np.array(rows, dtype=object)
    return {
        "beats": beats_array,
        "labels": np.asarray(labels, dtype=np.int64),
        "metadata": metadata,
    }


def prepare_processed_dataset(config: DatasetConfig) -> Dict[str, Path]:
    dataset_dir = ensure_dataset_downloaded(Path(config.root_dir), config.dataset_name)
    processed_dir = Path(config.processed_dir) / f"{config.dataset_name}_{config.split_name}_w{config.window_size}"
    processed_dir.mkdir(parents=True, exist_ok=True)

    split_records = get_split_records(config.split_name)
    manifest = {
        "dataset_name": config.dataset_name,
        "split_name": config.split_name,
        "window_size": config.window_size,
        "pre_r_ratio": config.pre_r_ratio,
        "lead_index": config.lead_index,
        "include_q_class": config.include_q_class,
        "labels": AAMI_LABELS if config.include_q_class else AAMI_LABELS[:-1],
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
        metadata_rows: List[dict] = []

        for record_name in tqdm(records, desc=f"Preparing {split}", leave=False):
            record_data = _extract_beats_from_record(
                dataset_dir=dataset_dir,
                record_name=record_name,
                window_size=config.window_size,
                pre_r_ratio=config.pre_r_ratio,
                lead_index=config.lead_index,
                include_q_class=config.include_q_class,
            )
            beat_batches.append(record_data["beats"])
            label_batches.append(record_data["labels"])
            metadata_rows.extend(record_data["metadata"].tolist())

        beats = np.concatenate(beat_batches, axis=0)
        labels = np.concatenate(label_batches, axis=0)
        np.savez_compressed(split_path, beats=beats, labels=labels)
        pd.DataFrame(metadata_rows).to_csv(meta_path, index=False)
        outputs[split] = split_path

    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return outputs
