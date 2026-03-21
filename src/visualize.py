from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.mitbih import get_active_labels
from src.train import build_model
from src.utils import ensure_dir


def load_checkpoint(checkpoint_path: Path) -> tuple[torch.nn.Module, Dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def load_split(processed_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, pd.DataFrame]:
    data = np.load(processed_dir / f"{split}.npz")
    metadata = pd.read_csv(processed_dir / f"{split}_metadata.csv")
    rr_features = data["rr_features"] if "rr_features" in data and data["rr_features"].shape[1] > 0 else None
    return data["beats"], data["labels"], rr_features, metadata


def load_label_names(processed_dir: Path, config: Dict) -> list[str]:
    manifest_path = processed_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if "labels" in manifest and isinstance(manifest["labels"], list):
            return manifest["labels"]
    data_cfg = config.get("data", {})
    return get_active_labels(
        include_q_class=data_cfg.get("include_q_class", True),
        include_f_class=data_cfg.get("include_f_class", True),
    )


def select_example(labels: np.ndarray, target_label: Optional[str], sample_index: Optional[int], label_names: list[str]) -> int:
    if sample_index is not None:
        return sample_index
    if target_label is None:
        return 0
    if target_label not in label_names:
        raise ValueError(f"Unknown target label {target_label}; expected one of {label_names}")
    label_index = label_names.index(target_label)
    matches = np.where(labels == label_index)[0]
    if len(matches) == 0:
        raise ValueError(f"No sample found for class {target_label}")
    return int(matches[0])


def upsample_attention(weights: np.ndarray, target_length: int) -> np.ndarray:
    x_src = np.linspace(0, 1, num=len(weights))
    x_dst = np.linspace(0, 1, num=target_length)
    return np.interp(x_dst, x_src, weights)


def render_comparison(
    baseline_model: Optional[torch.nn.Module],
    attention_model: Optional[torch.nn.Module],
    beats: np.ndarray,
    labels: np.ndarray,
    rr_features: np.ndarray | None,
    metadata: pd.DataFrame,
    output_dir: Path,
    target_label: Optional[str],
    sample_index: Optional[int],
    label_names: list[str],
) -> None:
    idx = select_example(labels, target_label, sample_index, label_names)
    beat = beats[idx]
    label = label_names[int(labels[idx])]
    meta = metadata.iloc[idx].to_dict()
    x = torch.tensor(beat, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    rr_tensor = None
    if rr_features is not None:
        rr_tensor = torch.tensor(rr_features[idx], dtype=torch.float32).unsqueeze(0)

    baseline_out = baseline_model(x, rr_features=rr_tensor) if baseline_model is not None else None
    attention_out = attention_model(x, rr_features=rr_tensor) if attention_model is not None else None

    fig, axes = plt.subplots(5, 1, figsize=(12, 17), constrained_layout=True)
    axes[0].plot(beat, color="#1f3c88", linewidth=1.5)
    r_position = meta.get("r_position")
    if r_position is not None and not pd.isna(r_position):
        axes[0].axvline(float(r_position), color="#b22222", linestyle="--", linewidth=1.0)
    axes[0].set_title(f"Waveform | label={label} | record={meta['record']} | symbol={meta['symbol']}")
    axes[0].set_xlabel("Samples")
    axes[0].set_ylabel("Normalized amplitude")

    if baseline_out is not None:
        fmap = baseline_out["feature_maps"][-1][0].detach().numpy()
        for channel in range(min(6, fmap.shape[0])):
            axes[1].plot(fmap[channel], linewidth=1.0, alpha=0.8)
        axes[1].set_title("Baseline final feature map channels")
        axes[1].set_xlabel("Temporal positions")

    if attention_out is not None:
        fmap = attention_out["feature_maps"][-1][0].detach().numpy()
        for channel in range(min(6, fmap.shape[0])):
            axes[2].plot(fmap[channel], linewidth=1.0, alpha=0.8)
        axes[2].set_title("Attention model final feature map channels")
        axes[2].set_xlabel("Temporal positions")

        weights = attention_out["attention_weights"][0].detach().numpy()
        overlay = upsample_attention(weights, len(beat))
        axes[3].plot(beat, color="#444444", linewidth=1.2, label="Waveform")
        axes[3].fill_between(
            np.arange(len(beat)),
            beat.min(),
            beat.min() + (beat.max() - beat.min()) * overlay,
            color="#f59e0b",
            alpha=0.35,
            label="Attention weight",
        )
        axes[3].set_title("Waveform vs attention distribution")
        axes[3].set_xlabel("Samples")
        axes[3].legend()
    else:
        axes[2].axis("off")
        axes[3].axis("off")

    prob_axis = axes[4]
    width = 0.35
    class_positions = np.arange(len(label_names))
    if baseline_out is not None:
        baseline_probs = torch.softmax(baseline_out["logits"], dim=1)[0].detach().numpy()
        prob_axis.bar(class_positions - width / 2, baseline_probs, width=width, label="Baseline", color="#2563eb")
    if attention_out is not None:
        attention_probs = torch.softmax(attention_out["logits"], dim=1)[0].detach().numpy()
        offset = width / 2 if baseline_out is not None else 0.0
        prob_axis.bar(class_positions + offset, attention_probs, width=width, label="Attention", color="#f59e0b")
    prob_axis.set_xticks(class_positions)
    prob_axis.set_xticklabels(label_names)
    prob_axis.set_ylim(0.0, 1.0)
    prob_axis.set_title("Prediction comparison")
    prob_axis.set_ylabel("Probability")
    prob_axis.legend()

    fig.savefig(output_dir / "comparison.png", dpi=200)
    (output_dir / "example_metadata.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-checkpoint", type=str, default=None)
    parser.add_argument("--attention-checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--target-label", type=str, default=None)
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/visualizations")
    args = parser.parse_args()

    if args.baseline_checkpoint is None and args.attention_checkpoint is None:
        raise ValueError("At least one checkpoint is required.")

    baseline_model = None
    attention_model = None
    processed_dir = None
    reference_config = {}

    if args.baseline_checkpoint is not None:
        baseline_model, baseline_ckpt = load_checkpoint(Path(args.baseline_checkpoint))
        processed_dir = Path(baseline_ckpt["processed_dir"])
        reference_config = baseline_ckpt["config"]

    if args.attention_checkpoint is not None:
        attention_model, attention_ckpt = load_checkpoint(Path(args.attention_checkpoint))
        processed_dir = Path(attention_ckpt["processed_dir"])
        reference_config = attention_ckpt["config"]

    beats, labels, rr_features, metadata = load_split(processed_dir, args.split)
    label_names = load_label_names(processed_dir, reference_config)
    output_dir = ensure_dir(args.output_dir)
    render_comparison(
        baseline_model=baseline_model,
        attention_model=attention_model,
        beats=beats,
        labels=labels,
        rr_features=rr_features,
        metadata=metadata,
        output_dir=output_dir,
        target_label=args.target_label,
        sample_index=args.sample_index,
        label_names=label_names,
    )


if __name__ == "__main__":
    main()
