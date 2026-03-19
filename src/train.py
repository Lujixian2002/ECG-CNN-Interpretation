from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.data.mitbih import DatasetConfig, get_active_labels, prepare_processed_dataset
from src.models.attention import Attention1DCNN
from src.models.baseline import Baseline1DCNN
from src.utils import compute_metrics, ensure_dir, load_config, save_json, set_seed


def load_split_arrays(npz_path: Path) -> Dict[str, np.ndarray]:
    data = np.load(npz_path)
    payload = {
        "beats": data["beats"],
        "labels": data["labels"],
    }
    if "rr_features" in data:
        payload["rr_features"] = data["rr_features"]
    return payload


def build_tensor_dataset(
    split_arrays: Dict[str, np.ndarray],
    rr_mean: np.ndarray | None = None,
    rr_std: np.ndarray | None = None,
) -> TensorDataset:
    beats = torch.tensor(split_arrays["beats"], dtype=torch.float32).unsqueeze(1)
    labels = torch.tensor(split_arrays["labels"], dtype=torch.long)
    tensors: list[torch.Tensor] = [beats, labels]
    rr_features = split_arrays.get("rr_features")
    if rr_features is not None and rr_features.shape[1] > 0:
        normalized_rr = rr_features.astype(np.float32)
        if rr_mean is not None and rr_std is not None:
            normalized_rr = (normalized_rr - rr_mean) / rr_std
        tensors.append(torch.tensor(normalized_rr, dtype=torch.float32))
    return TensorDataset(*tensors)


def label_counts_from_dataset(dataset: TensorDataset, num_classes: int) -> torch.Tensor:
    labels = dataset.tensors[1]
    return torch.bincount(labels, minlength=num_classes).to(torch.float32)


def build_train_sampler(
    dataset: TensorDataset,
    num_classes: int,
    sampling_cfg: Dict | None,
) -> WeightedRandomSampler | None:
    if not sampling_cfg:
        return None

    strategy = sampling_cfg.get("strategy", "none")
    if strategy == "none":
        return None

    labels = dataset.tensors[1]
    class_counts = label_counts_from_dataset(dataset, num_classes)
    class_weights = class_counts.sum() / class_counts.clamp_min(1.0)
    sample_weights = class_weights[labels].double()

    if strategy == "weighted":
        num_samples = int(sampling_cfg.get("num_samples", len(labels)))
    elif strategy == "oversample":
        max_count = int(class_counts.max().item())
        num_samples = int(sampling_cfg.get("num_samples", max_count * num_classes))
    elif strategy == "undersample":
        non_zero_counts = class_counts[class_counts > 0]
        min_count = int(non_zero_counts.min().item())
        num_samples = int(sampling_cfg.get("num_samples", min_count * len(non_zero_counts)))
    else:
        raise ValueError(f"Unsupported sampling strategy: {strategy}")

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=bool(sampling_cfg.get("replacement", True)),
    )


def make_loaders(config: Dict) -> Tuple[Dict[str, DataLoader], Path]:
    dataset_config = DatasetConfig(
        root_dir=config["data"]["root_dir"],
        processed_dir=config["data"]["processed_dir"],
        dataset_name=config["data"]["dataset_name"],
        split_name=config["data"]["split_name"],
        window_size=config["data"]["window_size"],
        pre_r_ratio=config["data"]["pre_r_ratio"],
        lead_index=config["data"]["lead_index"],
        sampling_rate=config["data"]["sampling_rate"],
        include_q_class=config["data"].get("include_q_class", True),
        include_f_class=config["data"].get("include_f_class", True),
        segmentation_mode=config["data"].get("segmentation_mode", "fixed"),
        rr_feature_mode=config["data"].get("rr_feature_mode", "none"),
    )
    split_paths = prepare_processed_dataset(dataset_config)
    loaders = {}
    split_arrays = {split: load_split_arrays(split_paths[split]) for split in ("train", "val", "test")}
    rr_mean = None
    rr_std = None
    train_rr = split_arrays["train"].get("rr_features")
    if train_rr is not None and train_rr.shape[1] > 0:
        rr_mean = train_rr.mean(axis=0, keepdims=True).astype(np.float32)
        rr_std = train_rr.std(axis=0, keepdims=True).astype(np.float32)
        rr_std = np.clip(rr_std, a_min=1e-6, a_max=None)
    for split in ("train", "val", "test"):
        dataset = build_tensor_dataset(split_arrays[split], rr_mean=rr_mean, rr_std=rr_std)
        sampler = None
        shuffle = split == "train"
        if split == "train":
            sampler = build_train_sampler(
                dataset=dataset,
                num_classes=config["model"]["num_classes"],
                sampling_cfg=config["train"].get("sampling"),
            )
            shuffle = sampler is None
        loaders[split] = DataLoader(
            dataset,
            batch_size=config["data"]["batch_size"],
            shuffle=shuffle,
            sampler=sampler,
            num_workers=config["data"]["num_workers"],
        )
    return loaders, split_paths["train"].parent


def build_model(config: Dict) -> nn.Module:
    model_cfg = config["model"]
    if model_cfg["name"] == "baseline":
        return Baseline1DCNN(
            in_channels=model_cfg["in_channels"],
            num_classes=model_cfg["num_classes"],
            channels=model_cfg["channels"],
            kernel_sizes=model_cfg["kernel_sizes"],
            pool_sizes=model_cfg["pool_sizes"],
            hidden_dim=model_cfg["hidden_dim"],
            dropout=model_cfg["dropout"],
            rr_feature_dim=model_cfg.get("rr_feature_dim", 0),
            rr_hidden_dim=model_cfg.get("rr_hidden_dim", 16),
        )
    if model_cfg["name"] == "attention":
        return Attention1DCNN(
            in_channels=model_cfg["in_channels"],
            num_classes=model_cfg["num_classes"],
            channels=model_cfg["channels"],
            kernel_sizes=model_cfg["kernel_sizes"],
            pool_sizes=model_cfg["pool_sizes"],
            hidden_dim=model_cfg["hidden_dim"],
            dropout=model_cfg["dropout"],
            attention_dim=model_cfg["attention_dim"],
            rr_feature_dim=model_cfg.get("rr_feature_dim", 0),
            rr_hidden_dim=model_cfg.get("rr_hidden_dim", 16),
        )
    raise ValueError(f"Unsupported model name: {model_cfg['name']}")


def unpack_batch(batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    beats = batch[0]
    labels = batch[1]
    rr_features = batch[2] if len(batch) > 2 else None
    return beats, labels, rr_features


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    label_names: list[str],
) -> Dict:
    model.eval()
    losses = []
    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch in loader:
            beats, batch_labels, rr_features = unpack_batch(batch)
            beats = beats.to(device)
            batch_labels = batch_labels.to(device)
            if rr_features is not None:
                rr_features = rr_features.to(device)
            outputs = model(beats, rr_features=rr_features)
            logits = outputs["logits"]
            loss = criterion(logits, batch_labels)
            losses.append(loss.item())
            preds = logits.argmax(dim=1)
            y_true.extend(batch_labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_pred), label_names)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def class_weights_from_loader(loader: DataLoader, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for _, labels in loader:
        counts += torch.bincount(labels, minlength=num_classes)
    weights = counts.sum() / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    return weights


def class_weights_from_dataset(dataset: TensorDataset, num_classes: int) -> torch.Tensor:
    counts = label_counts_from_dataset(dataset, num_classes)
    weights = counts.sum() / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    return weights


def apply_class_weight_multipliers(
    class_weights: torch.Tensor,
    multipliers: list[float],
    num_classes: int,
) -> torch.Tensor:
    if len(multipliers) != num_classes:
        raise ValueError(
            "train.class_weight_multipliers length mismatch: "
            f"expected {num_classes}, got {len(multipliers)}"
        )
    multiplier_tensor = torch.tensor(multipliers, dtype=class_weights.dtype, device=class_weights.device)
    adjusted = class_weights * multiplier_tensor
    # Keep the average weight at 1.0 so only relative class emphasis changes.
    return adjusted / adjusted.mean()


def run_training(config: Dict) -> None:
    set_seed(config["seed"])
    active_labels = get_active_labels(
        include_q_class=config["data"].get("include_q_class", True),
        include_f_class=config["data"].get("include_f_class", True),
    )
    if len(active_labels) != config["model"]["num_classes"]:
        raise ValueError(
            "model.num_classes does not match active data labels: "
            f"num_classes={config['model']['num_classes']}, labels={active_labels}"
        )
    output_dir = ensure_dir(config["output_dir"])
    loaders, processed_dir = make_loaders(config)
    device = torch.device(config["train"]["device"])
    model = build_model(config).to(device)
    class_weights = None
    if config["train"]["use_class_weights"]:
        class_weights = class_weights_from_dataset(
            loaders["train"].dataset,
            config["model"]["num_classes"],
        ).to(device)
        class_weight_multipliers = config["train"].get("class_weight_multipliers")
        if class_weight_multipliers is not None:
            class_weights = apply_class_weight_multipliers(
                class_weights=class_weights,
                multipliers=class_weight_multipliers,
                num_classes=config["model"]["num_classes"],
            )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
    )

    best_score = -1.0
    history_rows = []
    best_path = output_dir / "best.pt"

    for epoch in range(1, config["train"]["epochs"] + 1):
        model.train()
        train_losses = []
        for batch in loaders["train"]:
            beats, labels, rr_features = unpack_batch(batch)
            beats = beats.to(device)
            labels = labels.to(device)
            if rr_features is not None:
                rr_features = rr_features.to(device)
            optimizer.zero_grad()
            outputs = model(beats, rr_features=rr_features)
            loss = criterion(outputs["logits"], labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_metrics = evaluate(model, loaders["val"], criterion, device, label_names=active_labels)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history_rows.append(row)

        if val_metrics["macro_f1"] > best_score:
            best_score = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "processed_dir": str(processed_dir),
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, loaders["test"], criterion, device, label_names=active_labels)

    pd.DataFrame(history_rows).to_csv(output_dir / "history.csv", index=False)
    save_json(
        output_dir / "metrics.json",
        {
            "best_val_macro_f1": best_score,
            "test": test_metrics,
            "processed_dir": str(processed_dir),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    config = load_config(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
