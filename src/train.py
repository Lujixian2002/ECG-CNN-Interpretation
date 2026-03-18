from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.mitbih import AAMI_LABELS, DatasetConfig, prepare_processed_dataset
from src.models.attention import Attention1DCNN
from src.models.baseline import Baseline1DCNN
from src.utils import compute_metrics, ensure_dir, load_config, save_json, set_seed


def load_split(npz_path: Path) -> TensorDataset:
    data = np.load(npz_path)
    beats = torch.tensor(data["beats"], dtype=torch.float32).unsqueeze(1)
    labels = torch.tensor(data["labels"], dtype=torch.long)
    return TensorDataset(beats, labels)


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
        include_q_class=config["data"]["include_q_class"],
    )
    split_paths = prepare_processed_dataset(dataset_config)
    loaders = {}
    for split in ("train", "val", "test"):
        dataset = load_split(split_paths[split])
        loaders[split] = DataLoader(
            dataset,
            batch_size=config["data"]["batch_size"],
            shuffle=(split == "train"),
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
        )
    raise ValueError(f"Unsupported model name: {model_cfg['name']}")


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict:
    model.eval()
    losses = []
    y_true = []
    y_pred = []
    with torch.no_grad():
        for beats, labels in loader:
            beats = beats.to(device)
            labels = labels.to(device)
            outputs = model(beats)
            logits = outputs["logits"]
            loss = criterion(logits, labels)
            losses.append(loss.item())
            preds = logits.argmax(dim=1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    metrics = compute_metrics(np.asarray(y_true), np.asarray(y_pred), AAMI_LABELS)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def class_weights_from_loader(loader: DataLoader, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for _, labels in loader:
        counts += torch.bincount(labels, minlength=num_classes)
    weights = counts.sum() / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    return weights


def run_training(config: Dict) -> None:
    set_seed(config["seed"])
    output_dir = ensure_dir(config["output_dir"])
    loaders, processed_dir = make_loaders(config)
    device = torch.device(config["train"]["device"])
    model = build_model(config).to(device)
    class_weights = None
    if config["train"]["use_class_weights"]:
        class_weights = class_weights_from_loader(loaders["train"], config["model"]["num_classes"]).to(device)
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
        for beats, labels in loaders["train"]:
            beats = beats.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(beats)
            loss = criterion(outputs["logits"], labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        val_metrics = evaluate(model, loaders["val"], criterion, device)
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
    test_metrics = evaluate(model, loaders["test"], criterion, device)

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
