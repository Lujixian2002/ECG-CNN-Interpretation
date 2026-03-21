from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml


@dataclass
class RunSpec:
    config_path: Path
    output_dir: Path
    epochs: int
    class_weight_multipliers: list[float] | None


def load_run_spec(config_path: Path) -> RunSpec:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return RunSpec(
        config_path=config_path,
        output_dir=Path(cfg["output_dir"]),
        epochs=int(cfg["train"]["epochs"]),
        class_weight_multipliers=cfg["train"].get("class_weight_multipliers"),
    )


def status_of_run(spec: RunSpec, repo_root: Path) -> tuple[bool, str]:
    out_dir = repo_root / spec.output_dir
    history_path = out_dir / "history.csv"
    metrics_path = out_dir / "metrics.json"
    bestpt_path = out_dir / "best.pt"

    if not history_path.exists():
        return False, f"missing {history_path}"
    if not metrics_path.exists():
        return False, f"missing {metrics_path}"
    if not bestpt_path.exists():
        return False, f"missing {bestpt_path}"

    try:
        history = pd.read_csv(history_path)
    except Exception as e:  # pragma: no cover
        return False, f"cannot read {history_path}: {e}"
    if len(history) < spec.epochs:
        return False, f"incomplete history rows {len(history)}/{spec.epochs}"

    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
    except Exception as e:  # pragma: no cover
        return False, f"cannot read {metrics_path}: {e}"

    if "test" not in metrics:
        return False, f"metrics missing test field: {metrics_path}"
    test = metrics["test"]
    for key in ("accuracy", "macro_f1", "weighted_f1", "loss", "classification_report"):
        if key not in test:
            return False, f"metrics missing test.{key}: {metrics_path}"

    return True, "complete"


def wait_for_runs(
    specs: list[RunSpec],
    repo_root: Path,
    poll_seconds: int,
    timeout_seconds: int,
) -> None:
    start = time.time()
    while True:
        pending: list[str] = []
        for spec in specs:
            ok, msg = status_of_run(spec, repo_root)
            if not ok:
                pending.append(f"{spec.config_path}: {msg}")
        if not pending:
            print("All runs complete. Generating summary/plots...")
            return

        print("Waiting for runs to finish...")
        for item in pending:
            print(f"  - {item}")
        print(f"Sleeping {poll_seconds}s")
        time.sleep(poll_seconds)

        if timeout_seconds > 0 and time.time() - start > timeout_seconds:
            raise TimeoutError("Timed out while waiting for runs to complete.")


def short_label(config_stem: str, class_weight_multipliers: list[float] | None) -> str:
    label = config_stem
    common_prefix = "attention_adaptive_rr_rrfeatures_3class_lr3e4_reg_"
    if label.startswith(common_prefix):
        label = label[len(common_prefix) :]
    if class_weight_multipliers is None:
        return label
    cw = ",".join(f"{x:g}" for x in class_weight_multipliers)
    return f"{label} (cw={cw})"


def collect_rows(specs: list[RunSpec], repo_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for spec in specs:
        output_dir_abs = repo_root / spec.output_dir
        history_path = output_dir_abs / "history.csv"
        metrics_path = output_dir_abs / "metrics.json"
        bestpt_path = output_dir_abs / "best.pt"

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        test = metrics["test"]
        report = test["classification_report"]

        try:
            yaml_rel = spec.config_path.relative_to(repo_root).as_posix()
        except ValueError:
            yaml_rel = spec.config_path.as_posix()

        summary_rows.append(
            {
                "yaml": yaml_rel,
                "output_dir": str(spec.output_dir.as_posix()),
                "metrics": str((spec.output_dir / "metrics.json").as_posix()),
                "history": str((spec.output_dir / "history.csv").as_posix()),
                "bestpt": str((spec.output_dir / "best.pt").as_posix()),
                "experiment": spec.config_path.stem,
                "best_val_macro_f1": float(metrics["best_val_macro_f1"]),
                "test_accuracy": float(test["accuracy"]),
                "test_macro_f1": float(test["macro_f1"]),
                "test_weighted_f1": float(test["weighted_f1"]),
                "test_loss": float(test["loss"]),
                "label": short_label(spec.config_path.stem, spec.class_weight_multipliers),
                "history_rows": int(pd.read_csv(history_path).shape[0]),
                "bestpt_exists": bool(bestpt_path.exists()),
            }
        )

        for cls_name, cls_metrics in report.items():
            if cls_name in ("accuracy", "macro avg", "weighted avg"):
                continue
            per_class_rows.append(
                {
                    "experiment": spec.config_path.stem,
                    "label": cls_name,
                    "precision": float(cls_metrics["precision"]),
                    "recall": float(cls_metrics["recall"]),
                    "f1": float(cls_metrics["f1-score"]),
                    "support": float(cls_metrics["support"]),
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["test_macro_f1", "best_val_macro_f1"], ascending=False
    )
    per_class_df = pd.DataFrame(per_class_rows)
    return summary_df, per_class_df


def update_master_mapping(master_csv: Path, summary_df: pd.DataFrame) -> None:
    base_cols = [
        "yaml",
        "output_dir",
        "metrics",
        "history",
        "bestpt",
        "test_macro_f1",
        "test_accuracy",
        "test_weighted_f1",
    ]
    incoming = summary_df[base_cols].copy()

    incoming = incoming.copy()
    incoming["yaml_norm"] = incoming["yaml"].str.replace("^/workspace/", "", regex=True)

    if master_csv.exists():
        existing = pd.read_csv(master_csv)
        existing = existing.copy()
        existing["yaml_norm"] = existing["yaml"].astype(str).str.replace("^/workspace/", "", regex=True)
        existing = existing[~existing["yaml_norm"].isin(incoming["yaml_norm"])]
        merged = pd.concat([existing.drop(columns=["yaml_norm"], errors="ignore"), incoming], ignore_index=True)
    else:
        merged = incoming
    merged = merged.drop(columns=["yaml_norm"], errors="ignore")
    merged.to_csv(master_csv, index=False)


def plot_curves(
    specs: list[RunSpec],
    repo_root: Path,
    out_png: Path,
) -> None:
    plt.style.use("ggplot")
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    ax_f1, ax_val, ax_train = axes

    for spec in specs:
        hist = pd.read_csv(repo_root / spec.output_dir / "history.csv")
        label = short_label(spec.config_path.stem, spec.class_weight_multipliers)
        ax_f1.plot(hist["epoch"], hist["val_macro_f1"], label=label)
        ax_val.plot(hist["epoch"], hist["val_loss"], label=label)
        ax_train.plot(hist["epoch"], hist["train_loss"], label=label)

    ax_f1.set_title("Validation Macro-F1")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Val Macro-F1")
    ax_f1.legend(loc="lower right", fontsize=9)

    ax_val.set_title("Validation Loss")
    ax_val.set_xlabel("Epoch")
    ax_val.set_ylabel("Val Loss")

    ax_train.set_title("Train Loss")
    ax_train.set_xlabel("Epoch")
    ax_train.set_ylabel("Train Loss")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="One or more config YAML paths.",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root path (default: current working directory).",
    )
    parser.add_argument(
        "--outputs-dir",
        default="outputs",
        help="Outputs directory for generated artifacts (default: outputs).",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional tag for output file names. If omitted, current timestamp is used.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait until all runs have complete history/metrics before summarizing.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=20,
        help="Polling interval when --wait is set (default: 20).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=0,
        help="Timeout when --wait is set. 0 means no timeout.",
    )
    parser.add_argument(
        "--master-mapping-csv",
        default="outputs/yaml_output_result_mapping_attention_rr3class.csv",
        help="Master mapping CSV path to upsert rows.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    outputs_dir = (repo_root / args.outputs_dir).resolve()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    specs = [load_run_spec((repo_root / c).resolve()) for c in args.configs]

    if args.wait:
        wait_for_runs(
            specs=specs,
            repo_root=repo_root,
            poll_seconds=args.poll_seconds,
            timeout_seconds=args.timeout_seconds,
        )

    for spec in specs:
        ok, msg = status_of_run(spec, repo_root)
        if not ok:
            raise RuntimeError(f"Run not complete for {spec.config_path}: {msg}")

    tag = args.tag.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_csv = outputs_dir / f"results_attention_rr3class_sweep_{tag}_summary.csv"
    per_class_csv = outputs_dir / f"results_attention_rr3class_sweep_{tag}_per_class.csv"
    curves_png = outputs_dir / f"curves_attention_rr3class_sweep_{tag}.png"

    summary_df, per_class_df = collect_rows(specs=specs, repo_root=repo_root)
    summary_df.to_csv(summary_csv, index=False)
    per_class_df.to_csv(per_class_csv, index=False)

    latest_summary = outputs_dir / "results_attention_rr3class_sweep_latest_summary.csv"
    latest_per_class = outputs_dir / "results_attention_rr3class_sweep_latest_per_class.csv"
    latest_curves = outputs_dir / "curves_attention_rr3class_sweep_latest.png"
    summary_df.to_csv(latest_summary, index=False)
    per_class_df.to_csv(latest_per_class, index=False)

    plot_curves(specs=specs, repo_root=repo_root, out_png=curves_png)
    plot_curves(specs=specs, repo_root=repo_root, out_png=latest_curves)

    master_mapping = (repo_root / args.master_mapping_csv).resolve()
    update_master_mapping(master_mapping, summary_df)

    print("Generated:")
    print(f"  {summary_csv}")
    print(f"  {per_class_csv}")
    print(f"  {curves_png}")
    print(f"  {latest_summary}")
    print(f"  {latest_per_class}")
    print(f"  {latest_curves}")
    print(f"Updated master mapping: {master_mapping}")
    print("\nRanking by test_macro_f1:")
    print(summary_df[["experiment", "test_macro_f1", "test_accuracy", "test_weighted_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
