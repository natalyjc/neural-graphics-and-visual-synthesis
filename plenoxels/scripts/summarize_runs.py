#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import yaml


CSV_COLUMNS = [
    "run",
    "configuration",
    "seed",
    "final_psnr_db",
    "runtime_seconds",
    "approximate_model_memory_mb",
]
METRIC_FIELDS = {
    "step",
    "training_loss",
    "heldout_psnr_db",
    "elapsed_seconds",
    "approximate_model_memory_mb",
}


def _configuration_summary(config: dict[str, Any]) -> str:
    dataset = config["dataset"]
    grid = config["grid"]
    training = config["training"]
    coarse_to_fine = training.get("coarse_to_fine", {})

    parts = [
        f"dataset={dataset['name']}",
        f"resolution={grid['resolution']}",
        f"sh_degree={grid['sh_degree']}",
        f"interpolation={grid.get('interpolation_mode', 'trilinear')}",
        f"optimizer={training.get('optimizer', 'rmsprop')}",
        f"lr={training['learning_rate']}",
        f"steps={training['steps']}",
        f"batch_size={training['batch_size']}",
    ]
    if coarse_to_fine.get("enabled", False):
        parts.append(
            f"coarse_to_fine={coarse_to_fine['initial_resolution']}"
            f"->{grid['resolution']}@{coarse_to_fine['upsample_step']}"
            f"(lrx{coarse_to_fine.get('learning_rate_scale', 0.5)})"
        )
    else:
        parts.append("coarse_to_fine=off")
    return "; ".join(parts)


def _load_metrics(path: Path, expected_steps: int) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"No metric rows in {path}")

    for row in rows:
        missing = METRIC_FIELDS - row.keys()
        if missing:
            raise ValueError(f"{path} has a metric row missing {', '.join(sorted(missing))}")
        for field in METRIC_FIELDS - {"step"}:
            value = row[field]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{path} has a non-finite or non-numeric {field}")
    if rows[-1]["step"] != expected_steps:
        raise ValueError(
            f"{path} ends at step {rows[-1]['step']}, expected configured "
            f"training.steps={expected_steps}"
        )
    return rows


def _save_convergence_plot(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["step"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    axes[0].plot(
        steps,
        [row["training_loss"] for row in rows],
        color="#2563eb",
        marker="o",
        markersize=3,
    )
    axes[0].set_title(f"{run_dir.name}: convergence")
    axes[0].set_ylabel("Training loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        steps,
        [row["heldout_psnr_db"] for row in rows],
        color="#dc2626",
        marker="o",
        markersize=3,
    )
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Held-out PSNR (dB)")
    axes[1].grid(True, alpha=0.3)

    fig.savefig(run_dir / "convergence.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_summaries(output_dir: Path) -> Path:
    metric_paths = sorted(output_dir.glob("*/metrics.jsonl"))
    if not metric_paths:
        raise FileNotFoundError(f"No run metrics found under {output_dir}")

    summary_rows = []
    for metrics_path in metric_paths:
        run_dir = metrics_path.parent
        config_path = run_dir / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not isinstance(config.get("training"), dict):
            raise ValueError(f"{config_path} must contain a training configuration mapping")
        training = config["training"]
        rows = _load_metrics(metrics_path, training["steps"])
        _save_convergence_plot(run_dir, rows)
        final = rows[-1]
        summary_rows.append(
            {
                "run": run_dir.name,
                "configuration": _configuration_summary(config),
                "seed": training["seed"],
                "final_psnr_db": final["heldout_psnr_db"],
                "runtime_seconds": final["elapsed_seconds"],
                "approximate_model_memory_mb": final["approximate_model_memory_mb"],
            }
        )

    summary_path = output_dir / "run_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-run convergence plots and a CSV summary from saved outputs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing one run subdirectory per metrics.jsonl (default: outputs)",
    )
    args = parser.parse_args()
    summary_path = generate_summaries(args.output_dir)
    print(f"Generated convergence plots and {summary_path}")


if __name__ == "__main__":
    main()
