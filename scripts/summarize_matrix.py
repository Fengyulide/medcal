"""Evaluate the completed matrix and generate reproducible tables and figures."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
import numpy as np
import yaml
from run_matrix import is_complete

from medcal.config import load_config
from medcal.evaluate import evaluate_run

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def read_json(path: Path) -> dict:
    """Read an experiment artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows using the first row's column order."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def completed_runs(matrix: Path) -> list[tuple[Path, str, int]]:
    """Validate every matrix entry before any final test evaluation."""
    runs = []
    missing = []
    for entry in yaml.safe_load(matrix.read_text(encoding="utf-8"))["runs"]:
        config = load_config(matrix.parent / entry["config"])
        config["experiment"]["seed"] = seed = int(entry["seed"])
        experiment = config["experiment"]
        name = experiment["name"]
        run = Path(experiment["output_dir"]) / f"{name}_s{seed}"
        if is_complete(run, config) and (run / "calibration.json").is_file():
            runs.append((run, name, seed))
        else:
            missing.append(entry["id"])
    if missing:
        raise SystemExit(f"Incomplete matrix entries: {', '.join(missing)}")
    return runs


def build_rows(runs: list[tuple[Path, str, int]], split: str) -> list[dict]:
    """Make one flat row for each seed and calibration variant."""
    rows = []
    for run, method, seed in runs:
        result_path = run / f"evaluation_{split}.json"
        if not result_path.is_file():
            evaluate_run(run, split)
        timing = read_json(run / "timing.json")
        calibration = read_json(run / "calibration.json")
        for variant, metrics in read_json(result_path).items():
            rows.append(
                {
                    "run": str(run),
                    "method": method,
                    "seed": seed,
                    "variant": variant,
                    **{
                        key: metrics[key]
                        for key in (
                            "accuracy",
                            "auroc",
                            "macro_f1",
                            "nll",
                            "brier",
                            "ece",
                            "aurc",
                        )
                    },
                    **{
                        f"risk_at_{key}": value
                        for key, value in metrics["risk_at_coverage"].items()
                    },
                    "temperature": calibration["temperature"]
                    if variant == "scaled"
                    else 1.0,
                    **timing,
                }
            )
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Summarize across independent training seeds."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["variant"])].append(row)
    keys = list(rows[0])[4:]
    summaries = []
    for (method, variant), samples in groups.items():
        summary = {"method": method, "variant": variant, "n_seeds": len(samples)}
        for key in keys:
            values = [sample[key] for sample in samples]
            summary[f"{key}_mean"] = mean(values)
            summary[f"{key}_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries


def plot_curves(runs: list[tuple[Path, str, int]], split: str, out: Path) -> None:
    """Plot seed-mean risk curves and per-seed reliability diagnostics."""
    grouped = defaultdict(list)
    fig, axes = plt.subplots(
        2,
        len({method for _, method, _ in runs}),
        figsize=(13, 6),
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": [3, 1]},
    )
    methods = list(dict.fromkeys(method for _, method, _ in runs))
    edges = np.linspace(0, 1, 16)
    centers = (edges[:-1] + edges[1:]) / 2
    for run, method, seed in runs:
        column = methods.index(method)
        reliability, counts = axes[:, column]
        with np.load(run / f"scored_predictions_{split}.npz") as data:
            for variant in ("raw", "scaled"):
                grouped[(method, variant)].append(
                    (data["coverage"], data[f"risk_{variant}"])
                )
            probs = data["probs_raw"]
            scores = probs.max(axis=1)
            correct = probs.argmax(axis=1) == data["labels"]
            masks = [
                (scores > lo) & (scores <= hi)
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            ]
            nonempty = [mask for mask in masks if mask.any()]
            reliability.plot(
                [scores[mask].mean() for mask in nonempty],
                [correct[mask].mean() for mask in nonempty],
                marker=".",
                label=f"Seed {seed}",
            )
            counts.step(centers, [mask.sum() for mask in masks], where="mid")
    for column, method in enumerate(methods):
        reliability, counts = axes[:, column]
        reliability.plot([0.45, 1], [0.45, 1], ":", color="gray")
        reliability.set(
            xlim=(0.45, 1),
            ylim=(0, 1),
            title=method.removeprefix("pneumonia_"),
            ylabel="Accuracy",
        )
        reliability.legend(fontsize=8)
        counts.set(xlim=(0.45, 1), xlabel="Maximum probability", ylabel="Count")
    fig.savefig(out / "reliability.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, variant in zip(axes, ("raw", "scaled"), strict=True):
        for (method, calibration), curves in grouped.items():
            if calibration == variant:
                axis.plot(
                    curves[0][0],
                    np.mean([curve[1] for curve in curves], axis=0),
                    label=method.removeprefix("pneumonia_"),
                )
        axis.set(xlabel="Coverage", ylabel="Selective risk", title=variant)
        axis.legend(fontsize=8)
    fig.savefig(out / "risk_coverage.pdf")
    plt.close(fig)


def main() -> None:
    """Run the requested evaluation after checking all training artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=Path("configs/matrix.yaml"))
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = completed_runs(args.matrix)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = build_rows(runs, args.split)
    write_csv(args.out / "per_seed.csv", rows)
    write_csv(args.out / "summary.csv", aggregate(rows))
    plot_curves(runs, args.split, args.out)


if __name__ == "__main__":
    main()
