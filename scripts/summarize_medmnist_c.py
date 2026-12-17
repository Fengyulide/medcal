"""核验并汇总官方 PneumoniaMNIST-C 评估结果。"""

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from evaluate_medmnist_c import EXPECTED

METHODS = {
    "ce": ("CE", "#555555"),
    "focal": ("Focal", "#3978a8"),
    "bsce": ("BSCE-GRA", "#b43e31"),
    "bsce_nodetach": ("BSCE-GRA w/o detach", "#317c64"),
}
VARIANTS = ("raw", "scaled")
METRICS = {
    "ece": "ECE",
    "nll": "Negative log-likelihood",
    "aurc": "AURC",
    "balanced_accuracy": "Balanced accuracy",
}
REQUIRED_METRICS = (
    *METRICS,
    "accuracy",
    "auroc",
    "macro_f1",
    "brier",
    "coverage_80",
    "coverage_90",
)


def load_verified(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected_cases = {("clean", 0)} | set(product(EXPECTED, range(1, 6)))
    expected_keys = set(product(METHODS, range(3), VARIANTS, expected_cases))
    values = {}
    for row in rows:
        case = (row["condition"], int(row["severity"]))
        key = (row["method"], int(row["seed"]), row["variant"], case)
        if key in values:
            raise ValueError(f"Duplicate row for {key}")
        values[key] = [float(row[metric]) for metric in REQUIRED_METRICS]
        if not np.isfinite(values[key]).all():
            raise ValueError(f"Nonfinite metric for {key}")
        for target in ("80", "90"):
            coverage = float(row[f"coverage_{target}"])
            risk = row[f"risk_{target}"]
            if not 0 <= coverage <= 1 or (
                bool(risk) != (coverage > 0) or (risk and not 0 <= float(risk) <= 1)
            ):
                raise ValueError(f"Inconsistent coverage or risk for {key}")
    if values.keys() != expected_keys:
        raise ValueError("Unexpected method, seed, variant, or condition inventory")
    return values, expected_cases


def summarize(values, groups):
    rows = []
    for method, variant, (condition, severity, cases) in product(
        METHODS, VARIANTS, groups
    ):
        # 先对同一种子的各类扰动求均值，再计算种子间标准差。
        per_seed = np.array(
            [
                np.mean([values[method, seed, variant, case] for case in cases], axis=0)
                for seed in range(3)
            ]
        )
        row = dict(
            method=method,
            variant=variant,
            condition=condition,
            severity=severity,
            n_conditions=len(cases),
            n_seeds=3,
        )
        for metric, mean, sd in zip(
            REQUIRED_METRICS,
            per_seed.mean(axis=0),
            per_seed.std(axis=0, ddof=1),
            strict=True,
        ):
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
        rows.append(row)
    return rows


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, output, audit_dir):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), sharex=True)
    fig.subplots_adjust(
        left=0.11, right=0.98, bottom=0.20, top=0.94, wspace=0.30, hspace=0.43
    )
    for letter, axis, (metric, label) in zip(
        "abcd", axes.flat, METRICS.items(), strict=True
    ):
        axis.text(
            0, 1.035, letter, transform=axis.transAxes, fontweight="bold", va="bottom"
        )
        for method, (name, color) in METHODS.items():
            selected = {
                row["severity"]: row
                for row in rows
                if row["method"] == method and row["variant"] == "raw"
            }
            mean = np.array([selected[i][f"{metric}_mean"] for i in range(6)])
            sd = np.array([selected[i][f"{metric}_sd"] for i in range(6)])
            axis.errorbar(
                range(6),
                mean,
                yerr=sd,
                color=color,
                marker="o",
                markersize=3,
                linewidth=1.1,
                capsize=2,
                label=name,
            )
        axis.axvline(0.5, color="0.75", linewidth=0.7, linestyle=":")
        axis.set(
            ylabel=label,
            xticks=range(6),
            xticklabels=["Clean", "1", "2", "3", "4", "5"],
        )
        axis.tick_params(labelbottom=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.073), ncols=4
    )
    fig.text(
        0.5,
        0.035,
        "Raw probabilities. Mean ± seed SD (n = 3). Levels 1–5 average 13 corruptions.",
        ha="center",
    )
    if audit_dir is not None:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig,
            json_out=audit_dir / "medmnist_c_severity.alignment.json",
            require_panel_labels=True,
            strict=True,
        )
    fig.savefig(output / "medmnist_c_severity.pdf")
    fig.savefig(output / "medmnist_c_severity.svg")
    fig.savefig(output / "medmnist_c_severity.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("results/tables/excellent_extensions")
    )
    parser.add_argument("--alignment-audit-dir", type=Path)
    args = parser.parse_args()
    values, cases = load_verified(args.out / "medmnist_c_per_seed.csv")
    condition_groups = [
        (name, severity, [(name, severity)]) for name, severity in sorted(cases)
    ]
    severity_groups = [("clean", 0, [("clean", 0)])]
    severity_groups.extend(
        ("corruption_mean", severity, [(name, severity) for name in sorted(EXPECTED)])
        for severity in range(1, 6)
    )
    severity_rows = summarize(values, severity_groups)
    write_rows(
        args.out / "medmnist_c_by_condition.csv", summarize(values, condition_groups)
    )
    write_rows(args.out / "medmnist_c_by_severity.csv", severity_rows)
    plot(severity_rows, args.out, args.alignment_audit_dir)
    print(f"Verified {len(values)} metric rows across {len(cases)} conditions.")


if __name__ == "__main__":
    main()
