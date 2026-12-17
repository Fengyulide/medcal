"""使用固定检查点评估类别级校准，并比较两种置信分数。"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from medcal.config import load_config  # noqa: E402
from medcal.data import build_dataloaders  # noqa: E402
from medcal.models import build_model  # noqa: E402

METHODS = ("ce", "focal", "bsce", "bsce_nodetach")
TARGETS = (0.8, 0.9, 1.0)
OUT = Path("results/tables/excellent_extensions")


def write_table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calibration_rows(probs, labels, tag):
    rows = []
    bins = []
    for cls in (0, 1):
        scores = probs[:, cls]
        targets = labels == cls
        indices = np.minimum((scores * 15).astype(int), 14)
        counts = np.bincount(indices, minlength=15)
        predicted = np.bincount(indices, weights=scores, minlength=15)
        observed = np.bincount(indices, weights=targets, minlength=15)
        rows.append(
            dict(
                tag,
                label=cls,
                ece=np.abs(predicted - observed).sum() / len(labels),
                brier=np.mean((scores - targets) ** 2),
            )
        )
        for idx, count in enumerate(counts):
            bins.append(
                dict(
                    tag,
                    label=cls,
                    bin=idx,
                    count=int(count),
                    average_probability=predicted[idx] / count if count else None,
                    observed_frequency=observed[idx] / count if count else None,
                )
            )
    return rows, bins


@torch.inference_mode()
def embeddings(model, loader, device):
    batches = []

    def record(_module, _inputs, output):
        batches.append(output.flatten(1).cpu())

    hook = model.avgpool.register_forward_hook(record)
    logits, labels = [], []
    try:
        for images, targets in loader:
            logits.append(model(images.to(device)).cpu())
            labels.append(targets)
    finally:
        hook.remove()
    return torch.cat(batches), torch.cat(logits), torch.cat(labels)


def scores_for(features, logits, centers):
    predicted = logits.argmax(1)
    probability = logits.double().softmax(1).amax(1)
    distance = -(features - centers[predicted]).square().sum(1).sqrt()
    return {"msp": probability.numpy(), "centroid": distance.numpy()}


def ranked_risk(scores, errors):
    order = np.argsort(-scores, kind="stable")
    return np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)


def area(scores, errors):
    risk = ranked_risk(scores, errors)
    return np.sum((risk[1:] + risk[:-1]) / 2) / len(errors)


def compare_scores(calib, test, errors, tag):
    rows, curves = [], []
    coverage = np.arange(1, len(errors) + 1) / len(errors)
    for name, test_score in test.items():
        calib_score = np.sort(calib[name])[::-1]
        risk = ranked_risk(test_score, errors)
        row = dict(tag, score=name, aurc=area(test_score, errors))
        for target in TARGETS:
            suffix = str(round(target * 100))
            cutoff = calib_score[int(np.ceil(target * len(calib_score))) - 1]
            accepted = (
                test_score >= cutoff if target < 1 else np.ones(errors.shape, bool)
            )
            row[f"risk_at_{suffix}"] = risk[np.searchsorted(coverage, target)]
            row[f"actual_coverage_{suffix}"] = accepted.mean()
            row[f"frozen_risk_{suffix}"] = (
                errors[accepted].mean() if accepted.any() else None
            )
        rows.append(row)
        curves.append((name, risk))

    rng = np.random.default_rng(2026)
    changes = []
    for _ in range(1000):
        idx = rng.integers(len(errors), size=len(errors))
        changes.append(
            area(test["centroid"][idx], errors[idx])
            - area(test["msp"][idx], errors[idx])
        )
    low, high = np.quantile(changes, [0.025, 0.975])
    interval = dict(
        tag,
        centroid_minus_msp=rows[1]["aurc"] - rows[0]["aurc"],
        ci95_low=low,
        ci95_high=high,
    )
    return rows, curves, interval


def plot_calibration(bins):
    fig, axes = plt.subplots(
        2, 4, figsize=(13, 6), layout="constrained", sharex=True, sharey=True
    )
    for col, method in enumerate(METHODS):
        for label, axis in enumerate(axes[:, col]):
            axis.plot([0, 1], [0, 1], ":", color="gray")
            for variant, color in (("raw", "C0"), ("scaled", "C1")):
                for seed in range(3):
                    selected = [
                        row
                        for row in bins
                        if row["method"] == method
                        and row["label"] == label
                        and row["variant"] == variant
                        and row["seed"] == seed
                        and row["count"]
                    ]
                    axis.plot(
                        [row["average_probability"] for row in selected],
                        [row["observed_frequency"] for row in selected],
                        color=color,
                        alpha=0.55,
                        marker=".",
                        label=variant if seed == 0 else None,
                    )
            if label == 0:
                axis.set_title(method)
            if col == 0:
                axis.set_ylabel(
                    ("Normal" if label == 0 else "Pneumonia") + " frequency"
                )
            if label == 1:
                axis.set_xlabel("Predicted probability")
    axes[0, 0].legend()
    fig.savefig(OUT / "classwise_reliability.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    metrics, bins, comparisons, intervals = [], [], [], []
    by_score = {}
    for method in METHODS:
        for seed in range(3):
            run = Path(f"results/raw/pneumonia_{method}_s{seed}")
            print(f"{method}, seed {seed}", flush=True)
            tag = dict(method=method, seed=seed)
            config = load_config(run / "config.yaml")
            config["data"]["download"] = False
            loaders = build_dataloaders(config, ("train", "calib", "test"))
            model = build_model(config["model"]["name"]).to(device).eval()
            model.load_state_dict(
                torch.load(run / "model.pt", map_location=device, weights_only=True)
            )
            train, _, train_y = embeddings(model, loaders["train"], device)
            centers = torch.stack([train[train_y == cls].mean(0) for cls in (0, 1)])
            cal_x, cal_z, _ = embeddings(model, loaders["calib"], device)
            test_x, test_z, test_y = embeddings(model, loaders["test"], device)
            labels = test_y.numpy()
            with np.load(
                run / "scored_predictions_test.npz", allow_pickle=False
            ) as saved:
                np.testing.assert_array_equal(labels, saved["labels"])
                np.testing.assert_allclose(
                    test_z.double().softmax(1).numpy(), saved["probs_raw"], atol=3e-5
                )
                for variant in ("raw", "scaled"):
                    report, detail = calibration_rows(
                        saved[f"probs_{variant}"], labels, dict(tag, variant=variant)
                    )
                    metrics.extend(report)
                    bins.extend(detail)
            errors = test_z.argmax(1).numpy() != labels
            rows, curves, interval = compare_scores(
                scores_for(cal_x, cal_z, centers),
                scores_for(test_x, test_z, centers),
                errors,
                tag,
            )
            comparisons.extend(rows)
            intervals.append(interval)
            for name, risk in curves:
                by_score.setdefault((method, name), []).append(risk)
    write_table("classwise_per_seed.csv", metrics)
    write_table("classwise_bins.csv", bins)
    write_table("confidence_per_seed.csv", comparisons)
    write_table("confidence_paired_bootstrap.csv", intervals)
    plot_calibration(bins)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), sharey=True, layout="constrained")
    for method, axis in zip(METHODS, axes, strict=True):
        for name in ("msp", "centroid"):
            mean_risk = np.mean(by_score[method, name], axis=0)
            coverage = np.arange(1, mean_risk.size + 1) / mean_risk.size
            axis.plot(coverage, mean_risk, label=name)
        axis.set(title=method, xlabel="Coverage")
    axes[0].set_ylabel("Selective risk")
    axes[0].legend()
    fig.savefig(OUT / "confidence_risk_coverage.pdf")
    plt.close(fig)
    for method in METHODS:
        for name in ("msp", "centroid"):
            values = [
                row["aurc"]
                for row in comparisons
                if row["method"] == method and row["score"] == name
            ]
            print(method, name, f"mean AURC={np.mean(values):.5f}")


if __name__ == "__main__":
    main()
