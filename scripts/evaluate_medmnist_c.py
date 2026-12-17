"""使用固定的 64×64 输入模型评估官方 PneumoniaMNIST-C 数据。"""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from medcal.metrics import aurc, compute_metrics
from medcal.models import build_model

EXPECTED = {
    "pixelate",
    "jpeg_compression",
    "gaussian_noise",
    "speckle_noise",
    "impulse_noise",
    "shot_noise",
    "gaussian_blur",
    "brightness_up",
    "brightness_down",
    "contrast_up",
    "contrast_down",
    "gamma_corr_up",
    "gamma_corr_down",
}
ROOT = Path("data/raw")


def checked_file(path: Path, expected: str) -> None:
    """读取数组前核对发布方提供的校验值。"""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Official checksum mismatch: {path}")


def conditions(archive: zipfile.ZipFile, clean: Path, labels: np.ndarray):
    """按官方顺序依次返回干净对照及各扰动强度的数据。"""
    files = [name for name in archive.namelist() if name.endswith(".npz")]
    if len(files) != len(EXPECTED) or {Path(name).stem for name in files} != EXPECTED:
        raise ValueError("Unexpected PneumoniaMNIST-C archive inventory")
    with np.load(clean, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["test_labels"].reshape(-1), labels)
        images = data["test_images"]
        if images.shape != (len(labels), 224, 224) or images.dtype != np.uint8:
            raise ValueError("Unexpected clean test image data")
        yield "clean", 0, images
    for name in sorted(files):
        with archive.open(name) as member, np.load(member, allow_pickle=False) as data:
            np.testing.assert_array_equal(
                data["test_labels"].reshape(-1), np.tile(labels, 5)
            )
            images = data["test_images"]
            if images.shape != (5 * len(labels), 224, 224) or images.dtype != np.uint8:
                raise ValueError(f"Unexpected corruption image data: {name}")
            for severity, batch in enumerate(np.split(images, 5), 1):
                yield Path(name).stem, severity, batch


@torch.inference_mode()
def main() -> None:
    """使用固定的温度和工作阈值完成评估。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=ROOT / "medmnist-c/pneumoniamnist.zip"
    )
    parser.add_argument(
        "--clean", type=Path, default=ROOT / "medmnist-c/pneumoniamnist_224.npz"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/tables/excellent_extensions/medmnist_c_per_seed.csv"),
    )
    args = parser.parse_args()
    checked_file(args.archive, "c499a47a64a000b579b23920bf80a95a")
    checked_file(args.clean, "d6a3c71de1b945ea11211b03746c1fe1")
    with np.load(ROOT / "pneumoniamnist_64.npz", allow_pickle=False) as data:
        labels = data["test_labels"].reshape(-1)
    stats = json.loads(Path("data/splits/pneumonia.json").read_text(encoding="utf-8"))[
        "normalize"
    ]
    runs = {}
    for method in ("ce", "focal", "bsce", "bsce_nodetach"):
        for seed in range(3):
            path = Path(f"results/raw/pneumonia_{method}_s{seed}")
            model = build_model().cuda().eval()
            model.load_state_dict(
                torch.load(path / "model.pt", map_location="cpu", weights_only=True)
            )
            fitted = json.loads((path / "calibration.json").read_text(encoding="utf-8"))
            if fitted["fit_split"] != "calib":
                raise ValueError(f"Calibration source is not calib: {path}")
            runs[method, seed] = model, fitted
    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        for condition, severity, images in conditions(archive, args.clean, labels):
            print(condition, severity, flush=True)
            resized = F.interpolate(
                torch.from_numpy(images).float().unsqueeze(1) / 255,
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            batches = ((resized - stats["mean"]) / stats["std"]).cuda().split(128)
            for (method, seed), (model, fitted) in runs.items():
                logits = torch.cat([model(batch).cpu() for batch in batches]).double()
                for variant, scale in (("raw", 1.0), ("scaled", fitted["temperature"])):
                    probs = (logits / scale).softmax(1).numpy()
                    wrong = probs.argmax(1) != labels
                    metrics = compute_metrics(probs, labels)
                    del metrics["ece_bin_counts"]
                    row = dict(
                        method=method,
                        seed=seed,
                        variant=variant,
                        condition=condition,
                        severity=severity,
                        **metrics,
                        balanced_accuracy=balanced_accuracy_score(
                            labels, probs.argmax(1)
                        ),
                        aurc=aurc(probs, labels),
                    )
                    for target in ("0.8", "0.9"):
                        keep = probs.max(1) >= fitted["thresholds"][variant][target]
                        suffix = target[-1] + "0"
                        row[f"coverage_{suffix}"] = keep.mean()
                        row[f"risk_{suffix}"] = (
                            wrong[keep].mean() if keep.any() else None
                        )
                    rows.append(row)
    if len(rows) != 1584:
        raise RuntimeError(f"Expected 1584 metric rows, got {len(rows)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
