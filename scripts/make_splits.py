"""Build the train/calib split and freeze train-only normalization statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from medmnist import PneumoniaMNIST

from medcal.config import load_config
from medcal.data import compute_normalization, stratified_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]

    dataset = PneumoniaMNIST(
        split="train",
        size=data_cfg["size"],
        root=data_cfg["raw_dir"],
        download=data_cfg["download"],
    )
    labels = np.asarray(dataset.labels).reshape(-1)
    train_idx, calib_idx = stratified_indices(
        labels, data_cfg["calib_fraction"], data_cfg["split_seed"]
    )
    mean, std = compute_normalization(dataset.imgs, train_idx)
    num_classes = int(data_cfg["num_classes"])

    payload = {
        "dataset": data_cfg["dataset"],
        "size": data_cfg["size"],
        "split_seed": data_cfg["split_seed"],
        "calib_fraction": data_cfg["calib_fraction"],
        "num_train": int(train_idx.size),
        "num_calib": int(calib_idx.size),
        "class_counts": {
            "train": np.bincount(labels[train_idx], minlength=num_classes).tolist(),
            "calib": np.bincount(labels[calib_idx], minlength=num_classes).tolist(),
        },
        "normalize": {"mean": mean, "std": std},
        "train": train_idx.tolist(),
        "calib": calib_idx.tolist(),
    }

    out_path = Path(args.out or data_cfg["split_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out_path}")
    print(f"train={train_idx.size} calib={calib_idx.size}")
    print(f"normalize mean={mean:.6f} std={std:.6f}")
    print(f"class counts {payload['class_counts']}")


if __name__ == "__main__":
    main()
