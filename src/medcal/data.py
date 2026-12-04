from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from medmnist import PneumoniaMNIST
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


def to_long_target(target: np.ndarray) -> int:
    return int(np.asarray(target).reshape(-1)[0])


def stratified_indices(
    labels: np.ndarray, calib_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels).reshape(-1)
    indices = np.arange(labels.size)
    train_idx, calib_idx = train_test_split(
        indices,
        test_size=calib_fraction,
        random_state=seed,
        stratify=labels,
    )
    return np.sort(train_idx), np.sort(calib_idx)


def compute_normalization(
    images: np.ndarray, indices: np.ndarray
) -> tuple[float, float]:
    pixels = np.asarray(images, dtype=np.float64)[indices] / 255.0
    return float(pixels.mean()), float(pixels.std())


def load_split(path: str | Path) -> dict[str, Any]:
    split_path = Path(path)
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_path}. Run scripts/make_splits.py first."
        )
    with split_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_datasets(
    config: dict[str, Any], splits: tuple[str, ...] = ("train", "val")
) -> dict[str, Dataset]:
    data_cfg = config["data"]
    split = load_split(data_cfg["split_file"])
    mean = data_cfg["normalize"]["mean"]
    std = data_cfg["normalize"]["std"]
    if mean is None or std is None:
        mean = split["normalize"]["mean"]
        std = split["normalize"]["std"]

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([float(mean)], [float(std)])]
    )

    def load_official(name: str) -> PneumoniaMNIST:
        return PneumoniaMNIST(
            split=name,
            size=data_cfg["size"],
            root=data_cfg["raw_dir"],
            download=data_cfg["download"],
            transform=transform,
            target_transform=to_long_target,
        )

    official_train = None
    datasets = {}
    for name in splits:
        if name in {"train", "calib"}:
            if official_train is None:
                official_train = load_official("train")
            datasets[name] = Subset(official_train, split[name])
        else:
            datasets[name] = load_official(name)
    return datasets


def build_dataloaders(
    config: dict[str, Any], splits: tuple[str, ...] = ("train", "val")
) -> dict[str, DataLoader]:
    datasets = build_datasets(config, splits)
    batch_size = int(config["training"]["batch_size"])
    num_workers = int(config["data"]["num_workers"])
    generator = torch.Generator().manual_seed(int(config["experiment"]["seed"]))
    pin_memory = torch.cuda.is_available()

    return {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=name == "train",
            generator=generator if name == "train" else None,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )
        for name, dataset in datasets.items()
    }
