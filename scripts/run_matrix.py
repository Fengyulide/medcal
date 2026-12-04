"""Run the training matrix without touching the final test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from medcal.config import load_config
from medcal.evaluate import calibrate_run
from medcal.train import run_training


def main() -> None:
    """Train and calibrate each run selected from the matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=Path("configs/matrix.yaml"))
    parser.add_argument("--id", action="append", help="Select one or more run IDs")
    args = parser.parse_args()
    entries = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))["runs"]
    known_ids = {entry["id"] for entry in entries}
    if args.id and (unknown := set(args.id) - known_ids):
        parser.error(f"Unknown run IDs: {', '.join(sorted(unknown))}")

    for entry in entries:
        if args.id and entry["id"] not in args.id:
            continue
        config_path = args.matrix.parent / entry["config"]
        config = load_config(config_path)
        seed = int(entry["seed"])
        config["experiment"]["seed"] = seed
        experiment = config["experiment"]
        run_dir = Path(experiment["output_dir"]) / f"{experiment['name']}_s{seed}"
        print(f"{entry['id']}: {run_dir}", flush=True)
        if run_dir.exists():
            if not is_complete(run_dir, config):
                raise RuntimeError(
                    f"Existing run is incomplete or incompatible: {run_dir}"
                )
        else:
            run_training(config_path, seed)
        if not (run_dir / "calibration.json").is_file():
            calibrate_run(run_dir)


def is_complete(run_dir: Path, config: dict) -> bool:
    """Require matching configuration and final artifacts before skipping training."""
    artifacts = (
        "config.yaml",
        "train_log.jsonl",
        "model.pt",
        "timing.json",
        "metrics_val.json",
        "predictions_val.npz",
    )
    if not all((run_dir / filename).is_file() for filename in artifacts):
        return False
    if load_config(run_dir / "config.yaml") != config:
        return False
    count = 0
    with (run_dir / "train_log.jsonl").open(encoding="utf-8") as handle:
        for count, line in enumerate(handle, start=1):
            if json.loads(line)["epoch"] != count:
                return False
    return count == int(config["training"]["epochs"])


if __name__ == "__main__":
    main()
