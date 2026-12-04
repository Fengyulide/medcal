from __future__ import annotations

import argparse
from pathlib import Path

from medcal.evaluate import calibrate_run, evaluate_run
from medcal.train import run_training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="medcal")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train one model")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--seed", type=int, required=True)
    calibrate_parser = commands.add_parser("calibrate", help="Fit on calib only")
    calibrate_parser.add_argument("--run", type=Path, required=True)
    evaluate_parser = commands.add_parser("evaluate", help="Score a frozen run")
    evaluate_parser.add_argument("--run", type=Path, required=True)
    evaluate_parser.add_argument("--split", choices=("val", "test"), required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "train":
        run_dir = run_training(args.config, args.seed)
        print(f"run directory: {run_dir}")
    elif args.command == "calibrate":
        print(calibrate_run(args.run))
    else:
        print(evaluate_run(args.run, args.split))


if __name__ == "__main__":
    main()
