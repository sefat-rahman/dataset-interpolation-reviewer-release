"""Convenience entry point for Daily Power Consumption linear baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import RunSpec, ensure_output_root, run_spec, write_manifest
from ..models import TransitionPair


sys.dont_write_bytecode = True
PACKAGE_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run independent Daily Power Consumption linear baselines.")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_DIR / "outputs" / "daily_power_consumption_linear")
    parser.add_argument("--source-year", default="2007")
    parser.add_argument("--target-year", default="2008")
    parser.add_argument("--mapping-modes", nargs="+", default=["hungarian_optimal", "id_exact", "random_any"])
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--kmeans-n-init", type=int, default=20)
    parser.add_argument("--merge-steps", type=int, default=10)
    parser.add_argument("--split-step", type=int, default=90)
    parser.add_argument("--transition-space", choices=("raw", "pixel"), default="pixel")
    parser.add_argument("--transition-width-px", type=float, default=1000.0)
    parser.add_argument("--transition-height-px", type=float, default=1000.0)
    parser.add_argument("--global-months", nargs="+", default=[])
    parser.add_argument("--levels", nargs="+", default=["afternoon", "night"])
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--save-analysis",
        action="store_true",
        help="Also save metric_progress.csv and transition_metadata.json. By default, only frame CSVs are written.",
    )
    parser.add_argument("--save-figures", action="store_true", help="Also save quick-look GIF/PNG figures.")
    parser.add_argument("--no-figures", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = ensure_output_root(args.output_dir)
    summaries = []
    for mapping_mode in args.mapping_modes:
        spec = RunSpec(
            dataset="daily_power_consumption",
            method="linear",
            transition=TransitionPair(str(args.source_year), str(args.target_year)),
            mapping_mode=mapping_mode,
            smoothing_family=None,
            objective=None,
            perturbation_direction="none",
            trials_per_step=0,
        )
        summaries.append(run_spec(spec, args, output_root))
    if args.save_analysis:
        write_manifest(summaries, output_root)


if __name__ == "__main__":
    main()
