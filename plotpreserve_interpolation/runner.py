"""Unified independent runner for PlotPreserve dataset interpolation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .experiments.pipeline import ensure_output_root, iter_specs, run_spec, write_manifest
from .experiments.presets import (
    AIR_QUALITY_LEVELS,
    AIR_QUALITY_MONTHS,
    MAIN_POWER_MAPPING_MODES,
    POWER_MAPPING_MODES,
    SMOOTHING_FAMILIES,
)


sys.dont_write_bytecode = True
PACKAGE_DIR = Path(__file__).resolve().parent


def public_label(value: object) -> str:
    return (
        str(value)
        .replace("topology", "structural")
        .replace("Topology", "Structural")
        .replace("density", "distributional")
        .replace("Density", "Distributional")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the independent PlotPreserve dataset-interpolation codebase. "
            "All bundled data, code, and default outputs live inside plotpreserve_interpolation/."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("air_quality", "daily_power_consumption"),
        default=["air_quality", "daily_power_consumption"],
    )
    parser.add_argument("--methods", nargs="+", choices=("linear", "smoothing"), default=["linear", "smoothing"])
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_DIR / "outputs")
    parser.add_argument(
        "--smoothing-families",
        nargs="+",
        choices=SMOOTHING_FAMILIES,
        default=["structural_combined_worst"],
    )
    parser.add_argument("--trials-per-step", nargs="+", type=int, default=[20])
    parser.add_argument(
        "--perturbation-directions",
        nargs="+",
        choices=("uniform", "orthogonal"),
        default=["uniform"],
    )
    parser.add_argument("--transitions", nargs="+", default=None, help="Optional names such as 2004_05_to_2004_06.")
    parser.add_argument("--months", nargs="+", default=list(AIR_QUALITY_MONTHS))
    parser.add_argument("--global-months", nargs="+", default=list(AIR_QUALITY_MONTHS))
    parser.add_argument("--levels", nargs="+", default=list(AIR_QUALITY_LEVELS))
    parser.add_argument("--source-year", type=int, default=None)
    parser.add_argument("--target-year", type=int, default=None)
    parser.add_argument(
        "--power-mapping-modes",
        nargs="+",
        choices=POWER_MAPPING_MODES,
        default=list(MAIN_POWER_MAPPING_MODES),
    )
    parser.add_argument(
        "--smoothing-mapping-mode",
        choices=POWER_MAPPING_MODES,
        default="hungarian_optimal",
        help="Daily Power Consumption mapping mode used by perturbation-guided runs.",
    )
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--merge-steps", type=int, default=10)
    parser.add_argument("--split-step", type=int, default=90)
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--kmeans-n-init", type=int, default=20)
    parser.add_argument("--transition-space", choices=("raw", "pixel"), default="pixel")
    parser.add_argument("--transition-width-px", type=float, default=1000.0)
    parser.add_argument("--transition-height-px", type=float, default=1000.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--save-analysis",
        action="store_true",
        help="Also save metric_progress.csv and transition_metadata.json. By default, only frame CSVs are written.",
    )
    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Also save quick-look GIF/PNG figures. The reviewer artifact webpage already contains precomputed figures.",
    )
    parser.add_argument("--no-figures", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="Print the planned in-package runs without executing them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = list(iter_specs(args))
    output_root = args.output_dir.resolve()
    print(f"Prepared {len(specs)} in-package run(s). Output root: {output_root}")
    for index, spec in enumerate(specs, start=1):
        label = " | ".join(
            str(part)
            for part in (
                spec.dataset,
                spec.method,
                spec.transition_name,
                spec.mapping_mode,
                public_label(spec.smoothing_family or ""),
                public_label(spec.objective or ""),
                spec.perturbation_direction if spec.method == "smoothing" else "",
                spec.trials_per_step if spec.method == "smoothing" else "",
            )
            if part != ""
        )
        print(f"[{index}/{len(specs)}] {label}")
    if args.dry_run:
        return
    output_root = ensure_output_root(output_root)
    summaries = []
    for index, spec in enumerate(specs, start=1):
        print(f"[{index}/{len(specs)}] Running {spec.dataset} {spec.method} {spec.transition_name}")
        summaries.append(run_spec(spec, args, output_root))
    if args.save_analysis:
        write_manifest(summaries, output_root)
        print(f"Finished. Manifest: {output_root / 'run_manifest.csv'}")
    else:
        print(f"Finished. Frame CSVs were written under: {output_root}")


if __name__ == "__main__":
    main()
