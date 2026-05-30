# PlotPreserve Interpolation Package

This directory is the self-contained reviewer codebase for dataset interpolation.

It bundles the two datasets, implements mapping, data modification, and error checking inside the package, and writes generated frame CSVs to `plotpreserve_interpolation/outputs/` by default. The package does not import the older research scripts elsewhere in the repository.

By default, the runner saves only frame CSVs:

- linear interpolation: `frames/step_000.csv` ... `step_100.csv`
- perturbation-guided smoothing: `linear_frames/step_*.csv` and `checked_frames/step_*.csv`

Metric analysis CSVs, metadata JSON, and quick-look figures are opt-in with `--save-analysis` and `--save-figures`.

Run from the repository directory:

```bash
python -B run_interpolation_experiments.py --dry-run
python -B run_interpolation_experiments.py
python -B -m plotpreserve_interpolation --dry-run
```

Examples:

```bash
# Daily Power Consumption, one transition, three interpolation mappings.
python -B run_interpolation_experiments.py --datasets daily_power_consumption --methods linear --source-year 2007 --target-year 2008

# Air Quality, May to June linear interpolation with cluster merge/split mapping.
python -B run_interpolation_experiments.py --datasets air_quality --methods linear --transitions 2004_05_to_2004_06

# Perturbation-guided structural combined smoothing, 20 random perturbations per frame.
python -B run_interpolation_experiments.py --datasets daily_power_consumption --methods smoothing --source-year 2007 --target-year 2008 --smoothing-families structural_combined_worst --trials-per-step 20 --perturbation-directions uniform
```

Core modules:

- `mapping/`: one-to-one, random, Hungarian, groupwise, many-to-one merge, and one-to-many split correspondence.
- `data_modification/`: linear frames, merge/split transition phases, and perturbation candidates.
- `error_checking/`: statistics, distributional, structural, and normalized objective scores.
- `experiments/`: presets, run-spec construction, and end-to-end pipeline.
