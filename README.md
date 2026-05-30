# PlotPreserve Dataset Interpolation Reviewer Package

This folder is intended to be copied as a clean reviewer repository. It contains:

- `website/`: the static result viewer with precomputed animations and metric line charts.
- `plotpreserve_interpolation/`: independent frame-generation code and bundled datasets.
- `run_interpolation_experiments.py`: the root runner for generating interpolation and perturbation-guided frames.
- `requirements.txt`: Python dependencies for the runner.

The reviewer-facing webpage is the primary entry point. The code is included so reviewers can regenerate the interpolation and perturbation frame CSVs from the bundled datasets.

## GitHub Pages Link

After this folder is pushed to:

```text
https://github.com/sefat-rahman/dataset-interpolation-reviewer-release
```

and GitHub Pages is enabled from the repository root, the reviewer-facing page will be:

```text
https://sefat-rahman.github.io/dataset-interpolation-reviewer-release/
```

The root `index.html` redirects to `website/index.html`, so you can give reviewers the shorter URL above.

## View The Results

From this folder:

```bash
cd website
python -m http.server 8000
```

Then open:

```text
http://localhost:8000
```

The webpage has a button labeled `Open GitHub Repository`. It currently points to:

```text
https://github.com/sefat-rahman/dataset-interpolation-reviewer-release
```

If this package is pushed to a different reviewer repository, update the button link in `website/index.html`.

## What To Do Before Sharing

1. Copy the contents of this folder into the root of the reviewer-release repository.
2. Commit and push to GitHub.
3. In GitHub, open `Settings` -> `Pages`.
4. Under `Build and deployment`, choose `Deploy from a branch`.
5. Select branch `main` and folder `/ (root)`, then save.
6. Wait for the Pages deployment to finish.
7. Share:

```text
https://sefat-rahman.github.io/dataset-interpolation-reviewer-release/
```

## Install Dependencies

From the package root:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Generate Frame CSVs

The default runner writes only frame CSV files. It does not save animations, PNG figures, metadata JSON, or metric-progress CSVs unless explicitly requested.

Default output location:

```text
plotpreserve_interpolation/outputs/
```

Linear interpolation output:

```text
.../linear/<mapping>/<transition>/frames/step_000.csv
.../linear/<mapping>/<transition>/frames/step_001.csv
...
```

Perturbation-guided output:

```text
.../guided/<smoothing>/<variant>/<transition>/linear_frames/step_000.csv
.../guided/<smoothing>/<variant>/<transition>/checked_frames/step_000.csv
...
```

Preview the planned runs:

```bash
python -B run_interpolation_experiments.py --dry-run
```

Daily Power Consumption, 2007 to 2008, three linear mappings:

```bash
python -B run_interpolation_experiments.py --datasets daily_power_consumption --methods linear --source-year 2007 --target-year 2008
```

Air Quality, May to June linear interpolation:

```bash
python -B run_interpolation_experiments.py --datasets air_quality --methods linear --transitions 2004_05_to_2004_06
```

Structural combined perturbation-guided smoothing, 20 random perturbations per frame:

```bash
python -B run_interpolation_experiments.py --datasets daily_power_consumption --methods smoothing --source-year 2007 --target-year 2008 --smoothing-families structural_combined_worst --trials-per-step 20 --perturbation-directions uniform
```

Distributional individual smoothing, 50 random perturbations per frame:

```bash
python -B run_interpolation_experiments.py --datasets daily_power_consumption --methods smoothing --source-year 2007 --target-year 2008 --smoothing-families distributional_individual --trials-per-step 50 --perturbation-directions uniform
```

Optional analysis outputs:

```bash
python -B run_interpolation_experiments.py --save-analysis
python -B run_interpolation_experiments.py --save-analysis --save-figures
```

## Code Structure

- `plotpreserve_interpolation/mapping/`: random, Hungarian, ID-exact, and cluster merge/split mapping.
- `plotpreserve_interpolation/data_modification/`: linear interpolation, merge/split phases, and perturbation candidates.
- `plotpreserve_interpolation/error_checking/`: structural, statistics, distributional, and normalized objective scoring used to select perturbation-guided frames.
- `plotpreserve_interpolation/experiments/`: run presets and end-to-end orchestration.
- `plotpreserve_interpolation/datasets/`: bundled Air Quality and Daily Power Consumption inputs.

The package does not import the older research scripts outside this folder.
