"""Independent experiment pipeline for PlotPreserve dataset interpolation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ..data_modification import (
    PerturbationConfig,
    generate_candidates,
    linear_frame_for_step,
    next_current_after_step,
    phase_target_for_step,
    take_linear_step,
)
from ..datasets.loaders import DATASET_DIR, load_transition_frames, point_bounds
from ..error_checking import (
    DENSITY_METRICS,
    TOPOLOGY_METRICS,
    aggregate_scores,
    compute_density_grid,
    compute_statistics,
    compute_topology_state,
    density_distances,
    topology_distances,
)
from ..mapping import build_mapping
from ..models import MetricBundle, PixelTransform, PointFrame, RunSummary, SegmentMapping, TransitionPair
from ..visualization import save_metric_plot, save_scatter_animation
from .presets import AIR_QUALITY_MONTHS, POWER_MAPPING_MODES, adjacent_pairs, filter_transitions, normalize_smoothing_family, variant_label


PACKAGE_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class MetricContext:
    source_frame: PointFrame
    target_frame: PointFrame
    source_stats: dict[str, float]
    target_stats: dict[str, float]
    source_topology: object
    source_density: np.ndarray
    target_bundle: MetricBundle
    bins: int
    x_limits: tuple[float, float]
    y_limits: tuple[float, float]


@dataclass(frozen=True)
class RunSpec:
    dataset: str
    method: str
    transition: TransitionPair
    mapping_mode: str
    smoothing_family: str | None
    objective: str | None
    perturbation_direction: str
    trials_per_step: int

    @property
    def transition_name(self) -> str:
        return self.transition.name


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def ensure_output_root(path: Path) -> Path:
    resolved = path.resolve()
    if not _is_relative_to(resolved, PACKAGE_DIR):
        raise ValueError(f"Output directory must be inside {PACKAGE_DIR}. Got: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def resolve_transitions(dataset: str, selected: list[str] | None, months: tuple[str, ...]) -> tuple[TransitionPair, ...]:
    if dataset == "air_quality":
        return filter_transitions(adjacent_pairs(months), selected)
    return filter_transitions((TransitionPair("2007", "2008"), TransitionPair("2008", "2009")), selected)


def iter_specs(args) -> Iterable[RunSpec]:
    for dataset in args.datasets:
        transitions = resolve_transitions(dataset, args.transitions, tuple(args.months))
        if args.source_year is not None and args.target_year is not None and dataset == "daily_power_consumption":
            transitions = filter_transitions((TransitionPair(str(args.source_year), str(args.target_year)),), args.transitions)
        for transition in transitions:
            if "linear" in args.methods:
                mapping_modes = ["cluster_merge_split"] if dataset == "air_quality" else list(args.power_mapping_modes)
                for mapping_mode in mapping_modes:
                    yield RunSpec(dataset, "linear", transition, mapping_mode, None, None, "none", 0)
            if "smoothing" in args.methods:
                mapping_mode = "cluster_merge_split" if dataset == "air_quality" else args.smoothing_mapping_mode
                for trials in args.trials_per_step:
                    for direction in args.perturbation_directions:
                        for selected_family in args.smoothing_families:
                            family = normalize_smoothing_family(selected_family)
                            if family == "topology_combined_worst":
                                yield RunSpec(dataset, "smoothing", transition, mapping_mode, family, "topology_combined_worst", direction, trials)
                            elif family == "density_combined_worst":
                                yield RunSpec(dataset, "smoothing", transition, mapping_mode, family, "density_combined_worst", direction, trials)
                            elif family == "topology_individual":
                                for metric in TOPOLOGY_METRICS:
                                    yield RunSpec(dataset, "smoothing", transition, mapping_mode, family, metric, direction, trials)
                            elif family == "density_individual":
                                for metric in DENSITY_METRICS:
                                    yield RunSpec(dataset, "smoothing", transition, mapping_mode, family, metric, direction, trials)
                            else:
                                raise ValueError(f"Unsupported smoothing family: {family}")


def frame_csv_path(frames_dir: Path, step: int) -> Path:
    return frames_dir / f"step_{step:03d}.csv"


def save_frame(points: np.ndarray, output_path: Path, *, x_name: str, y_name: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["point_index", x_name, y_name])
        for index, point in enumerate(np.asarray(points, dtype=float)):
            writer.writerow([index, float(point[0]), float(point[1])])


def save_rows(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(data: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def frames_complete(frames_dir: Path, num_steps: int) -> bool:
    return frames_dir.exists() and all(frame_csv_path(frames_dir, step).exists() for step in range(num_steps + 1))


def should_save_analysis(args) -> bool:
    return bool(getattr(args, "save_analysis", False))


def should_save_figures(args) -> bool:
    return bool(getattr(args, "save_figures", False)) and not bool(getattr(args, "no_figures", False))


def compute_bundle(points: np.ndarray, context: MetricContext) -> MetricBundle:
    topology_state = compute_topology_state(points)
    topology = topology_distances(context.source_topology, topology_state)
    density_grid = compute_density_grid(points, bins=context.bins, x_limits=context.x_limits, y_limits=context.y_limits)
    density = density_distances(context.source_density, density_grid)
    statistics = compute_statistics(points)
    return MetricBundle(topology=topology, statistics=statistics, density=density)


def build_metric_context(source_frame: PointFrame, target_frame: PointFrame, *, bins: int, x_limits: tuple[float, float], y_limits: tuple[float, float]) -> MetricContext:
    source_stats = compute_statistics(source_frame.points)
    target_stats = compute_statistics(target_frame.points)
    source_topology = compute_topology_state(source_frame.points)
    source_density = compute_density_grid(source_frame.points, bins=bins, x_limits=x_limits, y_limits=y_limits)
    placeholder = MetricContext(
        source_frame=source_frame,
        target_frame=target_frame,
        source_stats=source_stats,
        target_stats=target_stats,
        source_topology=source_topology,
        source_density=source_density,
        target_bundle=MetricBundle({}, {}, {}),
        bins=bins,
        x_limits=x_limits,
        y_limits=y_limits,
    )
    target_bundle = compute_bundle(target_frame.points, placeholder)
    return MetricContext(
        source_frame=source_frame,
        target_frame=target_frame,
        source_stats=source_stats,
        target_stats=target_stats,
        source_topology=source_topology,
        source_density=source_density,
        target_bundle=target_bundle,
        bins=bins,
        x_limits=x_limits,
        y_limits=y_limits,
    )


def ideal_value(metric: str, alpha: float, context: MetricContext) -> float:
    if metric in context.source_stats:
        return float(context.source_stats[metric] + alpha * (context.target_stats[metric] - context.source_stats[metric]))
    target = context.target_bundle.flat().get(metric, 0.0)
    return float(alpha * target)


def normalized_error(metric: str, value: float, alpha: float, context: MetricContext) -> float:
    if metric in context.source_stats:
        source = context.source_stats[metric]
        target = context.target_stats[metric]
        denom = abs(target - source)
        normalized = 0.0 if denom <= 1e-12 else abs(value - source) / denom
    else:
        endpoint = context.target_bundle.flat().get(metric, 0.0)
        normalized = 0.0 if abs(endpoint) <= 1e-12 and abs(value) <= 1e-12 else (1.0 if abs(endpoint) <= 1e-12 else value / endpoint)
    return float(abs(normalized - alpha))


def score_bundle(bundle: MetricBundle, context: MetricContext, *, objective: str, step: int, num_steps: int) -> tuple[float, str, dict[str, float]]:
    alpha = step / num_steps if num_steps else 0.0
    flat = bundle.flat()
    if objective == "topology_combined_worst":
        metrics = TOPOLOGY_METRICS
        mode = "worst"
    elif objective == "density_combined_worst":
        metrics = DENSITY_METRICS
        mode = "worst"
    elif objective in TOPOLOGY_METRICS or objective in DENSITY_METRICS:
        metrics = (objective,)
        mode = "worst"
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    errors = {metric: normalized_error(metric, float(flat[metric]), alpha, context) for metric in metrics}
    score, score_metric = aggregate_scores(errors, mode)
    return score, score_metric, errors


def build_row(
    *,
    step: int,
    num_steps: int,
    phase: str,
    phase_alpha: float,
    linear_bundle: MetricBundle,
    checked_bundle: MetricBundle | None,
    context: MetricContext,
    selected_is_perturbed: bool = False,
    selected_score: float | None = None,
    score_metric: str | None = None,
) -> dict[str, object]:
    alpha = step / num_steps if num_steps else 0.0
    row: dict[str, object] = {
        "step": step,
        "alpha": alpha,
        "phase": phase,
        "phase_alpha": phase_alpha,
        "selected_is_perturbed": selected_is_perturbed,
    }
    if selected_score is not None:
        row["selected_score"] = float(selected_score)
        row["score_metric"] = score_metric or ""
    linear_flat = linear_bundle.flat()
    checked_flat = checked_bundle.flat() if checked_bundle is not None else {}
    for metric in (*TOPOLOGY_METRICS, *context.source_stats.keys(), *DENSITY_METRICS):
        row[f"ideal_{metric}"] = ideal_value(metric, alpha, context)
        row[f"linear_{metric}"] = float(linear_flat.get(metric, 0.0))
        row[f"linear_normalized_error_{metric}"] = normalized_error(metric, float(linear_flat.get(metric, 0.0)), alpha, context)
        if checked_bundle is not None:
            row[f"checked_{metric}"] = float(checked_flat.get(metric, 0.0))
            row[f"checked_normalized_error_{metric}"] = normalized_error(metric, float(checked_flat.get(metric, 0.0)), alpha, context)
    return row


def metric_for_plot(spec: RunSpec) -> str:
    if spec.objective == "density_combined_worst":
        return "l2_norm"
    if spec.objective == "topology_combined_worst":
        return "wasserstein_h0"
    return spec.objective or "wasserstein_h0"


def run_output_dir(output_root: Path, spec: RunSpec) -> Path:
    if spec.method == "linear":
        return output_root / spec.dataset / "linear" / spec.mapping_mode / spec.transition_name
    variant = variant_label(spec.perturbation_direction, spec.trials_per_step)
    base = output_root / spec.dataset / "guided" / str(spec.smoothing_family) / variant
    if spec.objective and spec.objective != spec.smoothing_family:
        base = base / str(spec.objective)
    return base / spec.transition_name


def load_and_map(spec: RunSpec, args) -> tuple[PointFrame, PointFrame, SegmentMapping, PixelTransform | None]:
    source, target, transform = load_transition_frames(
        spec.dataset,
        spec.transition.source,
        spec.transition.target,
        levels=tuple(level.lower() for level in args.levels),
        transition_space=args.transition_space,
        width_px=args.transition_width_px,
        height_px=args.transition_height_px,
        global_air_months=tuple(args.global_months),
    )
    source, target, mapping = build_mapping(
        spec.dataset,
        source,
        target,
        mapping_mode=spec.mapping_mode,
        seed=args.seed,
        kmeans_n_init=args.kmeans_n_init,
    )
    return source, target, mapping, transform


def run_linear(spec: RunSpec, args, output_root: Path) -> RunSummary:
    output_dir = run_output_dir(output_root, spec)
    frames_dir = output_dir / "frames"
    progress_path = output_dir / "analysis" / "metric_progress.csv"
    analysis_requested = should_save_analysis(args)
    figures_requested = should_save_figures(args)
    metrics_needed = analysis_requested or figures_requested
    if (
        frames_complete(frames_dir, args.num_steps)
        and (not analysis_requested or progress_path.exists())
        and not args.overwrite
    ):
        return RunSummary(spec.transition_name, output_dir, {"skipped": True})
    source, target, mapping, transform = load_and_map(spec, args)
    x_limits, y_limits = point_bounds(source, target)
    if transform is not None:
        x_limits, y_limits = transform.pixel_x_limits, transform.pixel_y_limits
    context = build_metric_context(source, target, bins=args.bins, x_limits=x_limits, y_limits=y_limits) if metrics_needed else None
    rows: list[dict[str, object]] = []
    frames: list[np.ndarray] = []
    for step in range(args.num_steps + 1):
        points, phase, phase_alpha = linear_frame_for_step(
            source.points,
            target.points,
            mapping,
            step=step,
            num_steps=args.num_steps,
            merge_steps=args.merge_steps,
            split_step=args.split_step,
        )
        if context is not None:
            bundle = compute_bundle(points, context)
            row = build_row(
                step=step,
                num_steps=args.num_steps,
                phase=phase,
                phase_alpha=phase_alpha,
                linear_bundle=bundle,
                checked_bundle=None,
                context=context,
            )
            rows.append(row)
        if figures_requested:
            frames.append(points)
        save_frame(points, frame_csv_path(frames_dir, step), x_name=source.x_name, y_name=source.y_name)
    metadata = {
        "dataset": spec.dataset,
        "method": "linear_interpolation",
        "transition": spec.transition_name,
        "mapping_mode": mapping.mode,
        "mapping_label": mapping.label,
        "output_dir": str(output_dir),
        "data_dir": str(DATASET_DIR),
    }
    if analysis_requested:
        save_rows(rows, progress_path)
        save_json(metadata, output_dir / "transition_metadata.json")
    if figures_requested:
        title = f"{spec.dataset} | linear interpolation | {spec.transition.label} | {mapping.label}"
        save_scatter_animation(frames, output_dir / "visualization" / "scatter_animation.gif", x_limits=x_limits, y_limits=y_limits, title=title, fps=args.fps)
        plot_metric = metric_for_plot(spec)
        save_metric_plot(rows, output_dir / "visualization" / f"{plot_metric}_progress.png", metric=plot_metric, title=title, include_checked=False)
    return RunSummary(spec.transition_name, output_dir, metadata)


def choose_candidate(
    candidates: np.ndarray,
    baseline_points: np.ndarray,
    baseline_bundle: MetricBundle,
    context: MetricContext,
    *,
    objective: str,
    step: int,
    num_steps: int,
) -> tuple[np.ndarray, MetricBundle, float, str, bool]:
    best_points = np.asarray(baseline_points, dtype=float)
    best_bundle = baseline_bundle
    best_score, best_metric, _ = score_bundle(best_bundle, context, objective=objective, step=step, num_steps=num_steps)
    used = False
    for candidate in candidates:
        bundle = compute_bundle(candidate, context)
        score, score_metric, _ = score_bundle(bundle, context, objective=objective, step=step, num_steps=num_steps)
        if score < best_score:
            best_points = np.asarray(candidate, dtype=float)
            best_bundle = bundle
            best_score = score
            best_metric = score_metric
            used = True
    return best_points, best_bundle, best_score, best_metric, used


def run_smoothing(spec: RunSpec, args, output_root: Path) -> RunSummary:
    output_dir = run_output_dir(output_root, spec)
    checked_dir = output_dir / "checked_frames"
    linear_dir = output_dir / "linear_frames"
    progress_path = output_dir / "analysis" / "metric_progress.csv"
    analysis_requested = should_save_analysis(args)
    figures_requested = should_save_figures(args)
    if (
        frames_complete(checked_dir, args.num_steps)
        and frames_complete(linear_dir, args.num_steps)
        and (not analysis_requested or progress_path.exists())
        and not args.overwrite
    ):
        return RunSummary(spec.transition_name, output_dir, {"skipped": True})
    if spec.objective is None:
        raise ValueError("Smoothing run requires an objective.")
    source, target, mapping, transform = load_and_map(spec, args)
    x_limits, y_limits = point_bounds(source, target)
    if transform is not None:
        x_limits, y_limits = transform.pixel_x_limits, transform.pixel_y_limits
    context = build_metric_context(source, target, bins=args.bins, x_limits=x_limits, y_limits=y_limits)
    rng = np.random.default_rng(args.seed)
    config = PerturbationConfig(trials_per_step=spec.trials_per_step, direction=spec.perturbation_direction)
    rows: list[dict[str, object]] = []
    checked_frames: list[np.ndarray] = []
    linear_frames: list[np.ndarray] = []

    current = np.asarray(source.points, dtype=float)
    for step in range(args.num_steps + 1):
        linear_points, phase, phase_alpha = linear_frame_for_step(
            source.points,
            target.points,
            mapping,
            step=step,
            num_steps=args.num_steps,
            merge_steps=args.merge_steps,
            split_step=args.split_step,
        )
        if step == 0:
            checked_points = np.asarray(linear_points, dtype=float)
            checked_bundle = compute_bundle(checked_points, context)
            selected_score, score_metric, _ = score_bundle(checked_bundle, context, objective=spec.objective, step=step, num_steps=args.num_steps)
        else:
            phase_target, remaining, phase = phase_target_for_step(
                current,
                target.points,
                mapping,
                step=step,
                num_steps=args.num_steps,
                merge_steps=args.merge_steps,
                split_step=args.split_step,
            )
            route_linear = take_linear_step(current, phase_target, remaining)
            linear_points = route_linear
            candidates = generate_candidates(route_linear, current, phase_target, remaining, config, rng)
            baseline_bundle = compute_bundle(route_linear, context)
            checked_points, checked_bundle, selected_score, score_metric, used = choose_candidate(
                candidates,
                route_linear,
                baseline_bundle,
                context,
                objective=spec.objective,
                step=step,
                num_steps=args.num_steps,
            )
            current = next_current_after_step(checked_points, mapping, step=step, merge_steps=args.merge_steps, split_step=args.split_step)
        linear_bundle = compute_bundle(linear_points, context)
        row = build_row(
            step=step,
            num_steps=args.num_steps,
            phase=phase,
            phase_alpha=phase_alpha,
            linear_bundle=linear_bundle,
            checked_bundle=checked_bundle,
            context=context,
            selected_is_perturbed=bool(step > 0 and not np.allclose(checked_points, linear_points)),
            selected_score=selected_score,
            score_metric=score_metric,
        )
        row["objective"] = spec.objective
        rows.append(row)
        if figures_requested:
            checked_frames.append(checked_points)
            linear_frames.append(linear_points)
        save_frame(checked_points, frame_csv_path(checked_dir, step), x_name=source.x_name, y_name=source.y_name)
        save_frame(linear_points, frame_csv_path(linear_dir, step), x_name=source.x_name, y_name=source.y_name)

    metadata = {
        "dataset": spec.dataset,
        "method": "perturbation_guided",
        "transition": spec.transition_name,
        "mapping_mode": mapping.mode,
        "mapping_label": mapping.label,
        "smoothing_family": spec.smoothing_family,
        "objective": spec.objective,
        "perturbation_direction": spec.perturbation_direction,
        "trials_per_step": spec.trials_per_step,
        "output_dir": str(output_dir),
        "data_dir": str(DATASET_DIR),
    }
    if analysis_requested:
        save_rows(rows, progress_path)
        save_json(metadata, output_dir / "transition_metadata.json")
    if figures_requested:
        title = (
            f"{spec.dataset} | perturbation guided transition | {spec.transition.label} | {mapping.label}\n"
            f"{spec.objective} | {spec.trials_per_step} perturbations/step | Perturbation Direction: {spec.perturbation_direction.title()}"
        )
        save_scatter_animation(checked_frames, output_dir / "visualization" / "scatter_animation.gif", x_limits=x_limits, y_limits=y_limits, title=title, fps=args.fps, point_color="red")
        plot_metric = metric_for_plot(spec)
        save_metric_plot(rows, output_dir / "visualization" / f"{plot_metric}_progress.png", metric=plot_metric, title=title, include_checked=True)
    return RunSummary(spec.transition_name, output_dir, metadata)


def run_spec(spec: RunSpec, args, output_root: Path) -> RunSummary:
    if spec.method == "linear":
        return run_linear(spec, args, output_root)
    if spec.method == "smoothing":
        return run_smoothing(spec, args, output_root)
    raise ValueError(f"Unsupported method: {spec.method}")


def write_manifest(rows: list[RunSummary], output_root: Path) -> None:
    manifest_rows = [
        {
            "label": row.label,
            "output_dir": str(row.output_dir),
            **{f"metadata_{key}": value for key, value in row.metadata.items() if isinstance(value, (str, int, float, bool))},
        }
        for row in rows
    ]
    if manifest_rows:
        save_rows(manifest_rows, output_root / "run_manifest.csv")
