"""Linear transition operators, including cardinality merge/split phases."""

from __future__ import annotations

import numpy as np

from ..models import SegmentMapping


LINEAR_INTERPOLATION_DESCRIPTION = (
    "Move mapped source points toward target positions over a fixed number of steps. "
    "Unequal-cardinality Air Quality transitions use cluster-centroid merge/split phases."
)


def take_linear_step(current_points: np.ndarray, target_points: np.ndarray, remaining_steps: int) -> np.ndarray:
    if remaining_steps <= 0:
        return np.asarray(target_points, dtype=float)
    return np.asarray(current_points + (target_points - current_points) / float(remaining_steps), dtype=float)


def linear_frame_for_step(
    source_points: np.ndarray,
    target_points: np.ndarray,
    mapping: SegmentMapping,
    *,
    step: int,
    num_steps: int,
    merge_steps: int,
    split_step: int,
) -> tuple[np.ndarray, str, float]:
    """Return the interpolation-only frame for a step."""

    alpha = step / num_steps if num_steps else 0.0
    if mapping.mode == "many_to_one":
        if mapping.source_to_representative_indices is None:
            raise ValueError("Many-to-one mapping is missing source_to_representative_indices.")
        if step <= merge_steps:
            phase_alpha = step / merge_steps if merge_steps else 1.0
            destinations = mapping.source_representative_points[mapping.source_to_representative_indices]
            points = (1.0 - phase_alpha) * source_points + phase_alpha * destinations
            return np.asarray(points, dtype=float), "merge_to_centroids", phase_alpha
        phase_alpha = (step - merge_steps) / max(num_steps - merge_steps, 1)
        points = (1.0 - phase_alpha) * mapping.source_representative_points + phase_alpha * mapping.target_representative_points
        return np.asarray(points, dtype=float), "centroids_to_target", phase_alpha

    if mapping.mode == "one_to_many":
        if mapping.target_to_representative_indices is None:
            raise ValueError("One-to-many mapping is missing target_to_representative_indices.")
        if step <= split_step:
            phase_alpha = step / split_step if split_step else 1.0
            points = (1.0 - phase_alpha) * mapping.source_representative_points + phase_alpha * mapping.target_representative_points
            return np.asarray(points, dtype=float), "source_to_split_centroids", phase_alpha
        phase_alpha = (step - split_step) / max(num_steps - split_step, 1)
        starts = mapping.target_representative_points[mapping.target_to_representative_indices]
        points = (1.0 - phase_alpha) * starts + phase_alpha * target_points
        return np.asarray(points, dtype=float), "split_centroids_to_target", phase_alpha

    points = (1.0 - alpha) * mapping.source_representative_points + alpha * mapping.target_representative_points
    return np.asarray(points, dtype=float), "one_to_one_linear", alpha


def phase_target_for_step(
    current_points: np.ndarray,
    target_points: np.ndarray,
    mapping: SegmentMapping,
    *,
    step: int,
    num_steps: int,
    merge_steps: int,
    split_step: int,
) -> tuple[np.ndarray, int, str]:
    """Return target and remaining steps for the current iterative phase."""

    if mapping.mode == "many_to_one":
        if mapping.source_to_representative_indices is None:
            raise ValueError("Many-to-one mapping is missing source_to_representative_indices.")
        if step <= merge_steps:
            return (
                mapping.source_representative_points[mapping.source_to_representative_indices],
                max(merge_steps - step + 1, 1),
                "merge_to_centroids",
            )
        return mapping.target_representative_points, max(num_steps - step + 1, 1), "centroids_to_target"

    if mapping.mode == "one_to_many":
        if step <= split_step:
            return mapping.target_representative_points, max(split_step - step + 1, 1), "source_to_split_centroids"
        return target_points, max(num_steps - step + 1, 1), "split_centroids_to_target"

    return mapping.target_representative_points, max(num_steps - step + 1, 1), "one_to_one_linear"


def next_current_after_step(selected_points: np.ndarray, mapping: SegmentMapping, *, step: int, merge_steps: int, split_step: int) -> np.ndarray:
    if mapping.mode == "many_to_one" and step == merge_steps:
        return np.asarray(mapping.source_representative_points, dtype=float)
    if mapping.mode == "one_to_many" and step == split_step:
        if mapping.target_to_representative_indices is None:
            raise ValueError("One-to-many mapping is missing target_to_representative_indices.")
        return np.asarray(selected_points[mapping.target_to_representative_indices], dtype=float)
    return np.asarray(selected_points, dtype=float)


__all__ = [
    "LINEAR_INTERPOLATION_DESCRIPTION",
    "linear_frame_for_step",
    "next_current_after_step",
    "phase_target_for_step",
    "take_linear_step",
]
