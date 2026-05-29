"""Grid-density property checks."""

from __future__ import annotations

import numpy as np


def compute_density_grid(
    points: np.ndarray,
    *,
    bins: int,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
) -> np.ndarray:
    values = np.asarray(points, dtype=float)
    histogram, _, _ = np.histogram2d(
        values[:, 0],
        values[:, 1],
        bins=int(bins),
        range=[list(x_limits), list(y_limits)],
    )
    total = float(np.sum(histogram))
    if total <= 0.0:
        return histogram
    return histogram / total


def density_distances(reference_grid: np.ndarray, other_grid: np.ndarray) -> dict[str, float]:
    delta = np.asarray(other_grid, dtype=float) - np.asarray(reference_grid, dtype=float)
    return {
        "l2_norm": float(np.linalg.norm(delta.ravel(), ord=2)),
        "l2_inf": float(np.linalg.norm(delta.ravel(), ord=np.inf)),
    }
