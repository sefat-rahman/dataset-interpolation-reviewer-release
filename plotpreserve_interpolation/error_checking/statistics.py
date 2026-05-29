"""Statistical property checks."""

from __future__ import annotations

import numpy as np


def compute_statistics(points: np.ndarray) -> dict[str, float]:
    values = np.asarray(points, dtype=float)
    if values.size == 0:
        return {name: 0.0 for name in ("mean_x", "mean_y", "std_x", "std_y", "correlation")}
    x = values[:, 0]
    y = values[:, 1]
    if x.size <= 1 or np.std(x) == 0.0 or np.std(y) == 0.0:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(x, y)[0, 1])
    return {
        "mean_x": float(np.mean(x)),
        "mean_y": float(np.mean(y)),
        "std_x": float(np.std(x, ddof=0)),
        "std_y": float(np.std(y, ddof=0)),
        "correlation": correlation,
    }


def source_to_candidate_statistics(source_stats: dict[str, float], candidate_stats: dict[str, float]) -> dict[str, float]:
    return {name: abs(float(candidate_stats[name]) - float(source_stats[name])) for name in source_stats}


def endpoint_statistics(source_stats: dict[str, float], target_stats: dict[str, float]) -> dict[str, float]:
    return {name: abs(float(target_stats[name]) - float(source_stats[name])) for name in source_stats}
