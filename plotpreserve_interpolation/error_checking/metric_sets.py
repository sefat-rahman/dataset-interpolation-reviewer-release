"""Metric groups used by the dataset-interpolation experiments."""

from __future__ import annotations

STATISTICS_METRICS = ("mean_x", "mean_y", "std_x", "std_y", "correlation")
DENSITY_METRICS = ("l2_norm", "l2_inf")
TOPOLOGY_METRICS = ("bottleneck_h0", "bottleneck_h1", "wasserstein_h0", "wasserstein_h1")


__all__ = [
    "DENSITY_METRICS",
    "STATISTICS_METRICS",
    "TOPOLOGY_METRICS",
]
