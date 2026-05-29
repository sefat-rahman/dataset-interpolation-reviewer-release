"""Error Checking module for the clean PlotPreserve interpolation code."""

from .density import compute_density_grid, density_distances
from .metric_sets import DENSITY_METRICS, STATISTICS_METRICS, TOPOLOGY_METRICS
from .statistics import compute_statistics, endpoint_statistics, source_to_candidate_statistics
from .target_progress import aggregate_scores, normalized_target_progress, target_progress_error
from .topology import TopologyState, compute_topology_state, topology_distances


__all__ = [
    "TopologyState",
    "compute_density_grid",
    "compute_statistics",
    "compute_topology_state",
    "DENSITY_METRICS",
    "STATISTICS_METRICS",
    "TOPOLOGY_METRICS",
    "aggregate_scores",
    "density_distances",
    "endpoint_statistics",
    "normalized_target_progress",
    "source_to_candidate_statistics",
    "target_progress_error",
    "topology_distances",
]
