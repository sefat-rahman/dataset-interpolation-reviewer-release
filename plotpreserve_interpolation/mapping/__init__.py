"""Mapping module for the clean PlotPreserve interpolation code."""

from .correspondence import (
    MAPPING_DESCRIPTIONS,
    MatchingResult,
    SegmentMapping,
    build_air_quality_mapping,
    build_mapping,
    build_power_mapping,
    compute_exact_id_matching,
    compute_groupwise_matching,
    compute_hungarian_matching,
    compute_random_matching,
    shared_id_subset,
    subset_frame,
)


__all__ = [
    "MAPPING_DESCRIPTIONS",
    "MatchingResult",
    "SegmentMapping",
    "build_air_quality_mapping",
    "build_mapping",
    "build_power_mapping",
    "compute_exact_id_matching",
    "compute_groupwise_matching",
    "compute_hungarian_matching",
    "compute_random_matching",
    "shared_id_subset",
    "subset_frame",
]
