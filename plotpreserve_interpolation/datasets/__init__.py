"""Bundled datasets and loaders for the independent interpolation codebase."""

from .loaders import (
    DATASET_DIR,
    load_air_quality_month,
    load_power_year,
    load_transition_frames,
)

__all__ = [
    "DATASET_DIR",
    "load_air_quality_month",
    "load_power_year",
    "load_transition_frames",
]
