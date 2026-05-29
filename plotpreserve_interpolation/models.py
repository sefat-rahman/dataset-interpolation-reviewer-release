"""Small data models used by the independent interpolation codebase."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PointFrame:
    """A 2D point frame plus per-point metadata."""

    label: str
    points: np.ndarray
    x_name: str = "x"
    y_name: str = "y"
    ids: np.ndarray | None = None
    groups: np.ndarray | None = None
    metadata: dict[str, np.ndarray] | None = None

    @property
    def size(self) -> int:
        return int(self.points.shape[0])


@dataclass(frozen=True)
class PixelTransform:
    """Shared data-to-pixel transform for comparable transition coordinates."""

    x_limits: tuple[float, float]
    y_limits: tuple[float, float]
    width_px: float = 1000.0
    height_px: float = 1000.0

    @property
    def pixel_x_limits(self) -> tuple[float, float]:
        return (0.0, float(self.width_px))

    @property
    def pixel_y_limits(self) -> tuple[float, float]:
        return (0.0, float(self.height_px))

    def transform(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        x0, x1 = self.x_limits
        y0, y1 = self.y_limits
        x_span = x1 - x0 if x1 > x0 else 1.0
        y_span = y1 - y0 if y1 > y0 else 1.0
        x = (values[:, 0] - x0) / x_span * self.width_px
        y = (values[:, 1] - y0) / y_span * self.height_px
        return np.column_stack((x, y))


@dataclass(frozen=True)
class MatchingResult:
    """Aligned source-target point correspondence."""

    source_indices: np.ndarray
    target_indices: np.ndarray
    source_points: np.ndarray
    target_points: np.ndarray
    costs: np.ndarray
    mode: str
    label: str


@dataclass(frozen=True)
class SegmentMapping:
    """Mapping used by one transition segment, including cardinality changes."""

    mode: str
    label: str
    source_representative_points: np.ndarray
    target_representative_points: np.ndarray
    source_to_representative_indices: np.ndarray | None = None
    target_to_representative_indices: np.ndarray | None = None
    source_cluster_labels: np.ndarray | None = None
    target_cluster_labels: np.ndarray | None = None
    source_indices: np.ndarray | None = None
    target_indices: np.ndarray | None = None


@dataclass(frozen=True)
class MetricBundle:
    """All metric values measured from the source frame to another frame."""

    topology: dict[str, float]
    statistics: dict[str, float]
    density: dict[str, float]

    def flat(self) -> dict[str, float]:
        return {**self.topology, **self.statistics, **self.density}


@dataclass(frozen=True)
class TransitionPair:
    """A source-target transition key such as 2004_05_to_2004_06."""

    source: str
    target: str

    @property
    def name(self) -> str:
        return f"{self.source}_to_{self.target}"

    @property
    def label(self) -> str:
        return f"{self.source.replace('_', '-')} to {self.target.replace('_', '-')}"


@dataclass(frozen=True)
class DatasetPreset:
    """Dataset-level defaults exposed by the clean runner."""

    key: str
    display_name: str
    transition_unit: str
    transitions: tuple[TransitionPair, ...]


@dataclass(frozen=True)
class RunSummary:
    """Summary of one generated transition run."""

    label: str
    output_dir: Path
    metadata: dict[str, Any]
