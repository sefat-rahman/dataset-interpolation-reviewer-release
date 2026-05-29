"""Dataset loaders for Air Quality and Daily Power Consumption."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..models import PixelTransform, PointFrame


PACKAGE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PACKAGE_DIR / "datasets"


def _metadata_from_frame(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {column: frame[column].to_numpy() for column in frame.columns}


def load_air_quality_month(
    month: str,
    *,
    dataset_dir: Path = DATASET_DIR / "air_quality",
    levels: tuple[str, ...] = ("afternoon", "night"),
) -> PointFrame:
    csv_path = dataset_dir / f"air_quality_{month}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Air Quality month CSV not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    level_set = {level.lower() for level in levels}
    frame = frame[frame["level"].astype(str).str.lower().isin(level_set)].copy()
    frame = frame.reset_index(drop=True)
    points = frame[["T", "AH"]].to_numpy(dtype=float)
    return PointFrame(
        label=f"air_quality_{month}",
        points=points,
        x_name="T",
        y_name="AH",
        ids=frame["id"].astype(str).to_numpy(),
        groups=frame["level"].astype(str).str.lower().to_numpy(),
        metadata=_metadata_from_frame(frame),
    )


def load_power_year(
    year: str | int,
    *,
    dataset_dir: Path = DATASET_DIR / "daily_power_consumption",
) -> PointFrame:
    csv_path = dataset_dir / f"seasonal_cluster_points_{int(year)}_balanced.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Daily Power Consumption year CSV not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    points = frame[["lda1_final", "lda2_final"]].to_numpy(dtype=float)
    return PointFrame(
        label=f"daily_power_consumption_{int(year)}",
        points=points,
        x_name="lda1_final",
        y_name="lda2_final",
        ids=frame["id"].astype(str).to_numpy(),
        groups=frame["season"].astype(str).to_numpy(),
        metadata=_metadata_from_frame(frame),
    )


def point_bounds(*frames: PointFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    if not frames:
        raise ValueError("At least one frame is required.")
    points = np.vstack([frame.points for frame in frames])
    padding_x = max((float(points[:, 0].max()) - float(points[:, 0].min())) * 0.03, 1e-9)
    padding_y = max((float(points[:, 1].max()) - float(points[:, 1].min())) * 0.03, 1e-9)
    return (
        (float(points[:, 0].min()) - padding_x, float(points[:, 0].max()) + padding_x),
        (float(points[:, 1].min()) - padding_y, float(points[:, 1].max()) + padding_y),
    )


def build_pixel_transform(
    frames: list[PointFrame] | tuple[PointFrame, ...],
    *,
    width_px: float,
    height_px: float,
) -> PixelTransform:
    x_limits, y_limits = point_bounds(*frames)
    return PixelTransform(x_limits=x_limits, y_limits=y_limits, width_px=width_px, height_px=height_px)


def apply_pixel_transform(frame: PointFrame, transform: PixelTransform) -> PointFrame:
    return PointFrame(
        label=f"{frame.label}_pixel",
        points=transform.transform(frame.points),
        x_name="pixel_x",
        y_name="pixel_y",
        ids=frame.ids,
        groups=frame.groups,
        metadata=frame.metadata,
    )


def load_transition_frames(
    dataset: str,
    source: str,
    target: str,
    *,
    levels: tuple[str, ...],
    transition_space: str,
    width_px: float,
    height_px: float,
    global_air_months: tuple[str, ...],
) -> tuple[PointFrame, PointFrame, PixelTransform | None]:
    if dataset == "air_quality":
        source_frame = load_air_quality_month(source, levels=levels)
        target_frame = load_air_quality_month(target, levels=levels)
        if transition_space != "pixel":
            return source_frame, target_frame, None
        global_frames = [load_air_quality_month(month, levels=levels) for month in global_air_months]
        transform = build_pixel_transform(global_frames, width_px=width_px, height_px=height_px)
        return apply_pixel_transform(source_frame, transform), apply_pixel_transform(target_frame, transform), transform

    if dataset == "daily_power_consumption":
        source_frame = load_power_year(source)
        target_frame = load_power_year(target)
        if transition_space != "pixel":
            return source_frame, target_frame, None
        transform = build_pixel_transform([source_frame, target_frame], width_px=width_px, height_px=height_px)
        return apply_pixel_transform(source_frame, transform), apply_pixel_transform(target_frame, transform), transform

    raise ValueError(f"Unsupported dataset: {dataset}")
