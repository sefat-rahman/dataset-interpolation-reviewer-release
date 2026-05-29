"""Target-progress normalization and aggregation rules from the paper."""

from __future__ import annotations


def normalized_target_progress(value: float, endpoint_value: float, epsilon: float = 1e-12) -> float:
    """Normalize a source-to-candidate distance by the source-to-target distance."""

    if abs(endpoint_value) <= epsilon:
        return 0.0 if abs(value) <= epsilon else 1.0
    return float(value) / float(endpoint_value)


def target_progress_error(value: float, endpoint_value: float, step: int, num_steps: int) -> float:
    """Return |normalized source-to-candidate distance - ideal alpha|."""

    alpha = float(step) / float(num_steps) if num_steps else 0.0
    return abs(normalized_target_progress(value, endpoint_value) - alpha)


def aggregate_scores(values: dict[str, float], mode: str = "worst") -> tuple[float, str]:
    """Aggregate active normalized errors with the paper's mean/worst rules."""

    if not values:
        return 0.0, "none"
    if mode == "worst":
        metric = max(values, key=values.__getitem__)
        return float(values[metric]), metric
    if mode == "mean":
        return float(sum(values.values()) / len(values)), "mean"
    raise ValueError(f"Unsupported aggregation mode: {mode}")


__all__ = [
    "aggregate_scores",
    "normalized_target_progress",
    "target_progress_error",
]
