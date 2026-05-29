"""Perturbation candidate generation for guided transitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerturbationConfig:
    trials_per_step: int
    direction: str = "uniform"
    min_step_size: float = 0.0
    local_step_scale: float = 1.0
    nn_cap_fraction: float = 0.25


PERTURBATION_DESCRIPTIONS = {
    "uniform": "Sample random-direction perturbation candidates around the current linear step.",
    "orthogonal": "Sample perturbations orthogonal to the remaining source-to-target travel vector.",
}


def nearest_neighbor_distances(points: np.ndarray) -> np.ndarray:
    if points.shape[0] <= 1:
        return np.full(points.shape[0], np.inf, dtype=float)
    deltas = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(deltas * deltas, axis=2))
    np.fill_diagonal(distances, np.inf)
    return np.min(distances, axis=1)


def uniform_direction_candidates(
    base_points: np.ndarray,
    strength_limits: np.ndarray,
    *,
    trials_per_step: int,
    rng: np.random.Generator,
    min_step_size: float = 0.0,
) -> np.ndarray:
    trials = int(trials_per_step)
    if trials <= 0:
        return np.empty((0, *base_points.shape), dtype=float)
    point_count = int(base_points.shape[0])
    angles = rng.uniform(0.0, 2.0 * np.pi, size=(trials, point_count, 1))
    directions = np.concatenate((np.cos(angles), np.sin(angles)), axis=2)
    upper = np.asarray(strength_limits, dtype=float).reshape(1, point_count, 1)
    lower = np.minimum(float(min_step_size), upper)
    magnitudes = rng.uniform(lower, upper, size=(trials, point_count, 1))
    return np.asarray(base_points, dtype=float)[None, :, :] + directions * magnitudes


def orthogonal_candidates(
    base_points: np.ndarray,
    phase_target_points: np.ndarray,
    remaining_steps: int,
    config: PerturbationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    trials = int(config.trials_per_step)
    if trials <= 0:
        return np.empty((0, *base_points.shape), dtype=float)
    travel = np.asarray(phase_target_points, dtype=float) - np.asarray(base_points, dtype=float)
    orthogonal = np.column_stack((-travel[:, 1], travel[:, 0]))
    norms = np.linalg.norm(orthogonal, axis=1, keepdims=True)
    zero_mask = norms[:, 0] == 0.0
    if np.any(zero_mask):
        fallback = rng.normal(size=(int(np.sum(zero_mask)), 2))
        fallback_norms = np.linalg.norm(fallback, axis=1, keepdims=True)
        fallback_norms[fallback_norms == 0.0] = 1.0
        orthogonal[zero_mask] = fallback / fallback_norms
        norms = np.linalg.norm(orthogonal, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    unit = orthogonal / norms
    local_step = np.linalg.norm(travel, axis=1, keepdims=True) / max(int(remaining_steps), 1)
    nn_cap = nearest_neighbor_distances(base_points).reshape(-1, 1) * float(config.nn_cap_fraction)
    strength = np.minimum(local_step * float(config.local_step_scale), nn_cap)
    strength = np.maximum(strength, 0.0)
    lower = np.minimum(float(config.min_step_size), strength)
    magnitudes = rng.uniform(lower[None, :, :], strength[None, :, :], size=(trials, base_points.shape[0], 1))
    signs = rng.choice((-1.0, 1.0), size=(trials, base_points.shape[0], 1))
    return np.asarray(base_points, dtype=float)[None, :, :] + signs * unit[None, :, :] * magnitudes


def generate_candidates(
    base_points: np.ndarray,
    current_points: np.ndarray,
    phase_target_points: np.ndarray,
    remaining_steps: int,
    config: PerturbationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    strength_limits = np.linalg.norm(np.asarray(phase_target_points) - np.asarray(current_points), axis=1) / max(int(remaining_steps), 1)
    if config.direction == "uniform":
        return uniform_direction_candidates(
            base_points,
            strength_limits,
            trials_per_step=config.trials_per_step,
            rng=rng,
            min_step_size=config.min_step_size,
        )
    if config.direction == "orthogonal":
        return orthogonal_candidates(base_points, phase_target_points, remaining_steps, config, rng)
    raise ValueError(f"Unsupported perturbation direction: {config.direction}")


__all__ = [
    "PERTURBATION_DESCRIPTIONS",
    "PerturbationConfig",
    "generate_candidates",
    "nearest_neighbor_distances",
    "orthogonal_candidates",
    "uniform_direction_candidates",
]
