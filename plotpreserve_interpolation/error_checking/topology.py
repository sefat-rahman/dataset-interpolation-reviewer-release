"""Persistent-homology structural property checks."""

from __future__ import annotations

import gc
import warnings
from dataclasses import dataclass

import numpy as np
from persim import bottleneck, wasserstein
from ripser import ripser


@dataclass(frozen=True)
class TopologyState:
    h0_deaths: np.ndarray
    h1_diagram: np.ndarray


def _finite_diagram(diagram: np.ndarray) -> np.ndarray:
    if diagram.size == 0:
        return np.empty((0, 2), dtype=float)
    return np.asarray(diagram[np.isfinite(diagram[:, 1])], dtype=float)


def _h0_death_values(diagram: np.ndarray, point_count: int) -> np.ndarray:
    finite = _finite_diagram(diagram)
    deaths = np.sort(np.asarray(finite[:, 1], dtype=float)) if finite.size else np.empty(0, dtype=float)
    expected = max(int(point_count) - 1, 0)
    if deaths.shape[0] < expected:
        deaths = np.sort(np.concatenate((np.zeros(expected - deaths.shape[0], dtype=float), deaths)))
    return deaths


def compute_topology_state(points: np.ndarray) -> TopologyState:
    values = np.asarray(points, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        diagrams = ripser(values, maxdim=1)["dgms"]
    h0 = np.asarray(diagrams[0], dtype=float) if len(diagrams) > 0 else np.empty((0, 2), dtype=float)
    h1 = np.asarray(diagrams[1], dtype=float) if len(diagrams) > 1 else np.empty((0, 2), dtype=float)
    state = TopologyState(h0_deaths=_h0_death_values(h0, values.shape[0]), h1_diagram=h1)
    gc.collect()
    return state


def _h0_bottleneck_threshold_feasible(a: np.ndarray, b: np.ndarray, epsilon: float) -> bool:
    m = int(b.shape[0])
    limit_mask = (1 << (m + 1)) - 1
    small_mask = 0
    for index in np.flatnonzero(b <= 2.0 * epsilon):
        small_mask |= 1 << int(index)

    def close_right(bits: int) -> int:
        while True:
            expanded = bits | (((bits & small_mask) << 1) & limit_mask)
            if expanded == bits:
                return bits
            bits = expanded

    row_bits = close_right(1)
    left_bounds = np.searchsorted(b, a - epsilon, side="left")
    right_bounds = np.searchsorted(b, a + epsilon, side="right") - 1
    a_small = a <= 2.0 * epsilon
    for index in range(int(a.shape[0])):
        next_bits = row_bits if bool(a_small[index]) else 0
        left = int(left_bounds[index])
        right = int(right_bounds[index])
        match_mask = 0 if right < left else ((1 << (right + 1)) - 1) ^ ((1 << left) - 1)
        next_bits |= ((row_bits & match_mask) << 1) & limit_mask
        row_bits = close_right(next_bits)
    return ((row_bits >> m) & 1) == 1


def h0_bottleneck_distance(reference: np.ndarray, other: np.ndarray, iterations: int = 45) -> float:
    a = np.sort(np.asarray(reference, dtype=float))
    b = np.sort(np.asarray(other, dtype=float))
    if a.size == 0 and b.size == 0:
        return 0.0
    upper = float(max(np.max(a) if a.size else 0.0, np.max(b) if b.size else 0.0, 0.0))
    lower = 0.0
    for _ in range(iterations):
        midpoint = (lower + upper) / 2.0
        if _h0_bottleneck_threshold_feasible(a, b, midpoint):
            upper = midpoint
        else:
            lower = midpoint
    return upper


def h0_wasserstein_distance(reference: np.ndarray, other: np.ndarray) -> float:
    a = np.sort(np.asarray(reference, dtype=float))
    b = np.sort(np.asarray(other, dtype=float))
    n = int(a.shape[0])
    m = int(b.shape[0])
    if n == 0 and m == 0:
        return 0.0
    previous = np.zeros(m + 1, dtype=float)
    for j in range(1, m + 1):
        previous[j] = previous[j - 1] + b[j - 1] / np.sqrt(2.0)
    for i in range(1, n + 1):
        current = np.zeros(m + 1, dtype=float)
        current[0] = previous[0] + a[i - 1] / np.sqrt(2.0)
        for j in range(1, m + 1):
            current[j] = min(
                previous[j] + a[i - 1] / np.sqrt(2.0),
                current[j - 1] + b[j - 1] / np.sqrt(2.0),
                previous[j - 1] + abs(a[i - 1] - b[j - 1]),
            )
        previous = current
    return float(previous[m])


def topology_distances(reference: TopologyState, other: TopologyState) -> dict[str, float]:
    reference_h1 = _finite_diagram(reference.h1_diagram)
    other_h1 = _finite_diagram(other.h1_diagram)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        h1_bottleneck = 0.0 if reference_h1.size == 0 and other_h1.size == 0 else float(bottleneck(reference_h1, other_h1))
        h1_wasserstein = 0.0 if reference_h1.size == 0 and other_h1.size == 0 else float(wasserstein(reference_h1, other_h1))
    return {
        "bottleneck_h0": h0_bottleneck_distance(reference.h0_deaths, other.h0_deaths),
        "bottleneck_h1": h1_bottleneck,
        "wasserstein_h0": h0_wasserstein_distance(reference.h0_deaths, other.h0_deaths),
        "wasserstein_h1": h1_wasserstein,
    }
