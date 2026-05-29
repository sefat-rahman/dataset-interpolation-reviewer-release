"""Independent source-target correspondence for dataset interpolation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ..models import MatchingResult, PointFrame, SegmentMapping


MAPPING_DESCRIPTIONS = {
    "id_exact": "One-to-one matching by shared persistent IDs.",
    "hungarian_optimal": "One-to-one Hungarian assignment minimizing Euclidean travel.",
    "random_any": "One-to-one random assignment used as a structure-agnostic baseline.",
    "season_optimal": "Season-aware Hungarian assignment for the power-consumption data.",
    "season_random": "Season-aware random assignment for the power-consumption data.",
    "many_to_one": "Cluster-based source merge when the source cardinality is larger.",
    "one_to_many": "Cluster-based target split when the target cardinality is larger.",
    "one_to_one": "Equal-cardinality source-target matching.",
}


def _matching_from_indices(
    source: PointFrame,
    target: PointFrame,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    *,
    mode: str,
    label: str,
) -> MatchingResult:
    source_indices = np.asarray(source_indices, dtype=int)
    target_indices = np.asarray(target_indices, dtype=int)
    source_points = np.asarray(source.points[source_indices], dtype=float)
    target_points = np.asarray(target.points[target_indices], dtype=float)
    costs = np.linalg.norm(target_points - source_points, axis=1)
    return MatchingResult(
        source_indices=source_indices,
        target_indices=target_indices,
        source_points=source_points,
        target_points=target_points,
        costs=costs,
        mode=mode,
        label=label,
    )


def compute_hungarian_matching(source: PointFrame, target: PointFrame) -> MatchingResult:
    if source.size != target.size:
        raise ValueError("Hungarian matching requires equal cardinality.")
    costs = cdist(source.points, target.points)
    source_indices, target_indices = linear_sum_assignment(costs)
    order = np.argsort(source_indices)
    return _matching_from_indices(
        source,
        target,
        source_indices[order],
        target_indices[order],
        mode="hungarian_optimal",
        label=MAPPING_DESCRIPTIONS["hungarian_optimal"],
    )


def compute_random_matching(source: PointFrame, target: PointFrame, *, seed: int) -> MatchingResult:
    if source.size != target.size:
        raise ValueError("Random matching requires equal cardinality.")
    rng = np.random.default_rng(seed)
    source_indices = np.arange(source.size, dtype=int)
    target_indices = rng.permutation(target.size)
    return _matching_from_indices(
        source,
        target,
        source_indices,
        target_indices,
        mode="random_any",
        label=MAPPING_DESCRIPTIONS["random_any"],
    )


def compute_exact_id_matching(source: PointFrame, target: PointFrame) -> MatchingResult:
    if source.ids is None or target.ids is None:
        raise ValueError("Exact-id matching requires ids in both frames.")
    target_lookup = {str(value): index for index, value in enumerate(target.ids)}
    source_indices: list[int] = []
    target_indices: list[int] = []
    for source_index, value in enumerate(source.ids):
        target_index = target_lookup.get(str(value))
        if target_index is not None:
            source_indices.append(source_index)
            target_indices.append(target_index)
    if not source_indices:
        raise ValueError("No shared ids found for exact-id matching.")
    return _matching_from_indices(
        source,
        target,
        np.asarray(source_indices, dtype=int),
        np.asarray(target_indices, dtype=int),
        mode="id_exact",
        label=MAPPING_DESCRIPTIONS["id_exact"],
    )


def subset_frame(frame: PointFrame, indices: np.ndarray, label_suffix: str) -> PointFrame:
    indices = np.asarray(indices, dtype=int)
    metadata = None
    if frame.metadata:
        metadata = {name: values[indices] for name, values in frame.metadata.items()}
    return PointFrame(
        label=f"{frame.label}_{label_suffix}",
        points=np.asarray(frame.points[indices], dtype=float),
        x_name=frame.x_name,
        y_name=frame.y_name,
        ids=None if frame.ids is None else frame.ids[indices],
        groups=None if frame.groups is None else frame.groups[indices],
        metadata=metadata,
    )


def shared_id_subset(source: PointFrame, target: PointFrame) -> tuple[PointFrame, PointFrame]:
    match = compute_exact_id_matching(source, target)
    return subset_frame(source, match.source_indices, "shared_ids"), subset_frame(target, match.target_indices, "shared_ids")


def compute_groupwise_matching(
    source: PointFrame,
    target: PointFrame,
    *,
    mode: str,
    seed: int,
) -> MatchingResult:
    if source.groups is None or target.groups is None:
        raise ValueError("Groupwise matching requires group labels in both frames.")
    source_indices_all: list[np.ndarray] = []
    target_indices_all: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    groups = sorted(set(map(str, source.groups)) & set(map(str, target.groups)))
    for group in groups:
        source_indices = np.flatnonzero(source.groups.astype(str) == group)
        target_indices = np.flatnonzero(target.groups.astype(str) == group)
        count = min(int(source_indices.size), int(target_indices.size))
        if count == 0:
            continue
        source_indices = source_indices[:count]
        target_indices = target_indices[:count]
        if mode == "season_random":
            target_indices = rng.permutation(target_indices)
        elif mode == "season_optimal":
            local_costs = cdist(source.points[source_indices], target.points[target_indices])
            local_source, local_target = linear_sum_assignment(local_costs)
            source_indices = source_indices[local_source]
            target_indices = target_indices[local_target]
        else:
            raise ValueError(f"Unsupported groupwise mode: {mode}")
        source_indices_all.append(source_indices)
        target_indices_all.append(target_indices)
    if not source_indices_all:
        raise ValueError("No matching groups found.")
    source_indices = np.concatenate(source_indices_all)
    target_indices = np.concatenate(target_indices_all)
    order = np.argsort(source_indices)
    return _matching_from_indices(
        source,
        target,
        source_indices[order],
        target_indices[order],
        mode=mode,
        label=MAPPING_DESCRIPTIONS[mode],
    )


def build_power_mapping(source: PointFrame, target: PointFrame, *, mode: str, seed: int) -> tuple[PointFrame, PointFrame, SegmentMapping]:
    source_shared, target_shared = shared_id_subset(source, target)
    if mode == "id_exact":
        matching = compute_exact_id_matching(source_shared, target_shared)
    elif mode == "hungarian_optimal":
        matching = compute_hungarian_matching(source_shared, target_shared)
    elif mode == "random_any":
        matching = compute_random_matching(source_shared, target_shared, seed=seed)
    elif mode in {"season_optimal", "season_random"}:
        matching = compute_groupwise_matching(source_shared, target_shared, mode=mode, seed=seed)
    else:
        raise ValueError(f"Unsupported power mapping mode: {mode}")
    mapped_source = subset_frame(source_shared, matching.source_indices, "mapped")
    mapped_target = subset_frame(target_shared, matching.target_indices, "mapped")
    mapping = SegmentMapping(
        mode="one_to_one",
        label=matching.label,
        source_representative_points=np.asarray(mapped_source.points, dtype=float),
        target_representative_points=np.asarray(mapped_target.points, dtype=float),
        source_indices=matching.source_indices,
        target_indices=matching.target_indices,
    )
    return mapped_source, mapped_target, mapping


def _kmeans(points: np.ndarray, cluster_count: int, *, seed: int, n_init: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(points, dtype=float)
    if cluster_count <= 0 or cluster_count > values.shape[0]:
        raise ValueError(f"Invalid cluster count {cluster_count} for {values.shape[0]} points.")
    rng = np.random.default_rng(seed)
    best_labels: np.ndarray | None = None
    best_centers: np.ndarray | None = None
    best_inertia = np.inf
    for _ in range(max(int(n_init), 1)):
        centers = values[rng.choice(values.shape[0], size=cluster_count, replace=False)].copy()
        labels = np.zeros(values.shape[0], dtype=int)
        for _iteration in range(100):
            distances = cdist(values, centers)
            next_labels = np.argmin(distances, axis=1)
            if np.array_equal(labels, next_labels) and _iteration > 0:
                break
            labels = next_labels
            for cluster_index in range(cluster_count):
                mask = labels == cluster_index
                if np.any(mask):
                    centers[cluster_index] = np.mean(values[mask], axis=0)
                else:
                    centers[cluster_index] = values[rng.integers(0, values.shape[0])]
        inertia = float(np.sum((values - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    assert best_labels is not None and best_centers is not None
    return best_labels, best_centers


def build_air_quality_mapping(source: PointFrame, target: PointFrame, *, seed: int, n_init: int) -> SegmentMapping:
    if source.size == target.size:
        matching = compute_hungarian_matching(source, target)
        return SegmentMapping(
            mode="one_to_one",
            label="One-to-one Hungarian",
            source_representative_points=matching.source_points,
            target_representative_points=matching.target_points,
            source_indices=matching.source_indices,
            target_indices=matching.target_indices,
        )

    if source.size > target.size:
        labels, centroids = _kmeans(source.points, target.size, seed=seed, n_init=n_init)
        centroid_frame = PointFrame(label="source_centroids", points=centroids, x_name=source.x_name, y_name=source.y_name)
        matching = compute_hungarian_matching(centroid_frame, target)
        target_by_cluster = np.empty_like(centroids)
        target_by_cluster[matching.source_indices] = matching.target_points
        return SegmentMapping(
            mode="many_to_one",
            label="Many-to-one cluster merge",
            source_representative_points=centroids,
            target_representative_points=target_by_cluster,
            source_to_representative_indices=labels,
            source_cluster_labels=labels,
            target_indices=matching.target_indices,
        )

    labels, centroids = _kmeans(target.points, source.size, seed=seed, n_init=n_init)
    centroid_frame = PointFrame(label="target_centroids", points=centroids, x_name=target.x_name, y_name=target.y_name)
    matching = compute_hungarian_matching(source, centroid_frame)
    source_representatives = matching.source_points
    target_representatives = matching.target_points
    cluster_to_rep = np.empty(source.size, dtype=int)
    for rep_position, cluster_index in enumerate(matching.target_indices):
        cluster_to_rep[int(cluster_index)] = int(rep_position)
    return SegmentMapping(
        mode="one_to_many",
        label="One-to-many cluster split",
        source_representative_points=source_representatives,
        target_representative_points=target_representatives,
        target_to_representative_indices=cluster_to_rep[labels],
        target_cluster_labels=labels,
        source_indices=matching.source_indices,
    )


def build_mapping(
    dataset: str,
    source: PointFrame,
    target: PointFrame,
    *,
    mapping_mode: str,
    seed: int,
    kmeans_n_init: int,
) -> tuple[PointFrame, PointFrame, SegmentMapping]:
    if dataset == "air_quality":
        return source, target, build_air_quality_mapping(source, target, seed=seed, n_init=kmeans_n_init)
    if dataset == "daily_power_consumption":
        return build_power_mapping(source, target, mode=mapping_mode, seed=seed)
    raise ValueError(f"Unsupported dataset: {dataset}")
