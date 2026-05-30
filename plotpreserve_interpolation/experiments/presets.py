"""Paper/evaluation presets for dataset interpolation."""

from __future__ import annotations

from ..models import DatasetPreset, TransitionPair


AIR_QUALITY_MONTHS = ("2004_05", "2004_06", "2004_07", "2004_08", "2004_09", "2004_10")
AIR_QUALITY_LEVELS = ("Afternoon", "Night")

POWER_YEARS = ("2007", "2008", "2009")

POWER_MAPPING_MODES = (
    "hungarian_optimal",
    "id_exact",
    "random_any",
    "season_optimal",
    "season_random",
)

MAIN_POWER_MAPPING_MODES = (
    "hungarian_optimal",
    "id_exact",
    "random_any",
)

INTERNAL_SMOOTHING_FAMILIES = (
    "topology_combined_worst",
    "density_combined_worst",
    "topology_individual",
    "density_individual",
)

PUBLIC_SMOOTHING_ALIASES = {
    "structural_combined_worst": "topology_combined_worst",
    "distributional_combined_worst": "density_combined_worst",
    "structural_individual": "topology_individual",
    "distributional_individual": "density_individual",
}

SMOOTHING_FAMILIES = tuple(PUBLIC_SMOOTHING_ALIASES)


def normalize_smoothing_family(family: str) -> str:
    return PUBLIC_SMOOTHING_ALIASES.get(family, family)


def adjacent_pairs(values: tuple[str, ...] | list[str]) -> tuple[TransitionPair, ...]:
    resolved = tuple(values)
    return tuple(TransitionPair(source, target) for source, target in zip(resolved[:-1], resolved[1:]))


DATASET_PRESETS = {
    "air_quality": DatasetPreset(
        key="air_quality",
        display_name="Air Quality",
        transition_unit="month",
        transitions=adjacent_pairs(AIR_QUALITY_MONTHS),
    ),
    "daily_power_consumption": DatasetPreset(
        key="daily_power_consumption",
        display_name="Daily Power Consumption",
        transition_unit="year",
        transitions=adjacent_pairs(POWER_YEARS),
    ),
}


def parse_transition_filter(selected: list[str] | None) -> set[str] | None:
    if not selected:
        return None
    return {item.strip() for item in selected if item.strip()}


def filter_transitions(
    transitions: tuple[TransitionPair, ...] | list[TransitionPair],
    selected: list[str] | None,
) -> tuple[TransitionPair, ...]:
    selected_names = parse_transition_filter(selected)
    if selected_names is None:
        return tuple(transitions)
    return tuple(pair for pair in transitions if pair.name in selected_names or pair.label in selected_names)


def variant_label(perturbation_direction: str, trials_per_step: int) -> str:
    mode = "random" if perturbation_direction == "uniform" else "orthogonal"
    return f"{mode}_t{int(trials_per_step)}"


def script_perturbation_mode(perturbation_direction: str) -> str:
    if perturbation_direction == "uniform":
        return "random"
    if perturbation_direction == "orthogonal":
        return "orthogonal"
    raise ValueError(f"Unsupported perturbation direction: {perturbation_direction}")
