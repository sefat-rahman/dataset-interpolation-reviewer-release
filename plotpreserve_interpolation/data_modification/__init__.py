"""Data Modification module for the clean PlotPreserve interpolation code."""

from .interpolation import (
    LINEAR_INTERPOLATION_DESCRIPTION,
    linear_frame_for_step,
    next_current_after_step,
    phase_target_for_step,
    take_linear_step,
)
from .perturbation import (
    PERTURBATION_DESCRIPTIONS,
    PerturbationConfig,
    generate_candidates,
)

MODIFICATION_DESCRIPTIONS = {
    "linear": LINEAR_INTERPOLATION_DESCRIPTION,
    **PERTURBATION_DESCRIPTIONS,
}


__all__ = [
    "MODIFICATION_DESCRIPTIONS",
    "PerturbationConfig",
    "generate_candidates",
    "linear_frame_for_step",
    "next_current_after_step",
    "phase_target_for_step",
    "take_linear_step",
]
