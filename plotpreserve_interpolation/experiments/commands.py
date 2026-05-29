"""Run-spec construction helpers.

This module is kept for readers who expect to find experiment orchestration
separate from the command-line parser. It re-exports the in-package run-spec
builder used by the command-line interface.
"""

from __future__ import annotations

from .pipeline import RunSpec, iter_specs

__all__ = ["RunSpec", "iter_specs"]
