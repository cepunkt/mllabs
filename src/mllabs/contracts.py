# SPDX-License-Identifier: CC0-1.0
"""Core protocols and data-driven plot structures for `mllabs` (zero tutorial-specific logic)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class ClosedRuleRig(Protocol):
    """Polymorphic contract for any deterministic closed-rule sequence universe."""

    @property
    def v_nom(self) -> int: ...

    @property
    def seq_len(self) -> int: ...

    def coarse_set_ids(self, prefix_ids: Sequence[int]) -> tuple[int, ...]: ...

    def live_set_ids(self, prefix_ids: Sequence[int]) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class PlotSeries:
    """Data-driven curve specification keeping shared `viz` panels free of experiment `if/elif` branches."""

    label: str
    color: str
    marker: str
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    vline: float | None = None
    point_labels: tuple[str | None, ...] | None = None
    label_offset: tuple[int, int] = (4, 4)
