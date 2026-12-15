# SPDX-License-Identifier: CC0-1.0
"""Deterministic plain-text SVG figure saver (`<text>` elements, zero timestamp/hash jitter)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_deterministic_svg(fig: Any, out_path: str | Path) -> Path:
    """Save a Matplotlib figure as git-diffable plain-text SVG (`0` glyph outline or timestamp churn)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "mllabs"}):
        fig.savefig(out, format="svg", metadata={"Date": None})
    plt.close(fig)
    return out
