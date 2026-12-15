# SPDX-License-Identifier: CC0-1.0
"""Pure-vector readout-simplex time-lapse heatmap renderer (zero embedded raster blobs)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from mllabs.viz.io import save_deterministic_svg


@dataclass(frozen=True)
class SimplexTimeLapsePanel:
    """One `[n_rows, V_nom]` readout probability evolution matrix for a fixed prefix."""

    panel_title: str
    row_labels: tuple[str, ...]
    prob_matrix: np.ndarray  # [n_rows, V_nom]
    live_token_ids: tuple[int, ...] = ()


def render_simplex_time_lapse(
    panels: Sequence[SimplexTimeLapsePanel],
    *,
    suptitle: str,
    out_path: str | Path,
    token_swatches: Sequence[tuple[float, float, float, float]] | None = None,
    vmax: float | None = None,
) -> Path:
    """Render 1..K stacked `[checkpoint_step x V_nom]` pure-vector SVG simplex heatmaps."""
    if not panels:
        raise ValueError("panels must contain at least one SimplexTimeLapsePanel")

    n_panels = len(panels)
    v_nom = int(panels[0].prob_matrix.shape[1])
    cap_vmax = vmax if vmax is not None else min(0.50, max(float(np.max(p.prob_matrix)) for p in panels))
    norm = mcolors.Normalize(vmin=0.0, vmax=cap_vmax)
    cmap = matplotlib.colormaps["magma"]

    fig_h = sum(0.38 * p.prob_matrix.shape[0] + 1.45 for p in panels) + 0.65
    fig, axes = plt.subplots(n_panels, 1, figsize=(12.6, fig_h))
    ax_list = [axes] if n_panels == 1 else list(axes)
    fig.suptitle(suptitle, fontsize=10.8, fontweight="bold", y=0.985)

    for idx, (ax, panel) in enumerate(zip(ax_list, panels, strict=True)):
        n_rows = int(panel.prob_matrix.shape[0])
        ax.set_xlim(-0.5, v_nom - 0.5)
        ax.set_ylim(-0.5, n_rows - 0.5)
        ax.invert_yaxis()

        for r_i in range(n_rows):
            for v_id in range(v_nom):
                val = float(np.clip(panel.prob_matrix[r_i, v_id], 0.0, cap_vmax))
                ax.add_patch(
                    patches.Rectangle(
                        (v_id - 0.5, r_i - 0.5),
                        1.0,
                        1.0,
                        facecolor=cmap(norm(val)),
                        edgecolor="none",
                    )
                )

        ax.set_title(panel.panel_title, fontsize=9.6, fontweight="bold", pad=28 if token_swatches else 8)
        ax.set_yticks(list(range(n_rows)))
        ax.set_yticklabels(list(panel.row_labels), fontsize=8.2)
        ax.set_xticks(list(range(v_nom)))
        ax.set_xticklabels([str(v) for v in range(v_nom)] if idx == n_panels - 1 else [], fontsize=7.2)
        if idx == n_panels - 1:
            ax.set_xlabel(
                "Nominal Readout Vocabulary Token Index v in [0 .. |V_nom| - 1] (Cyan boxes = legal V_live survivors)",
                fontsize=8.8,
            )

        for v_id in panel.live_token_ids:
            ax.add_patch(
                patches.Rectangle(
                    (v_id - 0.48, -0.48),
                    0.96,
                    n_rows - 0.04,
                    fill=False,
                    edgecolor="#00e5ff",
                    linewidth=1.35,
                )
            )

        if token_swatches is not None and len(token_swatches) == v_nom:
            for v_id, rgba in enumerate(token_swatches):
                ax.add_patch(
                    patches.Rectangle(
                        (v_id - 0.45, -1.22),
                        0.90,
                        0.58,
                        facecolor=rgba,
                        edgecolor="#222222",
                        linewidth=0.6,
                        clip_on=False,
                    )
                )

    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.08, top=0.88, hspace=0.36)
    cbar_ax = fig.add_axes([0.925, 0.12, 0.014, 0.76])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Readout Probability P_theta(v | prefix)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)
    return save_deterministic_svg(fig, out_path)
