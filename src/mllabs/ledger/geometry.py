# SPDX-License-Identifier: CC0-1.0
"""Floor-3 Euclidean substrate gauges (`SVD` effective rank `d_eff`, un-fenced slack, pre-norm `L2`)."""
from __future__ import annotations

import numpy as np


def svd_effective_rank(mat: np.ndarray) -> tuple[float, float]:
    """Compute Shannon effective rank `d_eff = exp(H(p_sigma))` and un-fenced slack `d - d_eff`."""
    centered = mat.astype(np.float64) - mat.astype(np.float64).mean(axis=0, keepdims=True)
    _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
    live = s_vals[s_vals > 1e-12]
    d_width = int(mat.shape[1])
    if live.size == 0:
        return 1.0, float(max(0, d_width - 1))
    p = live / live.sum()
    d_eff = float(np.exp(-np.sum(p * np.log(p))))
    return d_eff, float(max(0.0, d_width - d_eff))


def mean_residual_l2_by_pos(hidden_ntd: np.ndarray) -> list[float]:
    """Return mean pre-normalization residual `||h(t)||_2` across positions `t = 0 .. T - 1`."""
    norms = np.linalg.norm(hidden_ntd.astype(np.float64), axis=-1).mean(axis=0)
    return [float(x) for x in norms]
