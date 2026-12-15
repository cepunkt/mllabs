# SPDX-License-Identifier: CC0-1.0
"""Floor-1 open-alphabet output-simplex gauges (`(F, ell, g, s^2)` and 3-invariant self-test).

Pure NumPy array math with zero PyTorch or rig dependencies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OpenSimplexReading:
    """Open-alphabet Floor-1 ledger over `[N, T, V_nom]` logits and `[N, T]` target IDs."""

    probs: np.ndarray        # [N, T, V]
    freedom_nt: np.ndarray   # [N, T]
    surprise_nt: np.ndarray  # [N, T]
    f_mean: float
    ell_mean: float
    g_mean: float
    elim_nom: float
    s2_logit_var: float


def compute_open_simplex_ledger(logits: np.ndarray, targets: np.ndarray) -> OpenSimplexReading:
    """Compute `(F, ell, g, Elim_nom, s^2)` from `[N, T, V_nom]` logits and `[N, T]` target IDs."""
    n_seq, seq_t, v_nom = logits.shape
    z_max = logits.max(axis=-1, keepdims=True)
    shifted = logits - z_max
    exp_z = np.exp(shifted)
    denom = exp_z.sum(axis=-1, keepdims=True)
    probs = exp_z / denom
    log_probs = shifted - np.log(denom)

    freedom_nt = -np.sum(probs * log_probs, axis=-1)
    n_idx = np.arange(n_seq)[:, None]
    t_idx = np.arange(seq_t)[None, :]
    surprise_nt = -log_probs[n_idx, t_idx, targets]

    f_mean = float(np.mean(freedom_nt))
    ell_mean = float(np.mean(surprise_nt))
    g_mean = f_mean - ell_mean
    s2_var = float(np.mean(np.var(logits, axis=-1)))

    return OpenSimplexReading(
        probs=probs,
        freedom_nt=freedom_nt,
        surprise_nt=surprise_nt,
        f_mean=f_mean,
        ell_mean=ell_mean,
        g_mean=g_mean,
        elim_nom=math.log(v_nom) - f_mean,
        s2_logit_var=s2_var,
    )


def three_invariant_self_test(
    reading: OpenSimplexReading,
    *,
    v_nom: int,
    n_eval_tokens: int,
    h_source: float | None = None,
    step0_anchor: dict[str, float] | None = None,
) -> bool:
    """Verify (1) capacity ceiling, (2) exact `(ell_0 - ell_t)` identity closure, (3) Shannon Gibbs floor."""
    ln_v = math.log(v_nom)
    inv1_cap = bool(float(np.max(reading.freedom_nt)) <= ln_v + 1e-5)
    if step0_anchor is not None:
        lhs = step0_anchor["ell_0"] - reading.ell_mean
        rhs = (step0_anchor["f_0"] - reading.f_mean) + (reading.g_mean - step0_anchor["g_0"])
        inv2_closure = bool(abs(lhs - rhs) <= 1e-4)
    else:
        inv2_closure = bool(abs((reading.f_mean - reading.ell_mean) - reading.g_mean) <= 1e-5)

    inv3_floor = True
    if h_source is not None and n_eval_tokens > 0:
        inv3_floor = bool(reading.ell_mean >= h_source - (3.0 / math.sqrt(n_eval_tokens) + 1e-3))
    return bool(inv1_cap and inv2_closure and inv3_floor)
