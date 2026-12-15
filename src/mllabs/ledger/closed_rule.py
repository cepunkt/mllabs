# SPDX-License-Identifier: CC0-1.0
"""Polymorphic Floor-1 closed-rule gauges (`Elim_live`, `InvalidMass`, `Wall_Leak + Surv_Tilt`, rollouts).

Consumes any `ClosedRuleRig` implementation with zero `isinstance` branches.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from mllabs.contracts import ClosedRuleRig


def compute_closed_rule_ledger(
    rig: ClosedRuleRig,
    probs: np.ndarray,
    freedom_nt: np.ndarray,
    eval_seqs: np.ndarray,
) -> dict[str, Any]:
    """Compute `Elim_live`, `InvalidMass`, `CoarseInvalidMass`, `Wall_Leak`, and `Surv_Tilt`."""
    n_seq, seq_t = eval_seqs.shape
    elim_live_pos = np.zeros(seq_t, dtype=np.float64)
    inv_mass_pos = np.zeros(seq_t, dtype=np.float64)
    coarse_inv_pos = np.zeros(seq_t, dtype=np.float64)
    wall_leaks: list[float] = []
    surv_tilts: list[float] = []
    h_rules: list[float] = []

    for i in range(n_seq):
        for t in range(seq_t):
            pref = eval_seqs[i, :t].tolist()
            live = rig.live_set_ids(pref)
            coarse = rig.coarse_set_ids(pref)
            p_row = probs[i, t]

            m_live = float(np.clip(p_row[list(live)].sum(), 1e-12, 1.0))
            m_inv = max(0.0, 1.0 - m_live)
            m_coarse_inv = max(0.0, 1.0 - float(p_row[list(coarse)].sum()))

            ln_k = math.log(len(live))
            h_rules.append(ln_k)
            elim_live_pos[t] += (ln_k - freedom_nt[i, t]) / n_seq
            inv_mass_pos[t] += m_inv / n_seq
            coarse_inv_pos[t] += m_coarse_inv / n_seq

            wall_leaks.append(-math.log(max(1.0 - m_inv, 1e-12)))
            q_live = np.clip(p_row[list(live)] / m_live, 1e-12, 1.0)
            surv_tilts.append(float(-np.mean(np.log(q_live)) - ln_k))

    return {
        "h_rule": float(np.mean(h_rules)),
        "elim_live_mean": float(np.mean(elim_live_pos)),
        "elim_live_by_pos": [float(x) for x in elim_live_pos],
        "invalid_mass_mean": float(np.mean(inv_mass_pos)),
        "invalid_mass_by_pos": [float(x) for x in inv_mass_pos],
        "coarse_invalid_mass_mean": float(np.mean(coarse_inv_pos)),
        "wall_leak": float(np.mean(wall_leaks)),
        "surv_tilt": float(np.mean(surv_tilts)),
    }


def evaluate_rollout_legality(rig: ClosedRuleRig, rollouts: np.ndarray) -> dict[str, float]:
    """Partition open-loop rollouts `[N_games, T]` into `Fine + Fine-Only Shed + Off-Coarse = 1.0`."""
    n_games, seq_t = rollouts.shape
    fine_ok = 0
    coarse_ok = 0
    for r_seq in rollouts:
        f_leg = True
        c_leg = True
        for t in range(seq_t):
            pref = r_seq[:t].tolist()
            tok = int(r_seq[t])
            if tok not in rig.coarse_set_ids(pref):
                c_leg = False
                f_leg = False
                break
            if tok not in rig.live_set_ids(pref):
                f_leg = False
        if c_leg:
            coarse_ok += 1
        if f_leg:
            fine_ok += 1

    fine_rate = fine_ok / max(1, n_games)
    coarse_rate = coarse_ok / max(1, n_games)
    return {
        "rollout_fine_legal": fine_rate,
        "rollout_coarse_legal": coarse_rate,
        "rollout_fine_only_shed": coarse_rate - fine_rate,
        "rollout_off_coarse": 1.0 - coarse_rate,
    }
