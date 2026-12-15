# SPDX-License-Identifier: CC0-1.0
"""Cyclic `Hue x Shade` gradual-wall sequence rig (`ColorRingRig`) and pre-flight nat sizing."""
from __future__ import annotations

import colorsys
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ColorSizingPrediction:
    """Pre-flight information and geometric capacity prediction computed strictly from the task rule."""

    v_nom: int
    seq_len: int
    allow_repeat: bool
    h_rule_by_pos: tuple[float, ...]
    h_rule_mean: float
    hard_elim_coarse_mean: float
    hard_elim_fine_mean: float
    distinct_cones_by_pos: tuple[int, ...]
    total_distinct_cones: int
    d_min_hyperplane: int
    d_nozzle_predicted: int
    rec_d: int


@dataclass(frozen=True)
class ColorRingRig:
    """Cyclic `n_hues x n_shades` sequence rig (`0`-based positions `t = 0 .. seq_len - 1`).

    Token format: `H<hue>L<shade>` (e.g. `H0L0 .. H11L2`, `|V_nom| = n_hues * n_shades`).
    - Coarse legality (`coarse_mask`): cyclic hue step `min(|dh|, n_hues - |dh|) <= hue_step_max`.
    - Fine legality (`live_mask`): coarse hue step AND linear shade step `|dl| <= shade_step_max`,
      plus `token not in prefix` when `allow_repeat=False`.
    """

    n_hues: int = 12
    n_shades: int = 3
    seq_len: int = 6
    hue_step_max: int = 1
    shade_step_max: int = 1
    allow_repeat: bool = False

    def __post_init__(self) -> None:
        if self.n_hues < 3:
            raise ValueError("n_hues must be >= 3 to avoid vacuous 2-level step rules")
        if self.n_shades < 2:
            raise ValueError("n_shades must be >= 2")
        if self.seq_len < 2:
            raise ValueError("seq_len must be >= 2")

    @property
    def v_nom(self) -> int:
        return self.n_hues * self.n_shades

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(f"H{h}L{s}" for h in range(self.n_hues) for s in range(self.n_shades))

    def index_to_coords(self, idx: int) -> tuple[int, int]:
        return idx // self.n_shades, idx % self.n_shades

    def token_to_rgba(self, idx: int) -> tuple[float, float, float, float]:
        """Convert token ID `0 .. v_nom - 1` into display `(r, g, b, 1.0)` in `[0, 1]`."""
        hue, shade = self.index_to_coords(idx)
        hue_f = float(hue) / float(self.n_hues)
        light_f = 0.26 + 0.50 * (float(shade) / float(self.n_shades - 1)) if self.n_shades > 1 else 0.5
        r, g, b = colorsys.hls_to_rgb(hue_f, light_f, 0.85)
        return (float(r), float(g), float(b), 1.0)

    def coarse_set_ids(self, prefix_ids: Sequence[int]) -> tuple[int, ...]:
        """Valid coarse hue neighborhood indices after `0`-based `prefix_ids`."""
        if not prefix_ids:
            return tuple(range(self.v_nom))
        h_prev, _ = self.index_to_coords(prefix_ids[-1])
        valid: list[int] = []
        for idx in range(self.v_nom):
            h_cur, _ = self.index_to_coords(idx)
            dh = abs(h_cur - h_prev)
            if min(dh, self.n_hues - dh) <= self.hue_step_max:
                valid.append(idx)
        return tuple(valid)

    def live_set_ids(self, prefix_ids: Sequence[int]) -> tuple[int, ...]:
        """Exact valid fine-rule continuation indices after `0`-based `prefix_ids`."""
        if not prefix_ids:
            return tuple(range(self.v_nom))
        h_prev, s_prev = self.index_to_coords(prefix_ids[-1])
        seen = frozenset() if self.allow_repeat else frozenset(prefix_ids)
        valid: list[int] = []
        for idx in range(self.v_nom):
            if idx in seen:
                continue
            h_cur, s_cur = self.index_to_coords(idx)
            dh = abs(h_cur - h_prev)
            if min(dh, self.n_hues - dh) <= self.hue_step_max and abs(s_cur - s_prev) <= self.shade_step_max:
                valid.append(idx)
        return tuple(valid)

    def sample_sequences(self, n_sequences: int, *, seed: int) -> np.ndarray:
        """Constructively draw `n_sequences` uniform-step legal walks `[n_sequences, seq_len]`."""
        rng = np.random.default_rng(seed)
        out = np.zeros((n_sequences, self.seq_len), dtype=np.int64)
        for i in range(n_sequences):
            while True:
                prefix: list[int] = []
                ok = True
                for _t in range(self.seq_len):
                    live = self.live_set_ids(prefix)
                    if not live:
                        ok = False
                        break
                    choice = int(live[int(rng.integers(0, len(live)))])
                    prefix.append(choice)
                if ok:
                    out[i] = prefix
                    break
        return out

    def predict_sizing(self, probe_sequences: np.ndarray) -> ColorSizingPrediction:
        """Compute pre-flight Shannon rule floor (`nats`), survivor cones, and Boltzmann nozzle width."""
        n_seq, seq_t = probe_sequences.shape
        ln_v = math.log(self.v_nom)
        h_pos: list[float] = []
        he_coarse: list[float] = []
        he_fine: list[float] = []
        cones_by_pos: list[int] = []

        for t in range(seq_t):
            h_vals: list[float] = []
            c_vals: list[float] = []
            f_vals: list[float] = []
            distinct_cones: set[tuple[int, ...]] = set()
            for i in range(n_seq):
                pref = probe_sequences[i, :t].tolist()
                c_set = self.coarse_set_ids(pref)
                l_set = self.live_set_ids(pref)
                distinct_cones.add(l_set)
                ln_c = math.log(len(c_set))
                ln_l = math.log(len(l_set))
                h_vals.append(ln_l)
                c_vals.append(ln_v - ln_c)
                f_vals.append(ln_c - ln_l)
            h_pos.append(float(np.mean(h_vals)))
            he_coarse.append(float(np.mean(c_vals)))
            he_fine.append(float(np.mean(f_vals)))
            cones_by_pos.append(len(distinct_cones))

        total_cones = sum(cones_by_pos)
        d_min = max(2, math.ceil(math.log2(max(2, total_cones + 1))))
        # Boltzmann logit-shell nozzle rank:
        # LayerNorm shell overhead (2) + factorized Markov-1 hue-ring & shade walls (~5-6)
        # + all-lag non-replacement coordinate separation when allow_repeat=False
        d_markov_shell = 2 + max(2, self.n_hues // 3) + (self.n_shades - 1)
        if self.allow_repeat:
            d_nozzle = d_markov_shell
            rec_d = max(8, 4 * math.ceil(d_nozzle / 4))
        else:
            d_nozzle = d_markov_shell + max(4, math.ceil(math.log2(self.v_nom)) + 2)
            rec_d = max(8, 4 * math.ceil((2 * d_min) / 4))
            rec_d = min(rec_d, 4 * math.ceil((d_nozzle + 4) / 4))

        return ColorSizingPrediction(
            v_nom=self.v_nom,
            seq_len=self.seq_len,
            allow_repeat=self.allow_repeat,
            h_rule_by_pos=tuple(round(x, 4) for x in h_pos),
            h_rule_mean=round(float(np.mean(h_pos)), 4),
            hard_elim_coarse_mean=round(float(np.mean(he_coarse)), 4),
            hard_elim_fine_mean=round(float(np.mean(he_fine)), 4),
            distinct_cones_by_pos=tuple(cones_by_pos),
            total_distinct_cones=total_cones,
            d_min_hyperplane=d_min,
            d_nozzle_predicted=d_nozzle,
            rec_d=rec_d,
        )
