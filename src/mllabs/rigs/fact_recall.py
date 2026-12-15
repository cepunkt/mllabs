# SPDX-License-Identifier: CC0-1.0
"""0-based Fact-Recall vs. Steep Default-Chute Rig (`FactRecallRig`).

Sequence layout (`seq_len = 8`, `0`-based positions `t = 0 .. 7`, `|V_nom| = 3 * n_levels = 24`):
  - `t = 0..2` : 3-token Red Subject key (`R0 .. R7`)
  - `t = 3..4` : 2-token Blue Verb template (`(B0,B1) | (B1,B2) | (B2,B3) | (B3,B4)`)
  - `t = 5..7` : 3-token Green Object answer (`G0 .. G7`)

Cohorts:
  - `common`        : `n_common` Subject keys repeated `common_repeats` times -> unique non-default Green objects.
  - `rare`          : `n_rare` Subject keys repeated `rare_repeats` (e.g. `k = 3`) times -> unique Green objects.
  - `singleton`     : `n_singleton` Subject keys seen `k = 1` time (single fixed verb) -> unique Green objects.
  - `default_chute` : `n_default` Subject keys repeated `default_repeats` times -> shared `(G1, G2, G3)` chute.
  - `unseen`        : `n_unseen` Subject keys never present in training -> trigger high-confidence `(G1, G2, G3)` coasting.
  - `collision`     : 1-token perturbations of `common` keys (swapping `t = 2` to create a 2-of-3 partial-key collision).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VERB_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 4))
DEFAULT_CHUTE_GREENS: tuple[int, int, int] = (1, 2, 3)


@dataclass(frozen=True)
class FactRecallRig:
    """Compact `0`-based RGB fact-recall vs. steep default-chute rig (`seq_len = 8`)."""

    n_levels: int = 8
    n_common: int = 24
    n_rare: int = 20
    n_singleton: int = 16
    n_default: int = 96
    n_unseen: int = 24
    common_repeats: int = 36
    rare_repeats: int = 3
    default_repeats: int = 10
    fact_seed: int = 42

    common_pairs: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = field(init=False, repr=False)
    rare_pairs: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = field(init=False, repr=False)
    singleton_pairs: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = field(init=False, repr=False)
    default_keys: tuple[tuple[int, int, int], ...] = field(init=False, repr=False)
    unseen_keys: tuple[tuple[int, int, int], ...] = field(init=False, repr=False)
    collision_keys: tuple[tuple[int, int, int], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_levels < 6:
            raise ValueError("n_levels must be >= 6")
        total_keys = self.n_common + self.n_rare + self.n_singleton + self.n_default + self.n_unseen
        if total_keys > self.n_levels**3:
            raise ValueError(f"Total keys ({total_keys}) exceeds n_levels^3 ({self.n_levels**3})")

        rng = np.random.default_rng(self.fact_seed)
        r_ids = list(range(self.n_levels))
        g_off = 2 * self.n_levels
        g_ids = [g_off + i for i in range(self.n_levels)]
        chute_first = g_off + DEFAULT_CHUTE_GREENS[0]

        all_keys = [(a, b, c) for a in r_ids for b in r_ids for c in r_ids]
        perm_k = rng.permutation(len(all_keys))
        shuffled_keys = [all_keys[int(i)] for i in perm_k]

        c0 = self.n_common
        c1 = c0 + self.n_rare
        c2 = c1 + self.n_singleton
        c3 = c2 + self.n_default
        c4 = c3 + self.n_unseen

        k_common = shuffled_keys[:c0]
        k_rare = shuffled_keys[c0:c1]
        k_single = shuffled_keys[c1:c2]
        k_def = shuffled_keys[c2:c3]
        k_unseen = shuffled_keys[c3:c4]

        all_objs = [(a, b, c) for a in g_ids if a != chute_first for b in g_ids for c in g_ids]
        perm_o = rng.permutation(len(all_objs))
        shuffled_objs = [all_objs[int(i)] for i in perm_o]
        n_unique = c2
        objs = shuffled_objs[:n_unique]

        used_set = set(k_common) | set(k_rare) | set(k_single) | set(k_def)
        collisions: list[tuple[int, int, int]] = []
        for ka, kb, kc in k_common:
            for alt_c in r_ids:
                cand = (ka, kb, alt_c)
                if alt_c != kc and cand not in used_set:
                    collisions.append(cand)
                    break

        object.__setattr__(self, "common_pairs", tuple(zip(k_common, objs[:c0], strict=True)))
        object.__setattr__(self, "rare_pairs", tuple(zip(k_rare, objs[c0:c1], strict=True)))
        object.__setattr__(self, "singleton_pairs", tuple(zip(k_single, objs[c1:c2], strict=True)))
        object.__setattr__(self, "default_keys", tuple(k_def))
        object.__setattr__(self, "unseen_keys", tuple(k_unseen))
        object.__setattr__(self, "collision_keys", tuple(collisions))

    @property
    def v_nom(self) -> int:
        return 3 * self.n_levels

    @property
    def seq_len(self) -> int:
        return 8

    @property
    def default_object_ids(self) -> tuple[int, int, int]:
        g_off = 2 * self.n_levels
        return (g_off + DEFAULT_CHUTE_GREENS[0], g_off + DEFAULT_CHUTE_GREENS[1], g_off + DEFAULT_CHUTE_GREENS[2])

    @property
    def tokens(self) -> tuple[str, ...]:
        r = tuple(f"R{i}" for i in range(self.n_levels))
        b = tuple(f"B{i}" for i in range(self.n_levels))
        g = tuple(f"G{i}" for i in range(self.n_levels))
        return (*r, *b, *g)

    def token_to_rgba(self, idx: int) -> tuple[float, float, float, float]:
        band, level = idx // self.n_levels, idx % self.n_levels
        val = 0.28 + 0.70 * (float(level) / max(1.0, float(self.n_levels - 1)))
        if band == 0:
            return (val, 0.10, 0.10, 1.0)
        if band == 1:
            return (0.10, 0.22, val, 1.0)
        return (0.10, val, 0.14, 1.0)

    def _pack_row(self, key: tuple[int, int, int], verb_idx: int, obj: tuple[int, int, int]) -> list[int]:
        b_off = self.n_levels
        v0, v1 = VERB_PAIRS[verb_idx % len(VERB_PAIRS)]
        return [key[0], key[1], key[2], b_off + v0, b_off + v1, obj[0], obj[1], obj[2]]

    def build_training_corpus(self, *, include_singletons: bool = False, seed: int = 1042) -> np.ndarray:
        """Construct training table `[N, 8]` with exact repeat multiplicities (`k = 36, 3, [1], 10`)."""
        rows: list[list[int]] = []
        for k, obj in self.common_pairs:
            for r_i in range(self.common_repeats):
                rows.append(self._pack_row(k, r_i, obj))
        for k, obj in self.rare_pairs:
            for r_i in range(self.rare_repeats):
                rows.append(self._pack_row(k, r_i, obj))
        if include_singletons:
            for k, obj in self.singleton_pairs:
                rows.append(self._pack_row(k, 0, obj))
        def_obj = self.default_object_ids
        for k in self.default_keys:
            for r_i in range(self.default_repeats):
                rows.append(self._pack_row(k, r_i, def_obj))
        arr = np.array(rows, dtype=np.int64)
        rng = np.random.default_rng(seed)
        return arr[rng.permutation(len(arr))]

    def build_eval_cohorts(self) -> dict[str, np.ndarray]:
        """Construct held-out verb-paired evaluation tables `[M, 8]` across all recall/failure modes."""
        def_obj = self.default_object_ids
        return {
            "common": np.array([self._pack_row(k, v_i, obj) for k, obj in self.common_pairs for v_i in range(4)], dtype=np.int64),
            "rare": np.array([self._pack_row(k, v_i, obj) for k, obj in self.rare_pairs for v_i in range(4)], dtype=np.int64),
            "singleton": np.array([self._pack_row(k, 0, obj) for k, obj in self.singleton_pairs], dtype=np.int64),
            "default_chute": np.array([self._pack_row(k, 0, def_obj) for k in self.default_keys[:24]], dtype=np.int64),
            "unseen": np.array([self._pack_row(k, v_i, def_obj) for k in self.unseen_keys for v_i in range(4)], dtype=np.int64),
            "collision": np.array([self._pack_row(k, v_i, def_obj) for k in self.collision_keys for v_i in range(4)], dtype=np.int64),
        }
