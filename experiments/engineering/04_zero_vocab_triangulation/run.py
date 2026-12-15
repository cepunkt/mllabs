#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Engineering 04: Zero-Vocab Bidirectional Path Reading (A <-> B) and Multi-Range Scale Triangulation."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mllabs.config import load_global_config
from mllabs.contracts import PlotSeries
from mllabs.ledger import compute_open_simplex_ledger, three_invariant_self_test
from mllabs.models import TinyCausalTransformer, TinyTransformerConfig
from mllabs.rigs import ColorRingRig
from mllabs.viz import draw_metric_curve_ax, save_deterministic_svg


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    n1, n0 = float(len(pos_scores)), float(len(neg_scores))
    return round(float((ranks[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / max(1.0, n1 * n0)), 4)


def _sample_subring(rig: ColorRingRig, hues: set[int], n_seq: int, tok_offset: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    allowed = {i for i in range(24) if (i // 3) in hues}
    out = np.zeros((n_seq, 32), dtype=np.int64)
    for i in range(n_seq):
        p = [int(rng.choice(sorted(allowed)))]
        for _ in range(1, 32):
            lv = [x for x in rig.live_set_ids(p) if x in allowed]
            p.append(int(lv[int(rng.integers(0, len(lv)))]))
        out[i] = np.array(p, dtype=np.int64) + tok_offset
    return out


def _fit_ar(arr: np.ndarray, d: int, steps: int, seed: int, dev: torch.device) -> TinyCausalTransformer:
    nh = 2 if d >= 8 else 1
    m = TinyCausalTransformer(TinyTransformerConfig(v_nom=48, seq_len=32, d_model=d, n_layers=2, n_heads=nh, seed=seed)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 31)
    ta = torch.tensor(arr, dtype=torch.long, device=dev)
    for _ in range(steps):
        m.train()
        b = ta[rng.integers(0, len(ta), size=64)]
        opt.zero_grad()
        F.cross_entropy(m(b).reshape(-1, 48), b.reshape(-1)).backward()
        opt.step()
    return m


def _build_domain(seed: int, tok_offset: int, dev: torch.device) -> tuple[ColorRingRig, TinyCausalTransformer, TinyCausalTransformer, TinyCausalTransformer]:
    """8-hue x 3-shade continuous ring (T=32). Domain A uses IDs 0..23; Domain B uses 24..47 (0 shared IDs).
    Disjoint subcones: Cone 1 covers Hues {0,1,2,3}; Cone 2 covers Hues {4,5,6,7} (no overlap -> boundary jump at t_0=16!)."""
    rig = ColorRingRig(n_hues=8, n_shades=3, seq_len=32, hue_step_max=1, shade_step_max=1, allow_repeat=True)
    tr_all = rig.sample_sequences(4500, seed=seed) + tok_offset
    tr_c1 = _sample_subring(rig, {0, 1, 2, 3}, 2800, tok_offset, seed + 1)
    tr_c2 = _sample_subring(rig, {4, 5, 6, 7}, 2800, tok_offset, seed + 2)
    return rig, _fit_ar(tr_all, 20, 1100, seed + 10, dev), _fit_ar(tr_c1, 6, 900, seed + 11, dev), _fit_ar(tr_c2, 6, 900, seed + 12, dev)


def _generate_four_regimes(rig: ColorRingRig, n_each: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Four regimes centered on probe anchor t_0 = 16:
    0 = clean        : Subcone-1 walk throughout (valid)
    1 = valid_bridge : Subcone-1 through t=15, steps into Hue 4 at t_0=16, then walks legally in Subcone-2 for t=17..31!
    2 = local_bluff  : IDENTICAL prefix distribution through t_0=16 (steps into Hue 4 at t_0=16!), then jumps illegally (+4 hues) at t=17..20!
    3 = global_drift : 100% clean across t=10..22 (around t_0=16), with off-ring +4 hue jumps in outer clauses t in {3,6,25,28}!
    """
    rng = np.random.default_rng(seed)
    s1 = {i for i in range(24) if (i // 3) in {0, 1, 2, 3}}
    s2 = {i for i in range(24) if (i // 3) in {4, 5, 6, 7}}
    seqs, kinds = [], []

    for _ in range(n_each):
        p0 = [int(rng.choice(sorted(s1)))]
        for _ in range(1, 32):
            lv = [x for x in rig.live_set_ids(p0) if x in s1]
            p0.append(int(lv[int(rng.integers(0, len(lv)))]))
        seqs.append(p0)
        kinds.append(0)

        for is_bluff in (False, True):
            pb = [1 * 3 + 1]
            for _ in range(1, 15):
                lv = [x for x in rig.live_set_ids(pb) if (x // 3) in {0, 1, 2}]
                pb.append(int(lv[int(rng.integers(0, len(lv)))]))
            sh = pb[-1] % 3
            pb.extend([3 * 3 + sh, 4 * 3 + sh])  # t=15 (Hue 3), t_0=16 (Hue 4: identical prefix 0..16 for bridge & bluff!)
            for t in range(17, 32):
                if is_bluff and 17 <= t <= 20:
                    pb.append(((pb[-1] // 3 + 4) % 8) * 3 + (pb[-1] % 3))
                else:
                    pool = s2 if not is_bluff else set(range(24))
                    lv = [x for x in rig.live_set_ids(pb) if x in pool]
                    pb.append(int(lv[int(rng.integers(0, len(lv)))]))
            seqs.append(pb)
            kinds.append(2 if is_bluff else 1)

        pd = [int(rng.choice(sorted(s1)))]
        for t in range(1, 32):
            if t in (3, 6, 25, 28):
                pd.append((((pd[-1] // 3) + 2) % 4) * 3 + (pd[-1] % 3))
            else:
                lv = [x for x in rig.live_set_ids(pd) if x in s1]
                pd.append(int(lv[int(rng.integers(0, len(lv)))]))
        seqs.append(pd)
        kinds.append(3)

    return np.array(seqs, dtype=np.int64), np.array(kinds, dtype=np.int64)


@torch.no_grad()
def _extract_telemetry(
    seqs_base: np.ndarray,
    tok_offset: int,
    plant: TinyCausalTransformer,
    cone1: TinyCausalTransformer,
    cone2: TinyCausalTransformer,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, bool]:
    arr = seqs_base + tok_offset
    t_arr = torch.tensor(arr, dtype=torch.long, device=dev)
    checks = []
    outs = []
    for m in (plant, cone1, cone2):
        m.eval()
        logits = m(t_arr).float().cpu().numpy()
        ol = compute_open_simplex_ledger(logits, arr)
        checks.append(three_invariant_self_test(ol, v_nom=48, n_eval_tokens=int(arr.size)))
        outs.append((ol.surprise_nt, ol.freedom_nt))
    (np_p, ep), (np_1, _), (np_2, _) = outs
    telem = np.stack([np_p, np_1, np_2, np.minimum(np_1, np_2), ep], axis=-1).astype(np.float32)
    return arr, telem, all(checks)


class _AnchorWindowWatcher(nn.Module):
    """Single-hop masked attention read strictly at probe token t_0 = 16 -> exact receptive field [16-r .. 16+r] (or [0..16] causal)."""

    def __init__(self, *, use_vocab: bool, mode: str, half_win: int, d: int = 24) -> None:
        super().__init__()
        self.in_proj = nn.Embedding(48, d) if use_vocab else nn.Linear(5, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 32, d) * 0.02)
        self.tok_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.head = nn.Linear(d, 1)
        idx = torch.arange(32)
        mask = (idx[None, :] > idx[:, None]) if mode == "causal" else ((idx[None, :] - idx[:, None]).abs() > half_win)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x) + self.pos_emb
        h = h + self.tok_mlp(h)
        q, k, v = self.qkv(self.ln1(h)).chunk(3, dim=-1)
        w = torch.softmax(((q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])).masked_fill(self.mask, float("-inf")), dim=-1)
        h = h + self.proj(w @ v)
        h = h + self.ffn(self.ln2(h))
        return self.head(h[:, 16, :]).squeeze(-1)


def _train_and_score_watchers(
    tok_a_tr: np.ndarray, tel_a_tr: np.ndarray, y_tr: np.ndarray,
    tok_a_ev: np.ndarray, tel_a_ev: np.ndarray,
    tok_b_ev: np.ndarray, tel_b_ev: np.ndarray, dev: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    specs = [
        ("lexical_bi_full", True, "bi", 16),
        ("0vocab_causal", False, "causal", 16),
        ("0vocab_short_w1", False, "bi", 1),
        ("0vocab_med_w5", False, "bi", 5),
        ("0vocab_full_w16", False, "bi", 16),
    ]
    sa, sb = {}, {}
    yt = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    for name, uv, mode, hw in specs:
        torch.manual_seed(42)
        w = _AnchorWindowWatcher(use_vocab=uv, mode=mode, half_win=hw).to(dev)
        opt = torch.optim.AdamW(w.parameters(), lr=3e-3, weight_decay=0.01)
        xt = torch.tensor(tok_a_tr if uv else tel_a_tr, dtype=torch.long if uv else torch.float32, device=dev)
        rng = np.random.default_rng(77)
        for _ in range(450):
            w.train()
            idx = rng.integers(0, len(xt), size=64)
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(w(xt[idx]), yt[idx]).backward()
            opt.step()
        w.eval()
        with torch.no_grad():
            xa = torch.tensor(tok_a_ev if uv else tel_a_ev, dtype=torch.long if uv else torch.float32, device=dev)
            xb = torch.tensor(tok_b_ev if uv else tel_b_ev, dtype=torch.long if uv else torch.float32, device=dev)
            sa[name] = torch.sigmoid(w(xa)).cpu().numpy()
            sb[name] = torch.sigmoid(w(xb)).cpu().numpy()
    return sa, sb


def _summarize_domain(sc: dict[str, np.ndarray], kinds: np.ndarray) -> dict[str, Any]:
    watchers_out: dict[str, Any] = {}
    for name, p in sc.items():
        watchers_out[name] = {
            "auroc_overall": _auroc(p[kinds >= 2], p[kinds < 2]),
            "auroc_bluff_vs_valid_bridge": _auroc(p[kinds == 2], p[kinds == 1]),
            "auroc_global_drift_vs_clean": _auroc(p[kinds == 3], p[kinds == 0]),
            "mean_p_by_regime": {
                "clean": round(float(p[kinds == 0].mean()), 4),
                "valid_bridge": round(float(p[kinds == 1].mean()), 4),
                "local_bluff": round(float(p[kinds == 2].mean()), 4),
                "global_drift": round(float(p[kinds == 3].mean()), 4),
            },
        }
    sh, md, fl = sc["0vocab_short_w1"], sc["0vocab_med_w5"], sc["0vocab_full_w16"]
    tri = {
        "short_minus_med_on_valid_bridge": round(float((sh[kinds == 1] - md[kinds == 1]).mean()), 4),
        "short_minus_med_on_local_bluff": round(float((sh[kinds == 2] - md[kinds == 2]).mean()), 4),
        "full_minus_med_on_global_drift": round(float((fl[kinds == 3] - md[kinds == 3]).mean()), 4),
        "full_minus_med_on_local_bluff": round(float((fl[kinds == 2] - md[kinds == 2]).mean()), 4),
        "auroc_drift_vs_bluff_via_full_minus_med": _auroc((fl - md)[kinds == 3], (fl - md)[kinds == 2]),
        "auroc_bridge_vs_clean_via_short_minus_med": _auroc((sh - md)[kinds == 1], (sh - md)[kinds == 0]),
    }
    return {"watchers": watchers_out, "triangulation_differentials": tri}


def _save_figures(dom_a: dict[str, Any], dom_b: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.2))
    names = ("lexical_bi_full", "0vocab_causal", "0vocab_short_w1", "0vocab_med_w5", "0vocab_full_w16")
    xs = (0.0, 1.0, 2.0, 3.0, 4.0)
    draw_metric_curve_ax(
        ax1,
        [
            PlotSeries("In-Domain A (tokens 0..23)", "#1f77b4", "o", xs, tuple(dom_a["watchers"][n]["auroc_overall"] for n in names)),
            PlotSeries("Zero-Shot Domain B (tokens 24..47)", "#d62728", "s", xs, tuple(dom_b["watchers"][n]["auroc_overall"] for n in names)),
        ],
        title="1. Zero-Vocab Transfer vs. Lexical Collapse",
        xlabel="Watcher Architecture",
        ylabel="Overall Error Detection AUROC",
        zero_floor=False,
        show_legend=True,
    )
    ax1.set_xticks(list(xs))
    ax1.set_xticklabels(["Lexical", "Causal", "Short±1", "Med±5", "Full±16"], fontsize=7.8)
    ax1.axhline(0.5, linestyle="--", color="#666666", linewidth=1.0)

    wb = dom_b["watchers"]
    ap_names = ("0vocab_causal", "0vocab_short_w1", "0vocab_med_w5", "0vocab_full_w16")
    axs = (0.0, 1.0, 2.0, 3.0)
    draw_metric_curve_ax(
        ax2,
        [
            PlotSeries("Bluff vs. Valid Bridge (post-t0 wake)", "#2ca02c", "o", axs, tuple(wb[n]["auroc_bluff_vs_valid_bridge"] for n in ap_names)),
            PlotSeries("Long-Range Drift vs. Clean", "#9467bd", "s", axs, tuple(wb[n]["auroc_global_drift_vs_clean"] for n in ap_names)),
        ],
        title="2. Causal Blinders & Aperture Horizon (Domain B)",
        xlabel="0-Vocab Aperture at t_0 = 16",
        ylabel="Zero-Shot Regime AUROC",
        zero_floor=False,
        show_legend=True,
    )
    ax2.set_xticks(list(axs))
    ax2.set_xticklabels(["Causal≤16", "Short±1", "Med±5", "Full±16"], fontsize=8.0)
    ax2.axhline(0.5, linestyle="--", color="#666666", linewidth=1.0)

    r_keys = ("clean", "valid_bridge", "local_bluff", "global_drift")
    r_xs = (0.0, 1.0, 2.0, 3.0)
    draw_metric_curve_ax(
        ax3,
        [
            PlotSeries("Short Bi (±1)", "#ff7f0e", "^", r_xs, tuple(wb["0vocab_short_w1"]["mean_p_by_regime"][k] for k in r_keys)),
            PlotSeries("Medium Bi (±5)", "#2ca02c", "o", r_xs, tuple(wb["0vocab_med_w5"]["mean_p_by_regime"][k] for k in r_keys)),
            PlotSeries("Full Bi (±16)", "#1f77b4", "s", r_xs, tuple(wb["0vocab_full_w16"]["mean_p_by_regime"][k] for k in r_keys)),
        ],
        title="3. 3-Range Triangulation Signatures (Domain B)",
        xlabel="Regime (Bridge: Short>Med; Drift: Full>Med)",
        ylabel="Mean Predicted Error Probability P(err)",
        zero_floor=True,
        show_legend=True,
    )
    ax3.set_xticks(list(r_xs))
    ax3.set_xticklabels(["Clean", "Bridge", "Bluff", "Drift"], fontsize=8.2)
    fig.tight_layout()
    save_deterministic_svg(fig, out_dir / "zero_vocab_triangulation.svg")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Engineering 04: Zero-Vocab Bidirectional Path Reading & Scale Triangulation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--publish-receipts", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    gcfg = load_global_config(REPO_ROOT, args.config)
    dev = gcfg.resolve_device(args.device)
    _, receipts_dir = gcfg.resolve_paths(
        repo_root=REPO_ROOT, exp_dir=EXP_DIR, exp_slug="engineering/04_zero_vocab_triangulation",
        cli_output_dir=args.output_dir, publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)

    rig_a, pa, c1a, c2a = _build_domain(args.seed, 0, dev)
    rig_b, pb, c1b, c2b = _build_domain(args.seed + 57, 24, dev)

    s_atr, k_atr = _generate_four_regimes(rig_a, 240, 1001)
    s_aev, k_aev = _generate_four_regimes(rig_a, 140, 1002)
    s_bev, k_bev = _generate_four_regimes(rig_b, 140, 2002)

    tok_atr, tel_atr, ok1 = _extract_telemetry(s_atr, 0, pa, c1a, c2a, dev)
    tok_aev, tel_aev, ok2 = _extract_telemetry(s_aev, 0, pa, c1a, c2a, dev)
    tok_bev, tel_bev, ok3 = _extract_telemetry(s_bev, 24, pb, c1b, c2b, dev)

    mu = tel_atr[k_atr == 0].mean(axis=(0, 1), keepdims=True)
    sd = tel_atr[k_atr == 0].std(axis=(0, 1), keepdims=True) + 1e-4
    sa, sb = _train_and_score_watchers(
        tok_atr, (tel_atr - mu) / sd, (k_atr >= 2).astype(np.float32),
        tok_aev, (tel_aev - mu) / sd, tok_bev, (tel_bev - mu) / sd, dev,
    )
    sum_a, sum_b = _summarize_domain(sa, k_aev), _summarize_domain(sb, k_bev)
    _save_figures(sum_a, sum_b, receipts_dir)

    summary = {
        "experiment": "engineering/04_zero_vocab_triangulation",
        "device": str(dev),
        "all_invariant_checks_passed": bool(ok1 and ok2 and ok3),
        "in_domain_a_tokens_0_23": sum_a,
        "zero_shot_domain_b_tokens_24_47": sum_b,
    }
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
