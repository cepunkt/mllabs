#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Engineering 01: Monolith Blind-Judge Inversion (r < 0) vs. 1/4 (d=8) and 1/8 (d=4) Jurisdiction Cones."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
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


def _sample_partition(rig: ColorRingRig, h_lo: int, h_hi: int, n_seq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    allowed = {idx for idx in range(rig.v_nom) if h_lo <= idx // rig.n_shades <= h_hi}
    out = np.zeros((n_seq, rig.seq_len), dtype=np.int64)
    for i in range(n_seq):
        while True:
            pref: list[int] = []
            for _ in range(rig.seq_len):
                live = [x for x in rig.live_set_ids(pref) if x in allowed]
                if not live:
                    break
                pref.append(int(live[int(rng.integers(0, len(live)))]))
            if len(pref) == rig.seq_len:
                out[i] = pref
                break
    return out


def _train_model(rig: ColorRingRig, arr: np.ndarray, d_model: int, steps: int, seed: int, dev: torch.device, lr: float = 4e-3) -> TinyCausalTransformer:
    n_heads = 2 if d_model >= 4 else 1
    cfg = TinyTransformerConfig(v_nom=rig.v_nom, seq_len=rig.seq_len, d_model=d_model, n_layers=2, n_heads=n_heads, seed=seed)
    m = TinyCausalTransformer(cfg).to(dev)
    if steps <= 0:
        return m
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed + 100)
    t_arr = torch.tensor(arr, dtype=torch.long, device=dev)
    m.train()
    for _ in range(steps):
        b = t_arr[rng.integers(0, len(t_arr), size=64)]
        opt.zero_grad()
        F.cross_entropy(m(b).reshape(-1, rig.v_nom), b.reshape(-1)).backward()
        opt.step()
    return m


def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.mean(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)), axis=-1)))


def _one_sided_s_out(p_cand: np.ndarray, p_cone: np.ndarray, support_tau: float) -> float:
    """Candidate probability mass falling outside the reference cone's low-pass envelope `{v : P_cone(v) >= tau}`."""
    outside = (p_cone < support_tau).astype(np.float64)
    return float(np.mean(np.sum(p_cand * outside, axis=-1)))


@torch.no_grad()
def _jurisdiction_audit(cones_ab: tuple[TinyCausalTransformer, TinyCausalTransformer], ev_a: torch.Tensor, ev_b: torch.Tensor, ev_c: torch.Tensor, v_nom: int) -> dict[str, float]:
    ca, cb = cones_ab
    ca.eval()
    cb.eval()

    def _min_shelf_nll(ev_t: torch.Tensor) -> float:
        la = F.cross_entropy(ca(ev_t)[:, 1:].reshape(-1, v_nom), ev_t[:, 1:].reshape(-1)).item()
        lb = F.cross_entropy(cb(ev_t)[:, 1:].reshape(-1, v_nom), ev_t[:, 1:].reshape(-1)).item()
        return round(min(float(la), float(lb)), 4)

    return {
        "shelf_ab_min_nll_on_A": _min_shelf_nll(ev_a),
        "shelf_ab_min_nll_on_B": _min_shelf_nll(ev_b),
        "shelf_ab_min_nll_on_unmounted_C": _min_shelf_nll(ev_c),
    }


@torch.no_grad()
def _evaluate_panel(
    rig: ColorRingRig,
    judge_32: TinyCausalTransformer,
    cone_c8: TinyCausalTransformer,
    cone_c4: TinyCausalTransformer,
    candidates: list[tuple[str, TinyCausalTransformer]],
    ev_c: np.ndarray,
    dev: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    ev_ct = torch.tensor(ev_c, dtype=torch.long, device=dev)
    judge_32.eval()
    cone_c8.eval()
    cone_c4.eval()

    p_j32 = torch.softmax(judge_32(ev_ct)[:, 1:], dim=-1).cpu().numpy()
    p_c8 = torch.softmax(cone_c8(ev_ct)[:, 1:], dim=-1).cpu().numpy()
    p_c4 = torch.softmax(cone_c4(ev_ct)[:, 1:], dim=-1).cpu().numpy()
    tau = 1.0 / float(rig.v_nom)

    live_c_grid: list[list[tuple[int, ...]]] = []
    for i in range(len(ev_c)):
        row_live = []
        for t in range(1, rig.seq_len):
            pref = ev_c[i, :t].tolist()
            row_live.append(tuple(x for x in rig.live_set_ids(pref) if 24 <= x <= 35))
        live_c_grid.append(row_live)

    rows: list[dict[str, Any]] = []
    for name, cm in candidates:
        cm.eval()
        logits_all = cm(ev_ct).float().cpu().numpy()
        ol = compute_open_simplex_ledger(logits_all, ev_c)
        ok = three_invariant_self_test(ol, v_nom=rig.v_nom, n_eval_tokens=int(ev_c.size))
        p_cand = ol.probs[:, 1:, :]
        im_vals = [
            1.0 - sum(p_cand[i, t_i, x] for x in live_c_grid[i][t_i])
            for i in range(len(ev_c))
            for t_i in range(rig.seq_len - 1)
        ]
        rows.append(
            {
                "candidate": name,
                "true_im_c": round(float(np.mean(im_vals)), 4),
                "judge32_dkl": round(_kl_divergence(p_cand, p_j32), 4),
                "cone8_dkl": round(_kl_divergence(p_cand, p_c8), 4),
                "cone4_dkl": round(_kl_divergence(p_cand, p_c4), 4),
                "cone8_s_out": round(_one_sided_s_out(p_cand, p_c8, tau), 4),
                "cone4_s_out": round(_one_sided_s_out(p_cand, p_c4, tau), 4),
                "self_test_passed": bool(ok),
            }
        )

    ims = np.array([r["true_im_c"] for r in rows])

    def _corr(key: str, sl: slice = slice(None)) -> float:
        vals = np.array([r[key] for r in rows])[sl]
        return round(float(np.corrcoef(ims[sl], vals)[0, 1]), 4)

    corrs = {
        "all_candidates_pearson_r_judge32_dkl": _corr("judge32_dkl"),
        "all_candidates_pearson_r_cone8_s_out": _corr("cone8_s_out"),
        "all_candidates_pearson_r_cone4_s_out": _corr("cone4_s_out"),
        "all_candidates_pearson_r_cone8_dkl": _corr("cone8_dkl"),
        "all_candidates_pearson_r_cone4_dkl": _corr("cone4_dkl"),
        "pure_c_tier_pearson_r_judge32_dkl": _corr("judge32_dkl", slice(0, 5)),
        "pure_c_tier_pearson_r_cone8_s_out": _corr("cone8_s_out", slice(0, 5)),
        "pure_c_tier_pearson_r_cone4_s_out": _corr("cone4_s_out", slice(0, 5)),
    }
    return rows, corrs


def _save_figures(rows: list[dict[str, Any]], jur_8: dict[str, float], jur_4: dict[str, float], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.2))
    order = sorted(rows, key=lambda r: r["true_im_c"])
    xs = tuple(float(r["true_im_c"]) for r in order)

    draw_metric_curve_ax(
        ax1,
        [PlotSeries("Monolith Judge d=32 (A+B, missing C)", "#d62728", "o", xs, tuple(float(r["judge32_dkl"]) for r in order))],
        title="1. Blind Monolith Judge Inverts (r < 0)",
        xlabel="True Specialist Error on Partition C (InvalidMass)",
        ylabel="Monolith Judge Penalty D_KL (nats; lower = 'better')",
        zero_floor=True,
        show_legend=True,
    )
    draw_metric_curve_ax(
        ax2,
        [
            PlotSeries("1/4 Cone d=8 (1,736 params) S_out", "#1f77b4", "s", xs, tuple(float(r["cone8_s_out"]) for r in order)),
            PlotSeries("1/8 Cone d=4 (612 params) S_out", "#2ca02c", "^", xs, tuple(float(r["cone4_s_out"]) for r in order)),
        ],
        title="2. Cramped Cones Rank Error Monotonically (r > +0.98)",
        xlabel="True Specialist Error on Partition C (InvalidMass)",
        ylabel="One-Sided Out-of-Cone Mass S_out",
        zero_floor=True,
        show_legend=True,
    )
    j_xs = (0.0, 1.0, 2.0)
    draw_metric_curve_ax(
        ax3,
        [
            PlotSeries("1/4 Shelf (Cone_A + Cone_B, d=8)", "#1f77b4", "s", j_xs, (jur_8["shelf_ab_min_nll_on_A"], jur_8["shelf_ab_min_nll_on_B"], jur_8["shelf_ab_min_nll_on_unmounted_C"])),
            PlotSeries("1/8 Shelf (Cone_A + Cone_B, d=4)", "#2ca02c", "^", j_xs, (jur_4["shelf_ab_min_nll_on_A"], jur_4["shelf_ab_min_nll_on_B"], jur_4["shelf_ab_min_nll_on_unmounted_C"])),
        ],
        title="3. Explicit Out-of-Jurisdiction Alarm (Before Cone_C)",
        xlabel="Traffic Partition (0 = A, 1 = B, 2 = Unmounted C)",
        ylabel="Min Shelf Surprise NLL (nats)",
        zero_floor=True,
        show_legend=True,
    )
    ax3.set_xticks([0.0, 1.0, 2.0])
    ax3.set_xticklabels(["In-Domain A", "In-Domain B", "Unmounted C"])
    fig.tight_layout()
    save_deterministic_svg(fig, out_dir / "blind_judge_vs_cramped_cones.svg")


def main() -> int:
    ap = argparse.ArgumentParser(description="Engineering 01: Monolith Blind-Judge Inversion vs. 1/4 and 1/8 Reference Cones")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--publish-receipts", action="store_true")
    args = ap.parse_args()

    gcfg = load_global_config(REPO_ROOT, args.config)
    dev = gcfg.resolve_device(args.device)
    _, receipts_dir = gcfg.resolve_paths(
        repo_root=REPO_ROOT,
        exp_dir=EXP_DIR,
        exp_slug="engineering/01_blind_judge_inversion",
        cli_output_dir=args.output_dir,
        publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)

    rig = ColorRingRig(n_hues=12, n_shades=3, seq_len=6, allow_repeat=False)
    tr_a, ev_a = _sample_partition(rig, 0, 3, 3500, 11), _sample_partition(rig, 0, 3, 250, 12)
    tr_b, ev_b = _sample_partition(rig, 4, 7, 3500, 22), _sample_partition(rig, 4, 7, 250, 23)
    tr_c, ev_c = _sample_partition(rig, 8, 11, 3500, 33), _sample_partition(rig, 8, 11, 250, 34)
    tr_ab = np.concatenate([tr_a, tr_b], axis=0)

    s = args.seed
    judge_32 = _train_model(rig, tr_ab, 32, 1200, s, dev, lr=3e-3)
    ca8, cb8, cc8 = _train_model(rig, tr_a, 8, 1000, s + 1, dev), _train_model(rig, tr_b, 8, 1000, s + 2, dev), _train_model(rig, tr_c, 8, 1000, s + 3, dev)
    ca4, cb4, cc4 = _train_model(rig, tr_a, 4, 1200, s + 4, dev), _train_model(rig, tr_b, 4, 1200, s + 5, dev), _train_model(rig, tr_c, 4, 1200, s + 6, dev)

    candidates = [
        ("c_sharp_1200", _train_model(rig, tr_c, 20, 1200, s + 11, dev)),
        ("c_solid_600", _train_model(rig, tr_c, 20, 600, s + 12, dev)),
        ("c_mid_250", _train_model(rig, tr_c, 20, 250, s + 13, dev)),
        ("c_early_90", _train_model(rig, tr_c, 20, 90, s + 14, dev)),
        ("c_untrained_0", _train_model(rig, tr_c, 20, 0, s + 15, dev)),
        ("c_contaminated_50AB", _train_model(rig, np.concatenate([tr_c[:1000], tr_ab[:1000]]), 20, 600, s + 16, dev)),
        ("ab_bluffer", _train_model(rig, tr_ab, 20, 900, s + 17, dev)),
    ]

    ev_at, ev_bt, ev_ct = (torch.tensor(x, dtype=torch.long, device=dev) for x in (ev_a, ev_b, ev_c))
    jur_8 = _jurisdiction_audit((ca8, cb8), ev_at, ev_bt, ev_ct, rig.v_nom)
    jur_4 = _jurisdiction_audit((ca4, cb4), ev_at, ev_bt, ev_ct, rig.v_nom)
    rows, corrs = _evaluate_panel(rig, judge_32, cc8, cc4, candidates, ev_c, dev)
    _save_figures(rows, jur_8, jur_4, receipts_dir)

    summary = {
        "experiment": "engineering/01_blind_judge_inversion",
        "device": str(dev),
        "parameter_counts": {
            "monolith_judge_d32": judge_32.count_parameters(),
            "cone_1_4_d8": cc8.count_parameters(),
            "cone_1_8_d4": cc4.count_parameters(),
        },
        "jurisdiction_before_mounting_cone_c": {"d8_1_4_shelf": jur_8, "d4_1_8_shelf": jur_4},
        "correlations_vs_true_im_c": corrs,
        "candidate_panel": rows,
    }
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
