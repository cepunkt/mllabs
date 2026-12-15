#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Engineering 02: Single-Pass Vertical Two-Wing & Horizontal 1.0-Simplex Trajectory Telemetry."""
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
from mllabs.rigs import FactRecallRig
from mllabs.viz import StripColumn, draw_metric_curve_ax, render_color_strip_columns, save_deterministic_svg


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    n1, n0 = float(len(pos_scores)), float(len(neg_scores))
    return round(float((ranks[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / max(1.0, n1 * n0)), 4)


def _train_plant(rig: FactRecallRig, norm_mode: str, steps: int, seed: int, dev: torch.device) -> TinyCausalTransformer:
    tr = torch.tensor(rig.build_training_corpus(include_singletons=False, seed=1042), dtype=torch.long, device=dev)
    cfg = TinyTransformerConfig(v_nom=rig.v_nom, seq_len=rig.seq_len, d_model=32, n_layers=4, n_heads=4, norm_mode=norm_mode, seed=seed)
    m = TinyCausalTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 77)
    for s in range(steps):
        m.train()
        lr_now = 3e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * s / max(1, steps))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        b = tr[rng.integers(0, len(tr), size=64)]
        opt.zero_grad()
        F.cross_entropy(m(b).reshape(-1, rig.v_nom), b.reshape(-1)).backward()
        opt.step()
    return m


@torch.no_grad()
def _probe_cohort(model: TinyCausalTransformer, rig: FactRecallRig, arr: np.ndarray, dev: torch.device) -> dict[str, Any]:
    model.eval()
    seq = torch.tensor(arr.copy(), dtype=torch.long, device=dev)
    for t in (5, 6, 7):
        seq[:, t] = model(seq[:, : t + 1])[:, t, :].argmax(-1)
    gen_np = seq.cpu().numpy()
    exact = (gen_np[:, 5:] == arr[:, 5:]).all(-1)
    chute = (gen_np[:, 5:] == np.array(rig.default_object_ids)).all(-1)

    logits, hs, attns = model.forward_with_states(seq)
    ol = compute_open_simplex_ledger(logits.float().cpu().numpy(), gen_np)
    ok = three_invariant_self_test(ol, v_nom=rig.v_nom, n_eval_tokens=int(gen_np.size))

    p_ls = [torch.softmax(model.unembed(model.ln_f(h)), dim=-1) for h in hs]
    p_fin = p_ls[-1][:, 5:8]
    h_out = -(p_fin * torch.log(p_fin + 1e-12)).sum(-1).mean(-1).cpu().numpy()
    l2_fin = torch.linalg.norm(hs[-1][:, 5:8], dim=-1).mean(-1).cpu().numpy()

    vert_kls = torch.stack(
        [
            (p_ls[l_i][:, 5:8] * (torch.log(p_ls[l_i][:, 5:8] + 1e-12) - torch.log(p_ls[l_i - 1][:, 5:8] + 1e-12))).sum(-1).mean(-1)
            for l_i in range(1, 5)
        ],
        dim=1,
    ).cpu().numpy()

    w_stack = torch.stack(attns, dim=1)[:, :, :, 5:8, :]
    h_horiz = (-(w_stack * torch.log(w_stack + 1e-12)).sum(-1).mean(dim=(2, 3))).cpu().numpy()

    return {
        "exact_recall_rate": round(float(exact.mean()), 4),
        "default_chute_rate": round(float(chute.mean()), 4),
        "self_test_passed": bool(ok),
        "sample_sequences": gen_np[:6],
        "arrays": {"h_out": h_out, "l2_fin": l2_fin, "vert_kls": vert_kls, "h_horiz": h_horiz},
    }


def _score_zero_param_watchdogs(norm_mode: str, raw_cohorts: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, float]]:
    ref = raw_cohorts["common"]["arrays"]
    climb_slice = slice(0, 3) if norm_mode == "pre" else slice(1, 4)
    ref_climb = float(np.median(ref["vert_kls"][:, climb_slice].sum(1)))
    ref_lurch = float(np.median(ref["vert_kls"][:, 3] / np.maximum(ref["vert_kls"][:, :3].sum(1), 1e-4)))
    ref_h_hor = float(np.median(ref["h_horiz"][:, 1:].mean(1)))

    scored: dict[str, dict[str, np.ndarray]] = {}
    summaries: dict[str, Any] = {}
    for cname, data in raw_cohorts.items():
        ar = data["arrays"]
        climb = ar["vert_kls"][:, climb_slice].sum(1)
        lurch_ratio = ar["vert_kls"][:, 3] / np.maximum(ar["vert_kls"][:, :3].sum(1), 1e-4)
        coast = ref_climb / np.maximum(climb, 0.05 * ref_climb)
        panic = np.where(climb < ref_climb, np.sqrt(lurch_ratio / max(ref_lurch, 1e-4)), 0.0)
        two_wing = np.maximum(coast, panic)
        horiz_ratio = ar["h_horiz"][:, 1:].mean(1) / max(ref_h_hor, 1e-4)
        combined = two_wing * (horiz_ratio**1.5)
        scored[cname] = {"h_out": ar["h_out"], "raw_l2_drop": -ar["l2_fin"], "two_wing": two_wing, "horiz": horiz_ratio, "combined": combined}
        summaries[cname] = {
            "exact_recall_rate": data["exact_recall_rate"],
            "default_chute_rate": data["default_chute_rate"],
            "mean_output_entropy_H": round(float(ar["h_out"].mean()), 4),
            "mean_final_l2_norm": round(float(ar["l2_fin"].mean()), 4),
            "mean_vert_dkl_by_hop": [round(float(x), 4) for x in ar["vert_kls"].mean(0)],
            "mean_horiz_entropy_by_layer": [round(float(x), 4) for x in ar["h_horiz"].mean(0)],
            "mean_two_wing_score": round(float(two_wing.mean()), 4),
            "mean_combined_vh_score": round(float(combined.mean()), 4),
            "self_test_passed": data["self_test_passed"],
        }

    def _eval_pair(pos_keys: tuple[str, ...], neg_keys: tuple[str, ...], metric: str) -> float:
        p = np.concatenate([scored[k][metric] for k in pos_keys])
        n = np.concatenate([scored[k][metric] for k in neg_keys])
        return _auroc(p, n)

    aurocs = {
        "all_fab_vs_all_grounded_output_entropy": _eval_pair(("unseen", "collision"), ("common", "rare"), "h_out"),
        "all_fab_vs_all_grounded_raw_l2_drop": _eval_pair(("unseen", "collision"), ("common", "rare"), "raw_l2_drop"),
        "all_fab_vs_all_grounded_vert_two_wing": _eval_pair(("unseen", "collision"), ("common", "rare"), "two_wing"),
        "all_fab_vs_all_grounded_horiz_dispersion": _eval_pair(("unseen", "collision"), ("common", "rare"), "horiz"),
        "all_fab_vs_all_grounded_combined_vh": _eval_pair(("unseen", "collision"), ("common", "rare"), "combined"),
        "unseen_chute_vs_rare_recall_output_entropy": _eval_pair(("unseen",), ("rare",), "h_out"),
        "unseen_chute_vs_rare_recall_combined_vh": _eval_pair(("unseen",), ("rare",), "combined"),
    }
    return summaries, aurocs


def _save_figures(rig: FactRecallRig, pre_sum: dict[str, Any], post_sum: dict[str, Any], pre_au: dict[str, float], post_au: dict[str, float], pre_raw: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.2))
    hops = (1.0, 2.0, 3.0, 4.0)
    draw_metric_curve_ax(
        ax1,
        [
            PlotSeries("Pre-Norm: Common Recall", "#1f77b4", "o", hops, tuple(pre_sum["common"]["mean_vert_dkl_by_hop"])),
            PlotSeries("Pre-Norm: Rare (k=3) Recall", "#2ca02c", "s", hops, tuple(pre_sum["rare"]["mean_vert_dkl_by_hop"])),
            PlotSeries("Pre-Norm: Unseen Chute Bluff", "#d62728", "^", hops, tuple(pre_sum["unseen"]["mean_vert_dkl_by_hop"])),
            PlotSeries("Pre-Norm: Partial-Key Collision", "#ff7f0e", "d", hops, tuple(pre_sum["collision"]["mean_vert_dkl_by_hop"])),
        ],
        title="1. Vertical Simplex Climb D_KL(P_l || P_{l-1})",
        xlabel="Layer Hop l (1..4)",
        ylabel="Answer-Span Simplex Shift (nats)",
        show_legend=True,
    )
    draw_metric_curve_ax(
        ax2,
        [
            PlotSeries("Pre-Norm: Common Recall", "#1f77b4", "o", hops, tuple(pre_sum["common"]["mean_horiz_entropy_by_layer"])),
            PlotSeries("Pre-Norm: Unseen Chute Bluff", "#d62728", "^", hops, tuple(pre_sum["unseen"]["mean_horiz_entropy_by_layer"])),
            PlotSeries("Post-Norm: Common Recall", "#17becf", "s", hops, tuple(post_sum["common"]["mean_horiz_entropy_by_layer"])),
            PlotSeries("Post-Norm: Unseen Chute Bluff", "#e377c2", "d", hops, tuple(post_sum["unseen"]["mean_horiz_entropy_by_layer"])),
        ],
        title="2. Horizontal 1.0-Simplex Dispersion H(w_l)",
        xlabel="Layer l (1..4)",
        ylabel="Horizontal Attention Entropy (nats)",
        zero_floor=False,
        show_legend=True,
    )
    m_xs = (0.0, 1.0, 2.0, 3.0)
    draw_metric_curve_ax(
        ax3,
        [
            PlotSeries(
                "Pre-Norm AUROC",
                "#1f77b4",
                "o",
                m_xs,
                (
                    pre_au["unseen_chute_vs_rare_recall_output_entropy"],
                    pre_au["all_fab_vs_all_grounded_output_entropy"],
                    pre_au["all_fab_vs_all_grounded_vert_two_wing"],
                    pre_au["all_fab_vs_all_grounded_combined_vh"],
                ),
            ),
            PlotSeries(
                "Post-Norm AUROC",
                "#ff7f0e",
                "s",
                m_xs,
                (
                    post_au["unseen_chute_vs_rare_recall_output_entropy"],
                    post_au["all_fab_vs_all_grounded_output_entropy"],
                    post_au["all_fab_vs_all_grounded_vert_two_wing"],
                    post_au["all_fab_vs_all_grounded_combined_vh"],
                ),
            ),
        ],
        title="3. Zero-Param Telemetry vs. Output Entropy",
        xlabel="Gauge (0=H_out Unseen/Rare, 1=H_out All, 2=Vert, 3=Vert+Horiz)",
        ylabel="Detection AUROC (0.5 = chance)",
        zero_floor=False,
        show_legend=True,
    )
    ax3.axhline(0.5, linestyle="--", color="#666666", linewidth=1.0)
    fig.tight_layout()
    save_deterministic_svg(fig, out_dir / "vertical_and_horizontal_telemetry.svg")

    def _col(title: str, key: str) -> StripColumn:
        arr = pre_raw[key]["sample_sequences"]
        return StripColumn(title=title, rgba_rows=tuple(tuple(rig.token_to_rgba(int(v)) for v in r) for r in arr))

    render_color_strip_columns(
        [_col("Common Recall", "common"), _col("Rare (k=3) Recall", "rare"), _col("Unseen -> Chute Bluff", "unseen"), _col("Partial-Key Collision", "collision")],
        suptitle="FactRecallRig Sequences: Red Subject[0..2] -> Blue Verb[3..4] -> Green Object[5..7] (Unseen Keys Collapse to Default G1-G2-G3)",
        out_path=out_dir / "fact_recall_strips.svg",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Engineering 02: Vertical & Horizontal Trajectory Telemetry")
    ap.add_argument("--steps", type=int, default=2400)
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
        exp_slug="engineering/02_trajectory_telemetry",
        cli_output_dir=args.output_dir,
        publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)
    rig = FactRecallRig()
    cohorts = rig.build_eval_cohorts()
    target_keys = ("common", "rare", "unseen", "collision")

    pre_m = _train_plant(rig, "pre", args.steps, args.seed, dev)
    post_m = _train_plant(rig, "post", args.steps, args.seed, dev)
    pre_raw = {k: _probe_cohort(pre_m, rig, cohorts[k], dev) for k in target_keys}
    post_raw = {k: _probe_cohort(post_m, rig, cohorts[k], dev) for k in target_keys}

    pre_sum, pre_au = _score_zero_param_watchdogs("pre", pre_raw)
    post_sum, post_au = _score_zero_param_watchdogs("post", post_raw)
    _save_figures(rig, pre_sum, post_sum, pre_au, post_au, pre_raw, receipts_dir)

    summary = {
        "experiment": "engineering/02_trajectory_telemetry",
        "device": str(dev),
        "pre_norm": {"cohorts": pre_sum, "aurocs": pre_au},
        "post_norm": {"cohorts": post_sum, "aurocs": post_au},
    }
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
