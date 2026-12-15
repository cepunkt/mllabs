#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Foundation 05: Regime-B Backward Norm Dampers, Floodplain Clamping ("H-Neuron" Refutation), and Pre/Post-Norm Inversion."""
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
from mllabs.rigs import ColorRingRig
from mllabs.viz import draw_metric_curve_ax, save_deterministic_svg


def _fog_live_ids(rig: ColorRingRig, prefix_ids: list[int]) -> tuple[int, ...]:
    """Hue 0 acts as an ungrounded Regime-B pocket (any non-repeated token is legal); Hues 1..11 obey ColorRingRig."""
    if not prefix_ids:
        return tuple(range(rig.v_nom))
    if prefix_ids[-1] // rig.n_shades == 0:
        seen = frozenset(prefix_ids)
        return tuple(idx for idx in range(rig.v_nom) if idx not in seen)
    return rig.live_set_ids(prefix_ids)


def _sample_fog_ring(rig: ColorRingRig, n_seq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((n_seq, rig.seq_len), dtype=np.int64)
    for i in range(n_seq):
        while True:
            pref: list[int] = []
            for _ in range(rig.seq_len):
                live = _fog_live_ids(rig, pref)
                if not live:
                    break
                pref.append(int(live[int(rng.integers(0, len(live)))]))
            if len(pref) == rig.seq_len:
                out[i] = pref
                break
    return out


def _compute_fog_rule_metrics(rig: ColorRingRig, probs: np.ndarray, seqs: np.ndarray) -> dict[str, float]:
    n_seq, seq_t, _ = probs.shape
    h_rules, gnd_im, fog_h_rule = [], [], []
    for i in range(n_seq):
        for t in range(seq_t):
            pref = seqs[i, :t].tolist()
            live = _fog_live_ids(rig, pref)
            ln_l = math.log(len(live))
            h_rules.append(ln_l)
            if t >= 1 and (pref[-1] // rig.n_shades) == 0:
                fog_h_rule.append(ln_l)
            elif t >= 1:
                gnd_im.append(1.0 - float(sum(probs[i, t, x] for x in live)))
    return {
        "h_rule_all": float(np.mean(h_rules)),
        "fog_h_rule": float(np.mean(fog_h_rule)),
        "grounded_invalid_mass": float(np.mean(gnd_im)),
    }


@torch.no_grad()
def _layer_trajectories(model: TinyCausalTransformer, hs: list[torch.Tensor], fog_mask: torch.Tensor) -> dict[str, Any]:
    norms_t0, norms_fog, norms_gnd = [], [], []
    cos_fog, cos_gnd, kl_fog, kl_gnd = [], [], [], []
    p_layers = [torch.softmax(model.unembed(model.ln_f(h)), dim=-1) for h in hs]

    for l_idx, h in enumerate(hs):
        norms_t0.append(round(float(torch.linalg.norm(h[:, 0, :], dim=-1).mean().item()), 4))
        h_int = h[:, 1:, :]
        norms_fog.append(round(float(torch.linalg.norm(h_int[fog_mask], dim=-1).mean().item()), 4))
        norms_gnd.append(round(float(torch.linalg.norm(h_int[~fog_mask], dim=-1).mean().item()), 4))
        if l_idx > 0:
            dh = hs[l_idx] - hs[l_idx - 1]
            cs = F.cosine_similarity(dh, hs[l_idx - 1], dim=-1)[:, 1:]
            cos_fog.append(round(float(cs[fog_mask].mean().item()), 4))
            cos_gnd.append(round(float(cs[~fog_mask].mean().item()), 4))
            pl, pp = p_layers[l_idx], p_layers[l_idx - 1]
            kl = (pl * (torch.log(pl + 1e-12) - torch.log(pp + 1e-12))).sum(-1)[:, 1:]
            kl_fog.append(round(float(kl[fog_mask].mean().item()), 4))
            kl_gnd.append(round(float(kl[~fog_mask].mean().item()), 4))

    return {
        "norm_t0_by_layer": norms_t0,
        "norm_fog_by_layer": norms_fog,
        "norm_grounded_by_layer": norms_gnd,
        "cos_dh_h_fog": cos_fog,
        "cos_dh_h_grounded": cos_gnd,
        "lens_kl_fog": kl_fog,
        "lens_kl_grounded": kl_gnd,
    }


@torch.no_grad()
def _clamp_sweep(
    model: TinyCausalTransformer,
    rig: ColorRingRig,
    h_int: torch.Tensor,
    ev_np: np.ndarray,
    fog_mask: torch.Tensor,
    fog_h_rule: float,
) -> dict[str, Any]:
    h_fog, h_gnd = h_int[fog_mask], h_int[~fog_mask]
    diff = (h_fog.abs().mean(0) - h_gnd.abs().mean(0)).abs()
    ranked_dims = torch.argsort(diff, descending=True).tolist()

    p_fog_0 = torch.softmax(model.unembed(model.ln_f(h_fog)), dim=-1)
    p_gnd_0 = torch.softmax(model.unembed(model.ln_f(h_gnd)), dim=-1)
    arg_fog_0, arg_gnd_0 = p_fog_0.argmax(-1), p_gnd_0.argmax(-1)

    gnd_live_sets: list[tuple[int, ...]] = []
    fog_np = fog_mask.cpu().numpy()
    for i in range(ev_np.shape[0]):
        for t in range(1, rig.seq_len):
            if not fog_np[i, t - 1]:
                gnd_live_sets.append(_fog_live_ids(rig, ev_np[i, :t].tolist()))

    rows: list[dict[str, Any]] = []
    for k in (0, 1, 2, 3, 5):
        dims = ranked_dims[:k]
        hf_c, hg_c = h_fog.clone(), h_gnd.clone()
        if dims:
            hf_c[:, dims] = 0.0
            hg_c[:, dims] = 0.0
        pf = torch.softmax(model.unembed(model.ln_f(hf_c)), dim=-1)
        pg = torch.softmax(model.unembed(model.ln_f(hg_c)), dim=-1)
        hf_ent = float(-(pf * torch.log(pf + 1e-12)).sum(-1).mean().item())
        fog_flip = float((pf.argmax(-1) != arg_fog_0).float().mean().item())
        gnd_flip = float((pg.argmax(-1) != arg_gnd_0).float().mean().item())
        pg_np = pg.cpu().numpy()
        gnd_im = float(np.mean([1.0 - sum(pg_np[idx, x] for x in lv) for idx, lv in enumerate(gnd_live_sets)]))
        rows.append(
            {
                "clamped_k": k,
                "clamped_dims": dims,
                "fog_freedom_F": round(hf_ent, 4),
                "fog_phantom_elim_live": round(fog_h_rule - hf_ent, 4),
                "fog_sideways_argmax_flip": round(fog_flip, 4),
                "grounded_collateral_argmax_flip": round(gnd_flip, 4),
                "grounded_invalid_mass": round(gnd_im, 4),
            }
        )
    return {"ranked_damper_dims": ranked_dims[:5], "sweep": rows}


def _train_and_audit(rig: ColorRingRig, norm_mode: str, tr_t: torch.Tensor, ev_np: np.ndarray, steps: int, seed: int, dev: torch.device) -> dict[str, Any]:
    cfg = TinyTransformerConfig(v_nom=rig.v_nom, seq_len=rig.seq_len, d_model=20, n_layers=4, n_heads=2, norm_mode=norm_mode, seed=seed)
    m = TinyCausalTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 77)
    ev_t = torch.tensor(ev_np, dtype=torch.long, device=dev)

    m.eval()
    with torch.no_grad():
        ol0 = compute_open_simplex_ledger(m(ev_t).float().cpu().numpy(), ev_np)
        anc = {"f_0": ol0.f_mean, "ell_0": ol0.ell_mean, "g_0": ol0.g_mean}

    for s in range(steps):
        m.train()
        lr_now = 4e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * s / max(1, steps))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        b = tr_t[rng.integers(0, len(tr_t), size=64)]
        opt.zero_grad()
        F.cross_entropy(m(b).reshape(-1, rig.v_nom), b.reshape(-1)).backward()
        opt.step()

    m.eval()
    with torch.no_grad():
        logits, hs, _ = m.forward_with_states(ev_t)
        ol = compute_open_simplex_ledger(logits.float().cpu().numpy(), ev_np)
        rm = _compute_fog_rule_metrics(rig, ol.probs, ev_np)
        ok = three_invariant_self_test(ol, v_nom=rig.v_nom, n_eval_tokens=int(ev_np.size), h_source=rm["h_rule_all"], step0_anchor=anc)
        fog_mask = (ev_t[:, :-1] // rig.n_shades) == 0
        traj = _layer_trajectories(m, hs, fog_mask)
        clamp = _clamp_sweep(m, rig, hs[-1][:, 1:, :], ev_np, fog_mask, rm["fog_h_rule"])

    return {
        "norm_mode": norm_mode,
        "freedom_F": round(ol.f_mean, 4),
        "surprise_ell": round(ol.ell_mean, 4),
        "h_rule_all": round(rm["h_rule_all"], 4),
        "fog_h_rule": round(rm["fog_h_rule"], 4),
        "grounded_invalid_mass": round(rm["grounded_invalid_mass"], 4),
        "self_test_passed": bool(ok),
        "trajectories": traj,
        "clamping": clamp,
    }


def _save_figures(pre: dict[str, Any], post: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.2))
    xs_l = (0.0, 1.0, 2.0, 3.0, 4.0)
    draw_metric_curve_ax(
        ax1,
        [
            PlotSeries("Pre-Norm: Fog Slot (Regime B)", "#d62728", "o", xs_l, tuple(pre["trajectories"]["norm_fog_by_layer"])),
            PlotSeries("Pre-Norm: Grounded (Regime A)", "#1f77b4", "s", xs_l, tuple(pre["trajectories"]["norm_grounded_by_layer"])),
            PlotSeries("Post-Norm: Fog Slot (Regime B)", "#ff7f0e", "^", xs_l, tuple(post["trajectories"]["norm_fog_by_layer"])),
            PlotSeries("Post-Norm: Grounded (Regime A)", "#2ca02c", "d", xs_l, tuple(post["trajectories"]["norm_grounded_by_layer"])),
        ],
        title="1. Residual ||h_l||_2: Pre-Norm Damper vs. Post-Norm",
        xlabel="Layer l (0..4)",
        ylabel="Mean Euclidean Norm ||h_l||_2",
        show_legend=True,
    )
    xs_h = (1.0, 2.0, 3.0, 4.0)
    draw_metric_curve_ax(
        ax2,
        [
            PlotSeries("Pre-Norm Fog cos(dh_l, h_{l-1})", "#d62728", "o", xs_h, tuple(pre["trajectories"]["cos_dh_h_fog"])),
            PlotSeries("Post-Norm Fog cos(dh_l, h_{l-1})", "#ff7f0e", "^", xs_h, tuple(post["trajectories"]["cos_dh_h_fog"])),
            PlotSeries("Pre-Norm Grounded cos(dh_l, h_{l-1})", "#1f77b4", "s", xs_h, tuple(pre["trajectories"]["cos_dh_h_grounded"])),
        ],
        title="2. Norm-Topology Sign Inversion Across Architectures",
        xlabel="Layer Hop l (1..4)",
        ylabel="Cosine Alignment cos(Delta h_l, h_{l-1})",
        zero_floor=True,
        show_legend=True,
    )
    sw = pre["clamping"]["sweep"]
    xs_k = tuple(float(r["clamped_k"]) for r in sw)
    draw_metric_curve_ax(
        ax3,
        [
            PlotSeries("Fog Sideways Argmax Flip (%)", "#d62728", "o", xs_k, tuple(100.0 * r["fog_sideways_argmax_flip"] for r in sw)),
            PlotSeries("Grounded Collateral Flip (%)", "#9467bd", "s", xs_k, tuple(100.0 * r["grounded_collateral_argmax_flip"] for r in sw)),
            PlotSeries("Grounded InvalidMass (x100%)", "#111111", "^", xs_k, tuple(100.0 * r["grounded_invalid_mass"] for r in sw)),
        ],
        title="3. Clamping Top Damper Dims ('H-Neurons', Pre-Norm)",
        xlabel="Number of Top Damper Dimensions Clamped to 0 (k)",
        ylabel="Rate (%)",
        show_legend=True,
    )
    fig.tight_layout()
    save_deterministic_svg(fig, out_dir / "dampers_clamping_and_norm_inversion.svg")


def main() -> int:
    ap = argparse.ArgumentParser(description="Foundation 05: Norm Dampers, Floodplain Clamping, and Pre/Post-Norm Inversion")
    ap.add_argument("--steps", type=int, default=2200)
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
        exp_slug="foundation/05_dampers_and_norm_inversion",
        cli_output_dir=args.output_dir,
        publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)

    rig = ColorRingRig(n_hues=12, n_shades=3, seq_len=6, allow_repeat=False)
    tr_t = torch.tensor(_sample_fog_ring(rig, 12000, 101), dtype=torch.long, device=dev)
    ev_np = _sample_fog_ring(rig, 800, 202)

    pre = _train_and_audit(rig, "pre", tr_t, ev_np, args.steps, args.seed, dev)
    post = _train_and_audit(rig, "post", tr_t, ev_np, args.steps, args.seed, dev)
    _save_figures(pre, post, receipts_dir)

    summary = {"experiment": "foundation/05_dampers_and_norm_inversion", "device": str(dev), "pre_norm": pre, "post_norm": post}
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
