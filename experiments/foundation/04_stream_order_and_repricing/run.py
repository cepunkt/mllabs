#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Foundation 04: Stream Order, Directed Repricing (No Demolition Crew), and Narrow Chute Warping."""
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
from mllabs.ledger import (
    compute_closed_rule_ledger,
    compute_open_simplex_ledger,
    evaluate_rollout_legality,
    svd_effective_rank,
    three_invariant_self_test,
)
from mllabs.models import TinyCausalTransformer, TinyTransformerConfig
from mllabs.rigs import ColorRingRig
from mllabs.viz import StripColumn, draw_metric_curve_ax, render_color_strip_columns, save_deterministic_svg


def _sample_sector(rig: ColorRingRig, h_lo: int, h_hi: int, n_seq: int, seed: int) -> np.ndarray:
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


def _sample_narrow_chute(rig: ColorRingRig, n_seq: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((n_seq, rig.seq_len), dtype=np.int64)
    for i in range(n_seq):
        h0, s0 = int(rng.integers(0, rig.n_hues)), int(rng.integers(0, rig.n_shades))
        out[i] = [((h0 + t) % rig.n_hues) * rig.n_shades + s0 for t in range(rig.seq_len)]
    return out


@torch.no_grad()
def _audit_within_sector_a(model: TinyCausalTransformer, rig: ColorRingRig, sec_a_ev: np.ndarray) -> dict[str, float]:
    model.eval()
    dev = next(model.parameters()).device
    logits = model(torch.tensor(sec_a_ev, dtype=torch.long, device=dev)).float().cpu().numpy()
    open_l = compute_open_simplex_ledger(logits, sec_a_ev)
    mass_b = float(open_l.probs[:, 1:, 18:].sum(-1).mean())
    z_a = logits[:, 1:, :18]
    p_a = np.exp(z_a - z_a.max(-1, keepdims=True))
    p_a /= p_a.sum(-1, keepdims=True)
    c_im, f_im = [], []
    for i in range(len(sec_a_ev)):
        for t in range(1, rig.seq_len):
            pref = sec_a_ev[i, :t].tolist()
            c_im.append(1.0 - sum(p_a[i, t - 1, x] for x in rig.coarse_set_ids(pref) if x < 18))
            f_im.append(1.0 - sum(p_a[i, t - 1, x] for x in rig.live_set_ids(pref) if x < 18))
    ok = three_invariant_self_test(open_l, v_nom=rig.v_nom, n_eval_tokens=int(sec_a_ev.size))
    return {
        "ell_a": round(open_l.ell_mean, 4),
        "global_mass_on_b": round(mass_b, 4),
        "within_a_coarse_im": round(float(np.mean(c_im)), 4),
        "within_a_fine_im": round(float(np.mean(f_im)), 4),
        "self_test_passed": bool(ok),
    }


@torch.no_grad()
def _conditioned_legality(model: TinyCausalTransformer, rig: ColorRingRig, ev_arr: np.ndarray, seed: int) -> dict[str, float]:
    model.eval()
    dev = next(model.parameters()).device
    seq = torch.zeros((250, rig.seq_len), dtype=torch.long, device=dev)
    seq[:, 0] = torch.tensor(ev_arr[:250, 0], dtype=torch.long, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for t in range(1, rig.seq_len):
        probs = torch.softmax(model(seq[:, : t + 1])[:, t, :].float(), dim=-1).cpu()
        seq[:, t] = torch.multinomial(probs, 1, generator=gen).squeeze(-1).to(dev)
    r = evaluate_rollout_legality(rig, seq.cpu().numpy())
    return {"fine_legal": round(r["rollout_fine_legal"], 4), "coarse_legal": round(r["rollout_coarse_legal"], 4)}


def _train_steps(model: TinyCausalTransformer, opt: Any, data_t: torch.Tensor, steps: int, rng: Any) -> None:
    model.train()
    v_nom = model.cfg.v_nom
    for _ in range(steps):
        b = data_t[rng.integers(0, len(data_t), size=64)]
        opt.zero_grad()
        F.cross_entropy(model(b).reshape(-1, v_nom), b.reshape(-1)).backward()
        opt.step()


def _run_part_a(rig: ColorRingRig, dev: torch.device, steps_per_phase: int, seed: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    sec_a_tr, sec_a_ev = _sample_sector(rig, 0, 5, 5000, 101), _sample_sector(rig, 0, 5, 300, 102)
    sec_b_tr, sec_b_ev = _sample_sector(rig, 6, 11, 5000, 201), _sample_sector(rig, 6, 11, 300, 202)
    mix_tr = np.concatenate([sec_a_tr[:2500], sec_b_tr[:2500]], axis=0)
    ta, tb, tm = (torch.tensor(x, dtype=torch.long, device=dev) for x in (sec_a_tr, sec_b_tr, mix_tr))

    schedules: dict[str, tuple[tuple[torch.Tensor, int], ...]] = {
        "interleaved": ((tm, 2 * steps_per_phase),),
        "blocked_a_to_b": ((ta, steps_per_phase), (tb, steps_per_phase)),
        "blocked_b_to_a": ((tb, steps_per_phase), (ta, steps_per_phase)),
    }
    results: dict[str, Any] = {}
    rollouts_map: dict[str, np.ndarray] = {}
    ab_model: TinyCausalTransformer | None = None

    for name, phases in schedules.items():
        m = TinyCausalTransformer(TinyTransformerConfig(v_nom=rig.v_nom, seq_len=rig.seq_len, d_model=20, seed=seed)).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        rng = np.random.default_rng(seed + 33)
        snaps = [{"phase": "step_0", **_audit_within_sector_a(m, rig, sec_a_ev)}]
        for p_idx, (t_arr, n_st) in enumerate(phases, start=1):
            _train_steps(m, opt, t_arr, n_st, rng)
            snaps.append({"phase": f"phase_{p_idx}", **_audit_within_sector_a(m, rig, sec_a_ev)})
        free = m.sample_rollouts(250, seed=999).numpy()
        rollouts_map[name] = free[:6]
        results[name] = {
            "free_start_sector_a": round(float(np.mean((free[:, 0] // 3) <= 5)), 4),
            "free_start_sector_b": round(float(np.mean((free[:, 0] // 3) >= 6)), 4),
            "cond_a": _conditioned_legality(m, rig, sec_a_ev, 888),
            "cond_b": _conditioned_legality(m, rig, sec_b_ev, 889),
            "within_a_audit": snaps,
        }
        if name == "blocked_a_to_b":
            ab_model = m

    assert ab_model is not None
    m_cold = TinyCausalTransformer(TinyTransformerConfig(v_nom=rig.v_nom, seq_len=rig.seq_len, d_model=20, seed=seed)).to(dev)
    opt_rev = torch.optim.AdamW(ab_model.parameters(), lr=3e-3, weight_decay=0.01)
    opt_cold = torch.optim.AdamW(m_cold.parameters(), lr=3e-3, weight_decay=0.01)
    rng_r = np.random.default_rng(seed + 99)
    revival = [{"rev_steps": 0, "revival": _conditioned_legality(ab_model, rig, sec_a_ev, 888), "cold": _conditioned_legality(m_cold, rig, sec_a_ev, 888)}]
    done = 0
    for target in (20, 40, 80):
        _train_steps(ab_model, opt_rev, ta, target - done, rng_r)
        _train_steps(m_cold, opt_cold, ta, target - done, rng_r)
        done = target
        revival.append({"rev_steps": target, "revival": _conditioned_legality(ab_model, rig, sec_a_ev, 888), "cold": _conditioned_legality(m_cold, rig, sec_a_ev, 888)})
    results["revival_vs_cold"] = revival
    return results, rollouts_map


@torch.no_grad()
def _snap_part_b(model: TinyCausalTransformer, rig: ColorRingRig, broad_ev: np.ndarray, anchor: dict[str, float] | None, step: int) -> tuple[dict[str, Any], dict[str, float], np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device
    logits, hs, _ = model.forward_with_states(torch.tensor(broad_ev, dtype=torch.long, device=dev))
    ol = compute_open_simplex_ledger(logits.float().cpu().numpy(), broad_ev)
    rl = compute_closed_rule_ledger(rig, ol.probs, ol.freedom_nt, broad_ev)
    deff, _ = svd_effective_rank(hs[-1].float().cpu().numpy().reshape(-1, 20))
    rolls = model.sample_rollouts(250, seed=500 + step).numpy()
    leg = evaluate_rollout_legality(rig, rolls)["rollout_fine_legal"]
    chute = float(np.mean([all((r[t] // 3 == (r[t - 1] // 3 + 1) % 12) and (r[t] % 3 == r[t - 1] % 3) for t in range(1, 6)) for r in rolls]))
    raw_a = {"f_0": ol.f_mean, "ell_0": ol.ell_mean, "g_0": ol.g_mean}
    ok = three_invariant_self_test(ol, v_nom=rig.v_nom, n_eval_tokens=int(broad_ev.size), h_source=rl["h_rule"], step0_anchor=anchor)
    row = {
        "step": step,
        "freedom_F": round(ol.f_mean, 4),
        "h_rule": round(rl["h_rule"], 4),
        "elim_live": round(rl["elim_live_mean"], 4),
        "invalid_mass": round(rl["invalid_mass_mean"], 4),
        "d_eff_hidden": round(deff, 3),
        "rollout_fine_legal": round(leg, 4),
        "chute_lock_rate": round(chute, 4),
        "self_test_passed": bool(ok),
    }
    return row, raw_a, rolls[:6]


def _run_part_b(rig: ColorRingRig, dev: torch.device, broad_steps: int, narrow_steps: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    broad_tr, broad_ev = rig.sample_sequences(8000, seed=1042), rig.sample_sequences(500, seed=1099)
    narrow_tr = _sample_narrow_chute(rig, 3000, seed=303)
    tb = torch.tensor(broad_tr, dtype=torch.long, device=dev)
    tn = torch.tensor(narrow_tr, dtype=torch.long, device=dev)

    m = TinyCausalTransformer(TinyTransformerConfig(v_nom=rig.v_nom, seq_len=rig.seq_len, d_model=20, seed=seed)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 55)
    ckpts = {0, broad_steps // 4, broad_steps // 2, broad_steps, broad_steps + narrow_steps // 4, broad_steps + narrow_steps // 2, broad_steps + narrow_steps}
    hist: list[dict[str, Any]] = []
    strips: dict[str, np.ndarray] = {}
    anc: dict[str, float] | None = None

    for step in range(broad_steps + narrow_steps + 1):
        if step in ckpts:
            row, raw_a, r6 = _snap_part_b(m, rig, broad_ev, anc, step)
            if step == 0:
                anc = raw_a
            hist.append(row)
            if step == broad_steps:
                strips["broad"] = r6
            elif step == broad_steps + narrow_steps:
                strips["narrow"] = r6
        if step == broad_steps + narrow_steps:
            break
        m.train()
        if step < broad_steps:
            lr_now = 4e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * step / max(1, broad_steps))))
            src = tb
        else:
            lr_now = 1.5e-3
            src = tn
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        b = src[rng.integers(0, len(src), size=64)]
        opt.zero_grad()
        F.cross_entropy(m(b).reshape(-1, rig.v_nom), b.reshape(-1)).backward()
        opt.step()
    return hist, strips


def _save_figures(rig: ColorRingRig, part_a: dict[str, Any], part_b: list[dict[str, Any]], strips_a: dict[str, np.ndarray], strips_b: dict[str, np.ndarray], broad_steps: int, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.2))
    aud = part_a["blocked_a_to_b"]["within_a_audit"]
    xs_a = (0.0, 1.0, 2.0)
    draw_metric_curve_ax(
        ax1,
        [
            PlotSeries("Global Mass Hijacked by B", "#d62728", "s", xs_a, tuple(float(r["global_mass_on_b"]) for r in aud)),
            PlotSeries("Within-A Coarse Leak (Delta theta=0)", "#1f77b4", "o", xs_a, tuple(float(r["within_a_coarse_im"]) for r in aud)),
        ],
        title="1. A -> B: Global Hijack vs. Preserved Walls",
        xlabel="Phase (0=Init, 1=After A, 2=After B)",
        ylabel="Probability Mass / Within-A Leak",
        show_legend=True,
    )
    rev = part_a["revival_vs_cold"]
    xs_r = tuple(float(r["rev_steps"]) for r in rev)
    draw_metric_curve_ax(
        ax2,
        [
            PlotSeries("Revival after A->B (Coarse %)", "#2ca02c", "o", xs_r, tuple(100.0 * r["revival"]["coarse_legal"] for r in rev)),
            PlotSeries("Cold Init on A (Coarse %)", "#7f7f7f", "^", xs_r, tuple(100.0 * r["cold"]["coarse_legal"] for r in rev)),
        ],
        title="2. No Demolition Crew: Revival vs. Cold Start",
        xlabel="Re-Exposure Steps on Sector A",
        ylabel="Conditioned Sector-A Coarse Legal (%)",
        show_legend=True,
    )
    xs_b = tuple(float(r["step"]) for r in part_b)
    draw_metric_curve_ax(
        ax3,
        [
            PlotSeries("Freedom F (nats)", "#1f77b4", "o", xs_b, tuple(float(r["freedom_F"]) for r in part_b), vline=float(broad_steps)),
            PlotSeries("Elim_live (nats)", "#d62728", "s", xs_b, tuple(float(r["elim_live"]) for r in part_b)),
            PlotSeries("Chute Lock (x2 nats scale)", "#9467bd", "^", xs_b, tuple(2.0 * float(r["chute_lock_rate"]) for r in part_b)),
        ],
        title="3. Narrow Warp: H -> 0 Chute (d_eff Intact)",
        xlabel="Step (Vertical Line = Narrow Phase Start)",
        ylabel="Nats / Scaled Chute Rate",
        zero_floor=True,
        show_legend=True,
    )
    ax3.axhline(part_b[0]["h_rule"], linestyle=":", color="#111111", linewidth=1.2)
    fig.tight_layout()
    save_deterministic_svg(fig, out_dir / "repricing_and_chutes.svg")

    def _to_col(title: str, arr: np.ndarray) -> StripColumn:
        rows = tuple(tuple(rig.token_to_rgba(int(v)) for v in row) for row in arr)
        return StripColumn(title=title, rgba_rows=rows)

    cols = [
        _to_col("Interleaved A+B", strips_a["interleaved"]),
        _to_col("Blocked A -> B", strips_a["blocked_a_to_b"]),
        _to_col("Blocked B -> A", strips_a["blocked_b_to_a"]),
        _to_col("Broad Carve", strips_b["broad"]),
        _to_col("Narrow Chute Warp", strips_b["narrow"]),
    ]
    render_color_strip_columns(
        cols,
        suptitle="Stream Order Non-Commutativity (A -> B != B -> A) & Narrow Post-Training Chute Lock",
        out_path=out_dir / "color_strips_repricing_and_chutes.svg",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Foundation 04: Stream Order & Narrow Chute Repricing")
    ap.add_argument("--phase-steps", type=int, default=800)
    ap.add_argument("--broad-steps", type=int, default=1600)
    ap.add_argument("--narrow-steps", type=int, default=400)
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
        exp_slug="foundation/04_stream_order_and_repricing",
        cli_output_dir=args.output_dir,
        publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)
    rig = ColorRingRig(n_hues=12, n_shades=3, seq_len=6, allow_repeat=False)

    part_a, strips_a = _run_part_a(rig, dev, args.phase_steps, args.seed)
    part_b, strips_b = _run_part_b(rig, dev, args.broad_steps, args.narrow_steps, args.seed)
    _save_figures(rig, part_a, part_b, strips_a, strips_b, args.broad_steps, receipts_dir)

    summary = {"experiment": "foundation/04_stream_order_and_repricing", "device": str(dev), "part_a_stream_order": part_a, "part_b_narrow_chute": part_b}
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
