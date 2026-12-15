#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Foundation Experiment 02: Init-Closure & Sequential Raise-Only Elimination.

Traces sequential pricing from Step 0 across dense checkpoints (`0 .. 2000`) on a sized
`d = 20, L = 2, H = 2` transformer (`ColorRingRig`, Mode B `allow_repeat=False`, `|V_nom| = 36`),
contrasting:
  - `--condition flat`  (`unembed_init_std = 0.02`, `F_0 ≈ ln|V_nom| = 3.5835 nats`)
  - `--condition spiky` (`unembed_init_std = 1.40`, `F_0 < H(P_rule)` on random wrong spikes)
  - `--condition both`  (default sequential comparison)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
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
    three_invariant_self_test,
)
from mllabs.models import TinyCausalTransformer, TinyTransformerConfig
from mllabs.rigs import ColorRingRig
from mllabs.viz import (
    SimplexTimeLapsePanel,
    draw_metric_curve_ax,
    render_simplex_time_lapse,
    save_deterministic_svg,
)

CHECKPOINT_STEPS: tuple[int, ...] = (0, 5, 10, 20, 40, 80, 160, 320, 640, 1200, 2000)
TIME_LAPSE_STEPS: tuple[int, ...] = (0, 10, 40, 160, 640, 2000)


def _load_or_sample_cohorts(
    rig: ColorRingRig,
    *,
    n_train: int,
    n_eval: int,
    dataset_seed: int,
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_p = cache_dir / f"train_{n_train}_s{dataset_seed}.npy"
    ev_p = cache_dir / f"eval_{n_eval}_s{dataset_seed}.npy"
    if tr_p.exists() and ev_p.exists():
        return np.load(tr_p), np.load(ev_p)

    pool = rig.sample_sequences(n_train + n_eval * 4, seed=dataset_seed)
    train_seqs = pool[:n_train]
    train_set = {tuple(r.tolist()) for r in train_seqs}
    held_out = [r for r in pool[n_train:] if tuple(r.tolist()) not in train_set][:n_eval]
    extra = dataset_seed + 500
    while len(held_out) < n_eval:
        for r in rig.sample_sequences(n_eval, seed=extra):
            if tuple(r.tolist()) not in train_set:
                held_out.append(r)
                if len(held_out) >= n_eval:
                    break
        extra += 1
    eval_seqs = np.stack(held_out[:n_eval], axis=0)
    np.save(tr_p, train_seqs)
    np.save(ev_p, eval_seqs)
    return train_seqs, eval_seqs


@torch.no_grad()
def _snapshot_metrics(
    model: TinyCausalTransformer,
    rig: ColorRingRig,
    eval_seqs: np.ndarray,
    probe_seq: np.ndarray,
    *,
    probe_pos: int,
    step0_anchor: dict[str, float] | None,
    rollout_seed: int,
) -> tuple[dict[str, Any], np.ndarray, dict[str, float]]:
    model.eval()
    dev = next(model.parameters()).device
    logits_np = model(torch.tensor(eval_seqs, dtype=torch.long, device=dev)).float().cpu().numpy()
    open_l = compute_open_simplex_ledger(logits_np, eval_seqs)
    rule_l = compute_closed_rule_ledger(rig, open_l.probs, open_l.freedom_nt, eval_seqs)
    rollouts = model.sample_rollouts(250, seed=rollout_seed).numpy()
    roll_l = evaluate_rollout_legality(rig, rollouts)
    raw_anchor = {"f_0": open_l.f_mean, "ell_0": open_l.ell_mean, "g_0": open_l.g_mean}
    passed = three_invariant_self_test(
        open_l,
        v_nom=rig.v_nom,
        n_eval_tokens=int(eval_seqs.size),
        h_source=rule_l["h_rule"],
        step0_anchor=step0_anchor,
    )

    p_logits = model(torch.tensor(probe_seq[None, :], dtype=torch.long, device=dev)).float()[0, probe_pos]
    probe_probs = torch.softmax(p_logits, dim=-1).cpu().numpy()

    snap = {
        "freedom_F": round(open_l.f_mean, 4),
        "surprise_ell": round(open_l.ell_mean, 4),
        "gap_g": round(open_l.g_mean, 4),
        "s2_logit_var": round(open_l.s2_logit_var, 4),
        "h_rule": round(rule_l["h_rule"], 4),
        "elim_live_mean": round(rule_l["elim_live_mean"], 4),
        "invalid_mass_mean": round(rule_l["invalid_mass_mean"], 4),
        "coarse_invalid_mass_mean": round(rule_l["coarse_invalid_mass_mean"], 4),
        "fine_only_invalid_mass": round(
            max(0.0, rule_l["invalid_mass_mean"] - rule_l["coarse_invalid_mass_mean"]), 4
        ),
        "wall_leak": round(rule_l["wall_leak"], 4),
        "surv_tilt": round(rule_l["surv_tilt"], 4),
        "rollout_fine_legal": round(roll_l["rollout_fine_legal"], 4),
        "rollout_coarse_hue_legal": round(roll_l["rollout_coarse_legal"], 4),
        "self_test_passed": passed,
    }
    return snap, probe_probs, raw_anchor


def _run_trajectory(
    rig: ColorRingRig,
    train_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    probe_seq: np.ndarray,
    *,
    probe_pos: int,
    unembed_std: float,
    total_steps: int,
    batch_size: int,
    lr: float,
    model_seed: int,
    stream_seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], float]:
    cfg = TinyTransformerConfig(
        v_nom=rig.v_nom,
        seq_len=rig.seq_len,
        d_model=20,
        n_layers=2,
        n_heads=2,
        pe_scheme="rope",
        norm_mode="pre",
        unembed_init_std=unembed_std,
        seed=model_seed,
    )
    model = TinyCausalTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(stream_seed)
    train_t = torch.tensor(train_seqs, dtype=torch.long, device=device)

    ckpt_set = {s for s in CHECKPOINT_STEPS if s <= total_steps} | {0, total_steps}
    history: list[dict[str, Any]] = []
    probe_map: dict[int, np.ndarray] = {}
    step0_anchor: dict[str, float] | None = None
    s_fed = 0.0

    t0 = time.monotonic()
    for step in range(total_steps + 1):
        if step in ckpt_set:
            snap, p_probs, raw_a = _snapshot_metrics(
                model,
                rig,
                eval_seqs,
                probe_seq,
                probe_pos=probe_pos,
                step0_anchor=step0_anchor,
                rollout_seed=model_seed + step,
            )
            if step == 0:
                step0_anchor = raw_a
            snap["step"] = step
            snap["s_fed_nats"] = round(s_fed, 1)
            history.append(snap)
            if step in TIME_LAPSE_STEPS or step == total_steps:
                probe_map[step] = p_probs

        if step == total_steps:
            break

        model.train()
        cos_scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr * cos_scale
        batch = train_t[rng.integers(0, train_t.shape[0], size=batch_size)]
        opt.zero_grad()
        loss = F.cross_entropy(model(batch).reshape(-1, rig.v_nom), batch.reshape(-1))
        loss.backward()
        opt.step()
        s_fed += float(loss.item()) * batch.numel()

    elapsed = round(time.monotonic() - t0, 2)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": dataclasses.asdict(cfg), "state_dict": model.state_dict()}, ckpt_path)
    return history, probe_map, elapsed


def _save_trajectory_figure(runs_by_cond: dict[str, dict[str, Any]], h_rule: float, ln_v: float, out_path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.2))
    styles = {"flat": "#1f77b4", "spiky": "#d62728"}

    f_ell_series: list[PlotSeries] = []
    gap_series: list[PlotSeries] = []
    for key, payload in runs_by_cond.items():
        color = styles[key]
        hist = payload["trajectory"]
        s2_0 = hist[0]["s2_logit_var"]
        lbl = f"{key.capitalize()} Init (s^2_0={s2_0:.2f})"
        xs = tuple(float(h["step"]) for h in hist)
        f_ell_series.append(PlotSeries(label=f"{lbl}: Freedom F", color=color, marker="o", xs=xs, ys=tuple(float(h["freedom_F"]) for h in hist)))
        gap_series.append(PlotSeries(label=f"{lbl}: Gap g = F - ell", color=color, marker="s", xs=xs, ys=tuple(float(h["gap_g"]) for h in hist)))

    draw_metric_curve_ax(
        ax1,
        f_ell_series,
        title="1. Freedom F(step): Spiky Init Re-Widens Upward",
        xlabel="Optimizer Step",
        ylabel="Output Freedom F = H(P_theta) (nats)",
        zero_floor=False,
        show_legend=True,
    )
    ax1.axhline(ln_v, linestyle="--", color="#666666", linewidth=1.0, label="ln|V_nom| ceiling")
    ax1.axhline(h_rule, linestyle=":", color="#111111", linewidth=1.3, label="H(P_rule) floor")
    ax1.legend(fontsize=7.5, loc="lower right")

    draw_metric_curve_ax(
        ax2,
        gap_series,
        title="2. Simplex Gap g = F - ell Converges to 0.0",
        xlabel="Optimizer Step",
        ylabel="Simplex Gap g (nats)",
        zero_floor=True,
        show_legend=True,
    )

    ref_key = "flat" if "flat" in runs_by_cond else next(iter(runs_by_cond))
    ref_h = runs_by_cond[ref_key]["trajectory"]
    r_xs = tuple(float(h["step"]) for h in ref_h)
    wall_series = [
        PlotSeries("Coarse Off-Hue Mass", "#ff7f0e", "^", r_xs, tuple(float(h["coarse_invalid_mass_mean"]) for h in ref_h)),
        PlotSeries("Fine Repeat/Shade Mass", "#9467bd", "o", r_xs, tuple(float(h["fine_only_invalid_mass"]) for h in ref_h)),
        PlotSeries("Within-Live Surv_Tilt (nats)", "#2ca02c", "d", r_xs, tuple(float(h["surv_tilt"]) for h in ref_h)),
    ]
    draw_metric_curve_ax(
        ax3,
        wall_series,
        title=f"3. Sequential Wall Rise ({ref_key.capitalize()} Init)",
        xlabel="Optimizer Step",
        ylabel="Leakage Probability / Tilt (nats)",
        zero_floor=True,
        show_legend=True,
    )

    fig.tight_layout()
    save_deterministic_svg(fig, out_path)


def _build_time_lapse_panel(
    title: str,
    probe_map: dict[int, np.ndarray],
    live_ids: tuple[int, ...],
    v_nom: int,
) -> SimplexTimeLapsePanel:
    steps_sorted = sorted(probe_map.keys())
    rows = [probe_map[s] for s in steps_sorted]
    labels = [f"Step {s:4d}" for s in steps_sorted]
    p_rule_row = np.zeros(v_nom, dtype=np.float32)
    for idx in live_ids:
        p_rule_row[idx] = 1.0 / max(1, len(live_ids))
    rows.append(p_rule_row)
    labels.append("Rule P_rule")
    return SimplexTimeLapsePanel(
        panel_title=title,
        row_labels=tuple(labels),
        prob_matrix=np.stack(rows, axis=0),
        live_token_ids=live_ids,
    )


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Foundation 02: Init-Closure & Sequential Raise-Only Elimination")
    ap.add_argument("--condition", choices=("flat", "spiky", "both"), default="both")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-eval", type=int, default=800)
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--dataset-seed", type=int, default=1042)
    ap.add_argument("--stream-seed", type=int, default=2042)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--publish-receipts", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    gcfg = load_global_config(REPO_ROOT, args.config)
    dev = gcfg.resolve_device(args.device)
    data_dir, receipts_dir = gcfg.resolve_paths(
        repo_root=REPO_ROOT,
        exp_dir=EXP_DIR,
        exp_slug="foundation/02_init_closure_and_elimination",
        cli_output_dir=args.output_dir,
        publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)

    rig = ColorRingRig(n_hues=12, n_shades=3, seq_len=6, hue_step_max=1, shade_step_max=1, allow_repeat=False)
    train_seqs, eval_seqs = _load_or_sample_cohorts(
        rig,
        n_train=args.n_train,
        n_eval=args.n_eval,
        dataset_seed=args.dataset_seed,
        cache_dir=data_dir / "cohorts",
    )
    probe_pos = 4
    probe_seq = eval_seqs[0]
    probe_prefix = probe_seq[:probe_pos].tolist()
    probe_live = rig.live_set_ids(probe_prefix)

    conds: list[tuple[str, float, str]] = []
    if args.condition in ("flat", "both"):
        conds.append(("flat", 0.02, "Flat Initialization (unembed_std = 0.02)"))
    if args.condition in ("spiky", "both"):
        conds.append(("spiky", 1.40, "Spiky Initialization (unembed_std = 1.40)"))

    runs_by_cond: dict[str, dict[str, Any]] = {}
    tl_panels: list[SimplexTimeLapsePanel] = []

    for key, u_std, title in conds:
        print(f"\n=== {title} ===", flush=True)
        hist, probe_map, elapsed = _run_trajectory(
            rig,
            train_seqs,
            eval_seqs,
            probe_seq,
            probe_pos=probe_pos,
            unembed_std=u_std,
            total_steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            model_seed=args.model_seed,
            stream_seed=args.stream_seed,
            device=dev,
            ckpt_path=data_dir / "checkpoints" / f"{key}_d20.pt",
        )
        for h in hist:
            print(
                f"  step={h['step']:4d} | F={h['freedom_F']:.4f} | ell={h['surprise_ell']:.4f} | g={h['gap_g']:+.4f} | "
                f"CoarseIM={h['coarse_invalid_mass_mean']:.4f} | FineIM={h['fine_only_invalid_mass']:.4f} | "
                f"Legal={100*h['rollout_fine_legal']:5.1f}% | 3-inv={h['self_test_passed']}",
                flush=True,
            )
        runs_by_cond[key] = {"title": title, "unembed_init_std": u_std, "elapsed_seconds": elapsed, "trajectory": hist}
        tl_panels.append(_build_time_lapse_panel(title, probe_map, probe_live, rig.v_nom))

    h_rule = float(runs_by_cond[next(iter(runs_by_cond))]["trajectory"][0]["h_rule"])
    _save_trajectory_figure(runs_by_cond, h_rule, math.log(rig.v_nom), receipts_dir / "carving_trajectories.svg")
    swatches = [rig.token_to_rgba(v) for v in range(rig.v_nom)]
    tok_names = [rig.tokens[idx] for idx in probe_prefix]
    render_simplex_time_lapse(
        tl_panels,
        suptitle=f"Sequential Readout-Simplex Pricing at t={probe_pos} after Prefix {tok_names}\n(Invalid continuations priced to 0.0; |V_live|={len(probe_live)} legal survivors cancel into a flat plateau)",
        out_path=receipts_dir / "simplex_time_lapse.svg",
        token_swatches=swatches,
    )

    summary = {
        "experiment": "foundation/02_init_closure_and_elimination",
        "device": str(dev),
        "seeds": {"model_seed": args.model_seed, "dataset_seed": args.dataset_seed, "stream_seed": args.stream_seed},
        "probe_context": {
            "position_t": probe_pos,
            "prefix_ids": probe_prefix,
            "prefix_tokens": tok_names,
            "live_set_ids": list(probe_live),
            "live_set_tokens": [rig.tokens[i] for i in probe_live],
        },
        "conditions": runs_by_cond,
    }
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
