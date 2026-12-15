#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Foundation Experiment 01: Predictive Nat & Nozzle Sizing on Cyclic Color Walks.

Runs pre-flight Shannon / survivor-cone sizing predictions BEFORE Step 1, then sweeps
under-sized, matched, and over-sized widths (`d_model`) across:
  - Mode A (`--mode A`): Local Markov-1 color transitions (`allow_repeat=True`)
  - Mode B (`--mode B`): Full-lag non-replacement color walks (`allow_repeat=False`)
  - Sequential both (`--mode both`, default)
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
    mean_residual_l2_by_pos,
    svd_effective_rank,
    three_invariant_self_test,
)
from mllabs.models import TinyCausalTransformer, TinyTransformerConfig
from mllabs.rigs import ColorRingRig
from mllabs.viz import (
    StripColumn,
    draw_f5_closure_ax,
    draw_metric_curve_ax,
    draw_rank_saturation_ax,
    render_color_strip_columns,
    save_deterministic_svg,
)


def _build_disjoint_cohorts(
    rig: ColorRingRig,
    *,
    n_train: int,
    n_eval: int,
    dataset_seed: int,
    cache_dir: Path,
    tag: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize train and strictly sequence-disjoint held-out evaluation cohorts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_path = cache_dir / f"{tag}_train_{n_train}_s{dataset_seed}.npy"
    ev_path = cache_dir / f"{tag}_eval_{n_eval}_s{dataset_seed}.npy"
    if tr_path.exists() and ev_path.exists():
        return np.load(tr_path), np.load(ev_path)

    pool = rig.sample_sequences(n_train + n_eval * 4, seed=dataset_seed)
    train_seqs = pool[:n_train]
    train_set = {tuple(row.tolist()) for row in train_seqs}

    held_out_rows = [row for row in pool[n_train:] if tuple(row.tolist()) not in train_set][:n_eval]
    extra_seed = dataset_seed + 999
    while len(held_out_rows) < n_eval:
        for row in rig.sample_sequences(n_eval, seed=extra_seed):
            if tuple(row.tolist()) not in train_set:
                held_out_rows.append(row)
                if len(held_out_rows) >= n_eval:
                    break
        extra_seed += 1

    eval_seqs = np.stack(held_out_rows[:n_eval], axis=0)
    np.save(tr_path, train_seqs)
    np.save(ev_path, eval_seqs)
    return train_seqs, eval_seqs


@torch.no_grad()
def _evaluate_checkpoint(
    model: TinyCausalTransformer,
    rig: ColorRingRig,
    eval_seqs: np.ndarray,
    *,
    step0_anchor: dict[str, float] | None = None,
    n_rollouts: int = 400,
    rollout_seed: int = 777,
) -> dict[str, Any]:
    """Compose rig-agnostic `mllabs.ledger` gauges on one trained checkpoint."""
    model.eval()
    dev = next(model.parameters()).device
    logits, h_states, _ = model.forward_with_states(torch.tensor(eval_seqs, dtype=torch.long, device=dev))
    logits_np = logits.float().cpu().numpy()
    h_last = h_states[-1].float().cpu().numpy()

    open_l = compute_open_simplex_ledger(logits_np, eval_seqs)
    rule_l = compute_closed_rule_ledger(rig, open_l.probs, open_l.freedom_nt, eval_seqs)
    d_eff_h, slack_h = svd_effective_rank(h_last.reshape(-1, h_last.shape[-1]))
    d_eff_wu, _ = svd_effective_rank(model.unembed.weight.detach().float().cpu().numpy())
    rollouts = model.sample_rollouts(n_rollouts, seed=rollout_seed).numpy()
    roll_l = evaluate_rollout_legality(rig, rollouts)
    passed = three_invariant_self_test(
        open_l,
        v_nom=rig.v_nom,
        n_eval_tokens=int(eval_seqs.size),
        h_source=rule_l["h_rule"],
        step0_anchor=step0_anchor,
    )

    return {
        "freedom_F": round(open_l.f_mean, 4),
        "surprise_ell": round(open_l.ell_mean, 4),
        "gap_g": round(open_l.g_mean, 4),
        "_raw_anchor": {"f_0": open_l.f_mean, "ell_0": open_l.ell_mean, "g_0": open_l.g_mean},
        "s2_logit_var": round(open_l.s2_logit_var, 4),
        "h_rule": round(rule_l["h_rule"], 4),
        "elim_nom": round(open_l.elim_nom, 4),
        "elim_live_mean": round(rule_l["elim_live_mean"], 4),
        "elim_live_by_pos": [round(x, 4) for x in rule_l["elim_live_by_pos"]],
        "invalid_mass_mean": round(rule_l["invalid_mass_mean"], 4),
        "invalid_mass_by_pos": [round(x, 4) for x in rule_l["invalid_mass_by_pos"]],
        "coarse_invalid_mass_mean": round(rule_l["coarse_invalid_mass_mean"], 4),
        "wall_leak": round(rule_l["wall_leak"], 4),
        "surv_tilt": round(rule_l["surv_tilt"], 4),
        "d_eff_hidden": round(d_eff_h, 3),
        "un_fenced_slack": round(slack_h, 3),
        "d_eff_unembed": round(d_eff_wu, 3),
        "pre_ln_f_l2_by_pos": [round(x, 3) for x in mean_residual_l2_by_pos(h_last)],
        "rollout_fine_legal": round(roll_l["rollout_fine_legal"], 4),
        "rollout_coarse_hue_legal": round(roll_l["rollout_coarse_legal"], 4),
        "rollout_fine_only_shed": round(roll_l["rollout_fine_only_shed"], 4),
        "rollout_off_hue": round(roll_l["rollout_off_coarse"], 4),
        "sample_rollouts": rollouts[:6].tolist(),
        "self_test_passed": passed,
    }


def _train_single_width(
    rig: ColorRingRig,
    train_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    *,
    d_model: int,
    steps: int,
    batch_size: int,
    lr: float,
    model_seed: int,
    stream_seed: int,
    device: torch.device,
    ckpt_path: Path,
) -> dict[str, Any]:
    cfg = TinyTransformerConfig(
        v_nom=rig.v_nom,
        seq_len=rig.seq_len,
        d_model=d_model,
        n_layers=2,
        n_heads=2,
        pe_scheme="rope",
        norm_mode="pre",
        seed=model_seed,
    )
    model = TinyCausalTransformer(cfg).to(device)
    step0 = _evaluate_checkpoint(model, rig, eval_seqs, n_rollouts=64, rollout_seed=model_seed)
    step0_anchor = step0.pop("_raw_anchor")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(stream_seed)
    train_t = torch.tensor(train_seqs, dtype=torch.long, device=device)
    s_fed_nats = 0.0

    t0 = time.monotonic()
    model.train()
    for step in range(steps):
        cos_scale = 0.1 + 0.45 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr * cos_scale
        batch = train_t[rng.integers(0, train_t.shape[0], size=batch_size)]
        opt.zero_grad()
        loss = F.cross_entropy(model(batch).reshape(-1, rig.v_nom), batch.reshape(-1))
        loss.backward()
        opt.step()
        s_fed_nats += float(loss.item()) * batch.numel()

    elapsed = round(time.monotonic() - t0, 2)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": dataclasses.asdict(cfg), "state_dict": model.state_dict()}, ckpt_path)

    final_m = _evaluate_checkpoint(
        model,
        rig,
        eval_seqs,
        step0_anchor=step0_anchor,
        n_rollouts=400,
        rollout_seed=model_seed + 500,
    )
    final_m.pop("_raw_anchor", None)
    return {
        "d_model": d_model,
        "n_layers": 2,
        "n_heads": 2,
        "n_params": model.count_parameters(),
        "steps": steps,
        "elapsed_seconds": elapsed,
        "s_fed_total_nats": round(s_fed_nats, 1),
        "step0_anchor": {k: round(v, 4) for k, v in step0_anchor.items()},
        "metrics": final_m,
    }


def _build_strip_column(rig: ColorRingRig, title: str, seqs: list[list[int]], *, mark_faults: bool) -> StripColumn:
    rgba_rows = tuple(tuple(rig.token_to_rgba(int(tok)) for tok in seq) for seq in seqs)
    if not mark_faults:
        return StripColumn(title=title, rgba_rows=rgba_rows, badges=None)
    badges: list[tuple[str | None, ...]] = []
    for seq in seqs:
        row_b: list[str | None] = [None]
        for t in range(1, len(seq)):
            pref = seq[:t]
            tok = int(seq[t])
            if tok in rig.live_set_ids(pref):
                row_b.append(None)
            elif (not rig.allow_repeat) and (tok in pref) and (tok in rig.coarse_set_ids(pref)):
                row_b.append("R")
            else:
                row_b.append("X")
        badges.append(tuple(row_b))
    return StripColumn(title=title, rgba_rows=rgba_rows, badges=tuple(badges))


def _save_three_panel_figure(results_by_mode: dict[str, dict[str, Any]], out_path: Path) -> None:
    palette = {
        "A": ("#1f77b4", "o", (4, -10), "Mode A: Markov-1 (repeat allowed)"),
        "B": ("#d62728", "s", (4, 5), "Mode B: All-Lag History (no repeat)"),
    }
    rank_s, im_s, f5_s = [], [], []
    for mk, payload in results_by_mode.items():
        color, marker, offset, label = palette[mk]
        runs = payload["runs"]
        nozzle = float(payload["prediction"]["d_nozzle_predicted"])
        ds = tuple(float(r["d_model"]) for r in runs)
        deffs = tuple(float(r["metrics"]["d_eff_hidden"]) for r in runs)
        ims = tuple(float(r["metrics"]["invalid_mass_mean"]) for r in runs)
        elims = tuple(float(r["metrics"]["elim_live_mean"]) for r in runs)
        keep_idx = {0, min(1, len(ds) - 1), len(ds) - 1} if mk == "A" else set(range(len(ds)))
        pt_lbls = tuple(f"d={int(d)}" if idx in keep_idx else None for idx, d in enumerate(ds))

        rank_s.append(PlotSeries(label=label, color=color, marker=marker, xs=ds, ys=deffs, vline=nozzle))
        im_s.append(PlotSeries(label=label, color=color, marker=marker, xs=ds, ys=ims, vline=nozzle))
        f5_s.append(
            PlotSeries(
                label=label,
                color=color,
                marker=marker,
                xs=elims,
                ys=ims,
                point_labels=pt_lbls,
                label_offset=offset,
            )
        )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.1))
    draw_rank_saturation_ax(ax1, rank_s, title="1. Active Rank d_eff Saturates at Task Complexity")
    draw_metric_curve_ax(
        ax2,
        im_s,
        title="2. Wall Leakage Closes Past Predicted Nozzle",
        xlabel="Configured Width d (d_model)",
        ylabel="Mean InvalidMass (v not in V_live)",
    )
    draw_f5_closure_ax(ax3, f5_s, title="3. Joint Closure Plane (Elim_live, InvalidMass)")
    fig.tight_layout()
    save_deterministic_svg(fig, out_path)


def _replot_from_summary(data_dir: Path, receipts_dir: Path, dataset_seed: int, n_train: int, n_eval: int) -> int:
    saved = json.loads((receipts_dir / "summary.json").read_text(encoding="utf-8"))
    modes_d: dict[str, dict[str, Any]] = saved["modes"]
    widths = saved["protocol"]["widths"]
    strip_targets = {widths[0], 8, 20, widths[-1]}
    for mk, payload in modes_d.items():
        rig = ColorRingRig(n_hues=12, n_shades=3, seq_len=6, hue_step_max=1, shade_step_max=1, allow_repeat=(mk == "A"))
        _, eval_seqs = _build_disjoint_cohorts(
            rig, n_train=n_train, n_eval=n_eval, dataset_seed=dataset_seed, cache_dir=data_dir / "cohorts", tag=f"mode_{mk}"
        )
        cols = [_build_strip_column(rig, "Rule Ground Truth", eval_seqs[:6].tolist(), mark_faults=False)]
        for r in payload["runs"]:
            if r["d_model"] in strip_targets:
                leg = 100.0 * r["metrics"]["rollout_fine_legal"]
                cols.append(_build_strip_column(rig, f"d = {r['d_model']} ({leg:.0f}% legal)", r["metrics"]["sample_rollouts"][:6], mark_faults=True))
        render_color_strip_columns(
            cols,
            suptitle=f"Color-Strip Rollouts — {payload['title']}\n(Matched t=0 openers across widths; X = Off-Hue/Shade Wall Leak, R = Illegal Repeat)",
            out_path=receipts_dir / f"color_strips_mode_{mk}.svg",
        )
    _save_three_panel_figure(modes_d, receipts_dir / "sizing_and_closure.svg")
    return 0


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Foundation 01: Predictive Nat & Nozzle Sizing on Color Walks")
    ap.add_argument("--mode", choices=("A", "B", "both"), default="both")
    ap.add_argument("--widths", default="4,8,12,20,32")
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
    ap.add_argument("--replot-only", action="store_true", help="Re-render SVG figures from existing summary.json")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    gcfg = load_global_config(REPO_ROOT, args.config)
    widths = [int(x.strip()) for x in args.widths.split(",") if x.strip()]
    dev = gcfg.resolve_device(args.device)
    data_dir, receipts_dir = gcfg.resolve_paths(
        repo_root=REPO_ROOT,
        exp_dir=EXP_DIR,
        exp_slug="foundation/01_color_nat_sizing",
        cli_output_dir=args.output_dir,
        publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)
    if args.replot_only:
        return _replot_from_summary(data_dir, receipts_dir, args.dataset_seed, args.n_train, args.n_eval)

    modes = [("A", True, "Mode A: Markov-1 Local Step (allow_repeat=True)")] if args.mode in ("A", "both") else []
    if args.mode in ("B", "both"):
        modes.append(("B", False, "Mode B: Full-Lag Non-Replacement (allow_repeat=False)"))

    results_by_mode: dict[str, dict[str, Any]] = {}
    for mode_key, allow_rep, title in modes:
        rig = ColorRingRig(n_hues=12, n_shades=3, seq_len=6, hue_step_max=1, shade_step_max=1, allow_repeat=allow_rep)
        train_seqs, eval_seqs = _build_disjoint_cohorts(
            rig,
            n_train=args.n_train,
            n_eval=args.n_eval,
            dataset_seed=args.dataset_seed,
            cache_dir=data_dir / "cohorts",
            tag=f"mode_{mode_key}",
        )
        pred = rig.predict_sizing(np.concatenate([train_seqs[:2000], eval_seqs], axis=0))
        print(
            f"\n=== {title} ===\n"
            f"Pre-flight prediction: H(P_rule)={pred.h_rule_mean:.4f} nats | "
            f"HardElim(coarse={pred.hard_elim_coarse_mean:.4f}, fine={pred.hard_elim_fine_mean:.4f}) | "
            f"Cones={pred.total_distinct_cones} | d_nozzle={pred.d_nozzle_predicted} | rec_d={pred.rec_d}",
            flush=True,
        )

        mode_runs: list[dict[str, Any]] = []
        for d in widths:
            run_res = _train_single_width(
                rig,
                train_seqs,
                eval_seqs,
                d_model=d,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                model_seed=args.model_seed,
                stream_seed=args.stream_seed,
                device=dev,
                ckpt_path=data_dir / "checkpoints" / f"mode_{mode_key}_d{d}.pt",
            )
            m = run_res["metrics"]
            print(
                f"  d={d:2d} | params={run_res['n_params']:6d} | d_eff={m['d_eff_hidden']:5.2f} (slack={m['un_fenced_slack']:5.2f}) | "
                f"IM={m['invalid_mass_mean']:.4f} | Elim_live={m['elim_live_mean']:+.4f} | "
                f"Legal={100*m['rollout_fine_legal']:5.1f}% (CoarseHue={100*m['rollout_coarse_hue_legal']:5.1f}%) | "
                f"3-inv={m['self_test_passed']}",
                flush=True,
            )
            mode_runs.append(run_res)

        strip_targets = {widths[0], 8, 20, widths[-1]}
        cols = [_build_strip_column(rig, "Rule Ground Truth", eval_seqs[:6].tolist(), mark_faults=False)]
        for r in mode_runs:
            if r["d_model"] in strip_targets:
                leg_pct = 100.0 * r["metrics"]["rollout_fine_legal"]
                cols.append(
                    _build_strip_column(
                        rig,
                        f"d = {r['d_model']} ({leg_pct:.0f}% legal)",
                        r["metrics"]["sample_rollouts"][:6],
                        mark_faults=True,
                    )
                )
        render_color_strip_columns(
            cols,
            suptitle=f"Color-Strip Rollouts — {title}\n(Matched t=0 openers across widths; X = Off-Hue/Shade Wall Leak, R = Illegal Repeat)",
            out_path=receipts_dir / f"color_strips_mode_{mode_key}.svg",
        )
        results_by_mode[mode_key] = {"title": title, "prediction": dataclasses.asdict(pred), "runs": mode_runs}

    _save_three_panel_figure(results_by_mode, receipts_dir / "sizing_and_closure.svg")
    summary = {
        "experiment": "foundation/01_color_nat_sizing",
        "device": str(dev),
        "seeds": {"model_seed": args.model_seed, "dataset_seed": args.dataset_seed, "stream_seed": args.stream_seed},
        "protocol": {
            "n_hues": 12,
            "n_shades": 3,
            "v_nom": 36,
            "seq_len": 6,
            "widths": widths,
            "n_layers": 2,
            "n_heads": 2,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "n_train": args.n_train,
            "n_eval_disjoint": args.n_eval,
        },
        "modes": results_by_mode,
    }
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
