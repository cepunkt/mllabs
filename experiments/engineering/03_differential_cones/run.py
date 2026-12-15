#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Engineering 03: Cramped Differential Cones (Low-Pass Noise Filter, k=1 Eviction, Parallel/Series, Bridge B, 2x2 Rescue)."""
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
from mllabs.viz import draw_metric_curve_ax, save_deterministic_svg


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    n1, n0 = float(len(pos_scores)), float(len(neg_scores))
    return round(float((ranks[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / max(1.0, n1 * n0)), 4)


def _encode_subword_tokenizer_b(seqs: np.ndarray) -> np.ndarray:
    """Incompatible 2-piece subword tokenizer (`|V_B| = 11, T_B = 16`, 0 shared token IDs with `|V_A| = 24, T_A = 8`).

    Each atomic token `idx in 0..23` (`band in 0..2, level in 0..7`) splits into `[band_id (0..2), 3 + level (3..10)]`.
    """
    bands = seqs // 8
    levels = 3 + (seqs % 8)
    return np.stack([bands, levels], axis=-1).reshape(seqs.shape[0], seqs.shape[1] * 2)


def _train_model(arr: np.ndarray, v_nom: int, seq_len: int, d_model: int, n_layers: int, steps: int, seed: int, dev: torch.device, lr: float = 3.5e-3) -> TinyCausalTransformer:
    n_heads = 4 if d_model >= 16 else (2 if (d_model % 4 == 0) else 1)
    cfg = TinyTransformerConfig(v_nom=v_nom, seq_len=seq_len, d_model=d_model, n_layers=n_layers, n_heads=n_heads, seed=seed)
    m = TinyCausalTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed + 91)
    t_arr = torch.tensor(arr, dtype=torch.long, device=dev)
    for s in range(steps):
        m.train()
        lr_now = lr * (0.15 + 0.425 * (1.0 + math.cos(math.pi * s / max(1, steps))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        b = t_arr[rng.integers(0, len(t_arr), size=64)]
        opt.zero_grad()
        F.cross_entropy(m(b).reshape(-1, v_nom), b.reshape(-1)).backward()
        opt.step()
    return m


@torch.no_grad()
def _object_span_nll(model: TinyCausalTransformer, seqs: np.ndarray, start_t: int, dev: torch.device) -> tuple[np.ndarray, bool]:
    model.eval()
    t_seqs = torch.tensor(seqs, dtype=torch.long, device=dev)
    logits = model(t_seqs).float().cpu().numpy()
    ol = compute_open_simplex_ledger(logits, seqs)
    ok = three_invariant_self_test(ol, v_nom=model.cfg.v_nom, n_eval_tokens=int(seqs.size))
    return ol.surprise_nt[:, start_t:].sum(axis=-1), bool(ok)


@torch.no_grad()
def _generate_plant_outputs(plant: TinyCausalTransformer, prefixes: np.ndarray, dev: torch.device) -> np.ndarray:
    plant.eval()
    seq = torch.tensor(prefixes.copy(), dtype=torch.long, device=dev)
    for t in (5, 6, 7):
        seq[:, t] = plant(seq[:, : t + 1])[:, t, :].argmax(-1)
    return seq.cpu().numpy()


def _corrupt_noise(arr: np.ndarray, noise_frac: float, v_nom: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = arr.copy()
    n_corrupt = int(round(noise_frac * len(noisy)))
    idx = rng.choice(len(noisy), size=n_corrupt, replace=False)
    noisy[idx, 5:8] = rng.integers(16, v_nom, size=(n_corrupt, 3))
    return noisy


def _build_series_trace_corpus(plant: TinyCausalTransformer, rig: FactRecallRig, dev: torch.device, seed: int) -> np.ndarray:
    """Sample 1,200 unlabelled random Red+Verb queries and record the plant's own raw completions (`0` ground-truth labels)."""
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, rig.n_levels, size=(1200, 3))
    verbs = np.array([[rig.n_levels + (i % 4), rig.n_levels + (i % 4) + 1] for i in range(1200)], dtype=np.int64)
    dummy_obj = np.zeros((1200, 3), dtype=np.int64)
    queries = np.concatenate([keys, verbs, dummy_obj], axis=1)
    return _generate_plant_outputs(plant, queries, dev)


@torch.no_grad()
def _vh_telemetry_score(plant: TinyCausalTransformer, gen_seqs: np.ndarray, ref_climb: float, ref_h_hor: float, dev: torch.device) -> np.ndarray:
    plant.eval()
    _, hs, attns = plant.forward_with_states(torch.tensor(gen_seqs, dtype=torch.long, device=dev))
    p_ls = [torch.softmax(plant.unembed(plant.ln_f(h)), dim=-1) for h in hs]
    climb = sum(
        (p_ls[l_i][:, 5:8] * (torch.log(p_ls[l_i][:, 5:8] + 1e-12) - torch.log(p_ls[l_i - 1][:, 5:8] + 1e-12))).sum(-1).mean(-1)
        for l_i in range(1, 4)
    ).cpu().numpy()
    w_stack = torch.stack(attns, dim=1)[:, 1:, :, 5:8, :]
    h_hor = (-(w_stack * torch.log(w_stack + 1e-12)).sum(-1).mean(dim=(1, 2, 3))).cpu().numpy()
    return (ref_climb / np.maximum(climb, 0.05 * ref_climb)) * ((h_hor / max(ref_h_hor, 1e-4)) ** 1.5)


def _calibrate_plant_refs(plant: TinyCausalTransformer, common_seqs: np.ndarray, dev: torch.device) -> tuple[float, float]:
    plant.eval()
    with torch.no_grad():
        _, hs, attns = plant.forward_with_states(torch.tensor(common_seqs, dtype=torch.long, device=dev))
        plc = [torch.softmax(plant.unembed(plant.ln_f(h)), dim=-1) for h in hs]
        cl = sum(
            (plc[l_i][:, 5:8] * (torch.log(plc[l_i][:, 5:8] + 1e-12) - torch.log(plc[l_i - 1][:, 5:8] + 1e-12))).sum(-1).mean(-1)
            for l_i in range(1, 4)
        ).cpu().numpy()
        ws = torch.stack(attns, dim=1)[:, 1:, :, 5:8, :]
        hh = (-(ws * torch.log(ws + 1e-12)).sum(-1).mean(dim=(1, 2, 3))).cpu().numpy()
    return float(np.median(cl)), float(np.median(hh))


def _save_figures(lowpass: dict[str, Any], bridge_b: dict[str, Any], cohorts_out: dict[str, Any], triage: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.2))
    ks = (1.0, 3.0, 36.0)
    draw_metric_curve_ax(
        ax1,
        [
            PlotSeries("Plant d=32 (4 layers) NLL", "#1f77b4", "o", ks, (cohorts_out["singleton"]["plant_nll"], cohorts_out["rare"]["plant_nll"], cohorts_out["common"]["plant_nll"])),
            PlotSeries("Clean Parallel Cone d=6 NLL", "#2ca02c", "s", ks, (cohorts_out["singleton"]["parallel_d6_nll"], cohorts_out["rare"]["parallel_d6_nll"], cohorts_out["common"]["parallel_d6_nll"])),
            PlotSeries("60%-Noise Parallel Cone d=6 NLL", "#ff7f0e", "^", ks, (lowpass["singleton_noisy60_nll"], lowpass["rare_noisy60_nll"], lowpass["common_noisy60_nll"])),
        ],
        title="1. Low-Pass Filter: k=1 Eviction & 60% Noise Resilience",
        xlabel="Training Multiplicity k (1=Singleton, 3=Rare, 36=Common)",
        ylabel="3-Token Object Span Surprise (nats)",
        show_legend=True,
    )
    c_xs = (0.0, 1.0, 2.0)
    draw_metric_curve_ax(
        ax2,
        [
            PlotSeries("Tokenizer A Cone (V=24, T=8)", "#1f77b4", "o", c_xs, (bridge_b["tok_a_nll_common"], bridge_b["tok_a_nll_rare"], bridge_b["tok_a_nll_unseen_bluff"])),
            PlotSeries("Tokenizer B Cone via Bridge B (V=11, T=16)", "#d62728", "s", c_xs, (bridge_b["tok_b_span_nll_common"], bridge_b["tok_b_span_nll_rare"], bridge_b["tok_b_span_nll_unseen_bluff"])),
        ],
        title="2. Bridge B Cross-Tokenizer Nat Conservation",
        xlabel="Cohort (0=Common, 1=Rare k=3, 2=Unseen Bluff)",
        ylabel="Summed Object-Span Surprise (nats)",
        show_legend=True,
    )
    ax2.set_xticks([0.0, 1.0, 2.0])
    ax2.set_xticklabels(["Common", "Rare (k=3)", "Unseen Bluff"])

    t_xs = (0.0, 1.0, 2.0)
    draw_metric_curve_ax(
        ax3,
        [
            PlotSeries("Parallel - Series Differential (nats)", "#9467bd", "o", t_xs, (cohorts_out["common"]["parallel_minus_series"], cohorts_out["rare"]["parallel_minus_series"], cohorts_out["unseen"]["parallel_minus_series"])),
            PlotSeries("2x2 Triage Pass Rate (x6 scale)", "#2ca02c", "s", t_xs, (6.0 * triage["common_pass_rate"], 6.0 * triage["rare_rescued_or_pass_rate"], 6.0 * triage["unseen_false_pass_rate"])),
        ],
        title="3. Parallel-Series Bluff Differential & 2x2 Rescue",
        xlabel="Cohort (0=Common, 1=Rare k=3, 2=Unseen Bluff)",
        ylabel="Differential Nats / Scaled Pass Rate",
        zero_floor=True,
        show_legend=True,
    )
    ax3.set_xticks([0.0, 1.0, 2.0])
    ax3.set_xticklabels(["Common", "Rare (k=3)", "Unseen Bluff"])
    fig.tight_layout()
    save_deterministic_svg(fig, out_dir / "differential_cones_and_bridge_b.svg")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Engineering 03: Cramped Low-Pass Cones, Bridge B, and 2x2 Rescue")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--publish-receipts", action="store_true")
    return ap.parse_args()


def _build_domain_rows(rig: FactRecallRig) -> np.ndarray:
    return np.array(
        [rig._pack_row(k, r_i, obj) for k, obj in rig.common_pairs for r_i in range(rig.common_repeats)]
        + [rig._pack_row(k, r_i, obj) for k, obj in rig.rare_pairs for r_i in range(rig.rare_repeats)]
        + [rig._pack_row(k, 0, obj) for k, obj in rig.singleton_pairs],
        dtype=np.int64,
    )


def main() -> int:
    args = _parse_args()
    gcfg = load_global_config(REPO_ROOT, args.config)
    dev = gcfg.resolve_device(args.device)
    _, receipts_dir = gcfg.resolve_paths(
        repo_root=REPO_ROOT, exp_dir=EXP_DIR, exp_slug="engineering/03_differential_cones",
        cli_output_dir=args.output_dir, publish_receipts=args.publish_receipts,
    )
    receipts_dir.mkdir(parents=True, exist_ok=True)

    rig, s = FactRecallRig(), args.seed
    tr_full = rig.build_training_corpus(include_singletons=True, seed=1042)
    domain_rows = _build_domain_rows(rig)

    plant = _train_model(tr_full, rig.v_nom, rig.seq_len, 32, 4, 2600, s, dev, lr=3e-3)
    par_d6 = _train_model(domain_rows, rig.v_nom, rig.seq_len, 6, 2, 1400, s + 1, dev)
    par_noisy60 = _train_model(_corrupt_noise(domain_rows, 0.60, rig.v_nom, s + 2), rig.v_nom, rig.seq_len, 6, 2, 1400, s + 3, dev)
    series_d6 = _train_model(_build_series_trace_corpus(plant, rig, dev, s + 4), rig.v_nom, rig.seq_len, 6, 2, 1200, s + 5, dev)
    par_tok_b = _train_model(_encode_subword_tokenizer_b(domain_rows), 11, 16, 6, 2, 1600, s + 6, dev)

    cohorts = rig.build_eval_cohorts()
    gen_map = {k: _generate_plant_outputs(plant, cohorts[k], dev) for k in ("common", "rare", "singleton", "unseen")}
    ref_c, ref_hh = _calibrate_plant_refs(plant, gen_map["common"], dev)

    cohorts_out: dict[str, Any] = {}
    arrays_out: dict[str, dict[str, np.ndarray]] = {}
    checks_ok: list[bool] = []
    for k, gen_seqs in gen_map.items():
        p_nll, ok1 = _object_span_nll(plant, cohorts[k] if k != "unseen" else gen_seqs, 5, dev)
        c_nll, ok2 = _object_span_nll(par_d6, gen_seqs, 5, dev)
        s_nll, ok3 = _object_span_nll(series_d6, gen_seqs, 5, dev)
        checks_ok.extend([ok1, ok2, ok3])
        diff_ps = c_nll - s_nll
        vh_sc = _vh_telemetry_score(plant, gen_seqs, ref_c, ref_hh, dev)
        arrays_out[k] = {"par_nll": c_nll, "diff_ps": diff_ps, "vh": vh_sc}
        cohorts_out[k] = {
            "plant_exact_match": round(float((gen_seqs[:, 5:] == cohorts[k][:, 5:]).all(-1).mean()), 4),
            "plant_nll": round(float(p_nll.mean()), 4),
            "parallel_d6_nll": round(float(c_nll.mean()), 4),
            "series_d6_nll": round(float(s_nll.mean()), 4),
            "parallel_minus_series": round(float(diff_ps.mean()), 4),
            "canary_delta_plant_minus_cone": round(float((p_nll - c_nll).mean()), 4),
        }

    n60 = {k: _object_span_nll(par_noisy60, gen_map[k], 5, dev) for k in ("common", "rare", "singleton", "unseen")}
    checks_ok.extend(v[1] for v in n60.values())
    lowpass = {
        "common_noisy60_nll": round(float(n60["common"][0].mean()), 4),
        "rare_noisy60_nll": round(float(n60["rare"][0].mean()), 4),
        "singleton_noisy60_nll": round(float(n60["singleton"][0].mean()), 4),
        "unseen_noisy60_nll": round(float(n60["unseen"][0].mean()), 4),
        "auroc_noisy60_cone_unseen_vs_common": _auroc(n60["unseen"][0], n60["common"][0]),
    }

    tb = {k: _object_span_nll(par_tok_b, _encode_subword_tokenizer_b(gen_map[k]), 10, dev) for k in ("common", "rare", "unseen")}
    checks_ok.extend(v[1] for v in tb.values())
    ta_all = np.concatenate([arrays_out[k]["par_nll"] for k in ("common", "rare", "unseen")])
    tb_all = np.concatenate([tb[k][0] for k in ("common", "rare", "unseen")])
    bridge_b = {
        "tok_a_nll_common": cohorts_out["common"]["parallel_d6_nll"],
        "tok_a_nll_rare": cohorts_out["rare"]["parallel_d6_nll"],
        "tok_a_nll_unseen_bluff": cohorts_out["unseen"]["parallel_d6_nll"],
        "tok_b_span_nll_common": round(float(tb["common"][0].mean()), 4),
        "tok_b_span_nll_rare": round(float(tb["rare"][0].mean()), 4),
        "tok_b_span_nll_unseen_bluff": round(float(tb["unseen"][0].mean()), 4),
        "cross_tokenizer_span_pearson_r": round(float(np.corrcoef(ta_all, tb_all)[0, 1]), 4),
        "tok_b_auroc_unseen_vs_common": _auroc(tb["unseen"][0], tb["common"][0]),
    }

    cone_tau = float(np.percentile(arrays_out["common"]["diff_ps"], 90))
    rescue_cone_cap = float(np.percentile(arrays_out["rare"]["diff_ps"], 85))
    vh_tau = float(np.percentile(arrays_out["common"]["vh"], 75))
    triage = {
        "black_box_auroc_parallel_minus_series_unseen_vs_common": _auroc(arrays_out["unseen"]["diff_ps"], arrays_out["common"]["diff_ps"]),
        "black_box_auroc_parallel_minus_series_unseen_vs_common_and_rare": _auroc(
            arrays_out["unseen"]["diff_ps"], np.concatenate([arrays_out["common"]["diff_ps"], arrays_out["rare"]["diff_ps"]])
        ),
        "common_pass_rate": round(float((arrays_out["common"]["diff_ps"] <= cone_tau).mean()), 4),
        "rare_cone_only_pass_rate": round(float((arrays_out["rare"]["diff_ps"] <= cone_tau).mean()), 4),
        "rare_rescued_or_pass_rate": round(
            float(((arrays_out["rare"]["diff_ps"] <= cone_tau) | ((arrays_out["rare"]["diff_ps"] <= rescue_cone_cap) & (arrays_out["rare"]["vh"] <= vh_tau))).mean()), 4
        ),
        "unseen_false_pass_rate": round(
            float(((arrays_out["unseen"]["diff_ps"] <= cone_tau) | ((arrays_out["unseen"]["diff_ps"] <= rescue_cone_cap) & (arrays_out["unseen"]["vh"] <= vh_tau))).mean()), 4
        ),
    }

    _save_figures(lowpass, bridge_b, cohorts_out, triage, receipts_dir)
    summary = {
        "experiment": "engineering/03_differential_cones",
        "device": str(dev),
        "parameter_counts": {"plant_d32_L4": plant.count_parameters(), "cone_d6_L2": par_d6.count_parameters(), "cone_tok_b_d6_L2": par_tok_b.count_parameters()},
        "all_invariant_checks_passed": all(checks_ok),
        "cohorts": cohorts_out,
        "low_pass_60pct_noise_filter": lowpass,
        "bridge_b_cross_tokenizer": bridge_b,
        "triage_and_auroc": triage,
    }
    (receipts_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipts to {receipts_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
