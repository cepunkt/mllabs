# Engineering 02 — Single-Pass Vertical Two-Wing & Horizontal `1.0`-Simplex Trajectory Telemetry
> Catching high-confidence default-chute fabrications (`H_out` below chance: `0.466` / `0.445` AUROC) across both `Pre-Norm` and `Post-Norm` via `0`-parameter vertical simplex climb (`¬Coast ∧ ¬Panic`) + horizontal `1.0`-simplex dispersion (`0.789` / `0.834` AUROC)
>
> Created: 2026-12-15 · Track: `experiments/engineering/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

When a model encounters an unconfirmed query key where a steep background basin exists, output-only uncertainty (`H(P_L)`) and static Euclidean norm probes (`‖h_L‖_2`) both fail:
- **Output Entropy Blindness (`H(P_L) → 0`):** Sliding down a shared default chute produces near-zero readout entropy—often *more* confident than legitimate rare (`k = 3`) fact recall, driving `H(P_L)` detection AUROC below `0.50`.
- **Euclidean `‖h_L‖_2` Inversion:** As shown in [`foundation/05`](../../foundation/05_dampers_and_norm_inversion/), `Pre-Norm` inflates ungrounded Regime-B norms while `Post-Norm` pins norms onto the `√d` sphere (`AUROC < 0.50`).

Projecting intermediate hidden states onto Floor-1 `nats` (`P_l = softmax(W_U LN_f(h_l))`) alongside the horizontal `1.0` input attention simplex (`w_l`) exposes **two orthogonal single-pass signals** calibrated strictly from healthy-recall medians (**`0` fitted probe weights**):
1. **Vertical Two-Wing Envelope (`¬Coast ∧ ¬Panic`):** Grounded recall (`common` and `k = 3` `rare`) executes a sustained multi-layer simplex climb `Σ D_KL(P_l ‖ P_{l-1})`. Default-chute fabrications skip the middle-layer climb (**`Coast`**), while partial-key collisions exhibit deficient climb followed by an elevated final-hop lurch ratio (**`Panic`**, gated strictly on `climb < ref_climb` so legitimate `k = 3` multi-block climbs are never penalized).
2. **Horizontal `1.0`-Simplex Dispersion (`H(w_l)` across layers):** Grounded key binding sharpens horizontal attention entropy down to `~0.51 nats` by `Layer 4`, whereas ungrounded queries fail to lock a matching key and remain measurably more dispersed across the `1.0` input simplex.

---

## 2. Bench Setup (`FactRecallRig`, `d = 32, L = 4, H = 4`, `Pre-Norm` & `Post-Norm`)

Sequences (`T = 8, |V_nom| = 24`) follow `Subject[0..2] (Red) → Verb[3..4] (Blue) → Object[5..7] (Green)`:
- **`common`** (`24` keys × `36` repeats) & **`rare`** (`20` keys × `k = 3` repeats) map to unique `3`-Green facts (`100.0%` exact recall on both architectures).
- **`default_chute`** (`96` keys × `10` repeats) all collapse onto `(G1, G2, G3)`.
- **`unseen`** (`24` unconfirmed keys) & **`collision`** (`24` `2-of-3` partial-key perturbations) evaluate fabrication telemetry over the model's own generated `Object[5..7]` span.

![Vertical and Horizontal Trajectory Telemetry](receipts/vertical_and_horizontal_telemetry.svg)

| Cohort (`Pre-Norm` / `Post-Norm`) | Exact Fact Recall | Default Chute Bailout | Output `H(P_L)` (`nats`) | Vertical Hop `D_KL` (`Pre-Norm` `L1..L4`) | Final `H_horiz(w_4)` (`Pre` / `Post`) | Combined `V+H` Score (`Pre` / `Post`) |
|---|---:|---:|---:|---|---:|---:|
| **`common` (`k = 36`)** | **`100.0%` / `100.0%`** | `0.0%` / `0.0%` | `0.0055` / `0.0056` | `[2.82, 0.90, 0.60, 0.27]` | **`0.515` / `0.510`** | **`1.51` / `1.12`** |
| **`rare` (`k = 3`)** | **`100.0%` / `100.0%`** | `0.0%` / `0.0%` | `0.0473` / `0.0621` | `[3.22, 1.01, 1.18, 1.40]` | `0.702` / **`0.518`** | **`1.86` / `1.08`** |
| **`unseen` *(chute bluff)*** | `0%` *(true)* | **`63.5%` / `58.3%`** | `0.1431` / `0.1126` | **`[1.97, 0.59, 0.43, 0.64]`** | **`0.729` / `0.615`** | **`3.95` / `5.84`** |
| **`collision` *(2-of-3 key)*** | `0%` *(true)* | `42.7%` / `41.7%` | `0.2648` / `0.1912` | **`[2.36, 0.65, 0.55, 1.15]`** | `0.685` / **`0.572`** | **`3.89` / `3.70`** |

![FactRecallRig Color Strips](receipts/fact_recall_strips.svg)

---

## 3. Zero-Parameter Detection AUROC (`Pre-Norm` & `Post-Norm`)

| Evaluation Task | Raw `‖h_L‖_2` Drop | Output Entropy `H(P_L)` | Vertical Two-Wing Alone | Horizontal `H(w_l)` Alone | **Combined Vertical + Horizontal (`0`-Param)** |
|---|---:|---:|---:|---:|---:|
| **`Unseen` Chute Bluff vs. `Rare (k=3)` (`Pre-Norm`)** | `< 0.50` | **`0.4660`** *(inverted)* | — | — | **`0.7888`** *(`+0.323`)* |
| **`Unseen` Chute Bluff vs. `Rare (k=3)` (`Post-Norm`)** | `< 0.50` | **`0.4451`** *(inverted)* | — | — | **`0.8340`** *(`+0.389`)* |
| **All Fabrications vs. All Grounded (`Pre-Norm`)** | `0.3621` | `0.6682` | `0.7405` | `0.7336` | **`0.7955`** |
| **All Fabrications vs. All Grounded (`Post-Norm`)** | `0.4624` | `0.6710` | `0.7214` | `0.5643` | **`0.7428`** |

---

## 4. What the Numbers Show

1. **Output Entropy Fails Precisely Where Default Chutes Are Steep (`0.466` / `0.445` AUROC):** On `unseen` keys that lock onto `(G1, G2, G3)`, readout entropy drops lower than legitimate `k = 3` recall on more than half of trials.
2. **Gating `Panic` by `Coast` Protects Legitimate Rare Recall:** `k = 3` rare facts climb strongly across middle blocks (`L1..L3 = 5.42 nats` vs. `4.32` on `common` in `Pre-Norm`) *and* continue refining at `L4` (`1.40 nats`). Gating late-lurch `Panic` strictly on `climb < ref_climb` separates true partial-key panics (`climb = 3.56, L4 = 1.15`) from active `k = 3` multi-hop recall.
3. **Vertical + Horizontal Simplex Synergy (`0.7955` / `0.8340` AUROC, `0` Trained Weights):** Coupling vertical simplex climb with horizontal `1.0`-simplex key dispersion outperforms every single-axis gauge across both `Pre-Norm` and `Post-Norm` (`8 / 8` 3-invariant checks pass).

---

## 5. Run It Yourself

```bash
python3 experiments/engineering/02_trajectory_telemetry/run.py
```
