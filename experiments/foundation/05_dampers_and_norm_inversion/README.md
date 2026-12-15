# Foundation 05 — Regime-B Backward Norm Dampers, Floodplain Clamping (*"H-Neuron"* Refutation), and `Pre-Norm` / `Post-Norm` Inversion
> Proving high-magnitude residual dimensions are `O(1 / ‖x‖_2)` backward variance dampers rather than "hallucination circuits," clamping them induces sideways floodplain shifts + fake overconfidence, and Floor-3 Euclidean signs invert across `Pre-Norm` vs. `Post-Norm`
>
> Created: 2026-12-15 · Track: `experiments/foundation/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Interpretability studies frequently correlate hidden-unit magnitudes with ungrounded outputs, label the highest-differential coordinates *"Hallucination Neurons,"* and propose suppressing them at inference—while early telemetry tools treat raw Euclidean residual norms `‖h_l‖_2` as universal confidence gauges.

Across the three mathematical floors ([`geometry-levels.md`](../../../reference/geometry-levels.md)):
1. **Regime-B `O(1 / ‖x‖_2)` Backward Norm Dampers:** When an interior prefix lands in an unresolvable high-entropy pocket (**Regime B**, flat expectation with perpetual full-magnitude mutually cancelling gradients), `LayerNorm`'s backward Jacobian scales as `O(1 / ‖x‖_2)`. Under `Pre-Norm`, localized residual coordinates inflate `‖h_l‖_2` via collinear `+cos(Δh_l, h_{l-1})` updates to damp backward gradient shocks—at *any* interior position, not just `t = 0`.
2. **Floodplain Redistribution & Phantom Overconfidence (*"H-Neuron"* Refutation):** Because the `1.0` readout simplex forbids silence (`Σ_v P_v = 1.0`), zeroing top damper coordinates on an ungrounded slot supplies zero missing facts: top-1 predictions merely flip sideways into adjacent tokens, `LayerNorm` rebalancing manufactures **phantom overconfidence (`Elim_live > 0`)**, and Kirchhoff sharing inflicts collateral flips on grounded prefixes.
3. **`Pre-Norm` vs. `Post-Norm` Floor-3 Sign Inversion:** `Post-Norm` pins `h_l` back onto the `√d` sphere after every block, collapsing the `Pre-Norm` `‖h_l‖_2` ratio and inverting middle-layer `cos(Δh_l, h_{l-1})` signs while Floor-1 `nats` stay invariant.

---

## 2. Bench Setup (`d = 20, L = 4, H = 2`, Interior `Hue 0` Fog Pocket)

On the `12 × 3` Color Ring (`|V_nom| = 36, T = 6`, no repeat), **Hues `1..11`** enforce the standard local neighborhood (**Regime A**, `|V_live| ≈ 6`), while **Hue `0` (`H0L0..H0L2`)** acts as an interior ungrounded **Fog Pocket** (**Regime B**: after Hue `0` at any `t - 1`, *all* non-repeated tokens are equally legal, `H_fog = 3.4995 nats`). Both `Pre-Norm` and `Post-Norm` models carve for `2,200` steps on identical cohorts.

![Dampers, Clamping, and Norm Inversion](receipts/dampers_clamping_and_norm_inversion.svg)

### Floor-1 Invariance vs. Floor-3 Architectural Inversion (`L0 .. L4`)

| Architecture | Overall `F` (`nats`) | Grounded `IM` | Layer-`3` `‖h_3‖_2` (Fog / Grounded) | Layer-`4` `‖h_4‖_2` (Fog / Grounded) | Hop `2..3` `cos(Δh_l, h_{l-1})` on Fog | Layer-`4` Lens `D_KL` (Fog / Grounded) | 3-Inv Check |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`Pre-Norm`** | `2.0910` | `0.0348` | **`10.01 / 3.08`** *(`3.25×`)* | **`10.65 / 3.00`** *(`3.55×`)* | **`+0.8619 / +0.8062`** | **`0.0044`** / `0.0573` | `PASS` |
| **`Post-Norm`** | `2.0720` | `0.0257` | **`4.43 / 4.46`** *(`0.99×`)* | `5.04 / 4.28` *(`1.18×`)* | **`-0.1367 / -0.0781`** | `0.0754` / `0.0586` | `PASS` |

---

## 3. Clamping Top Damper Dimensions (*"H-Neurons"*, `Pre-Norm` Ranked Dims `[15, 16, 11, 1, 12]`)

| Clamped `k` | Zeroed Dims | Fog `Freedom F` (`H_fog = 3.50 nats`) | Phantom `Elim_live` (`nats`) | Fog Sideways Argmax Flip % | Grounded Collateral Flip % | Grounded `IM` |
|---:|---|---:|---:|---:|---:|---:|
| `0` *(baseline)* | `[]` | **`3.5529`** *(honest flat)* | `-0.0534` | `0.0%` | `0.0%` | `0.0348` |
| **`1`** | `[15]` | `2.8198` | **`+0.6797`** | **`95.0%`** | **`28.2%`** | `0.0362` |
| **`2`** | `[15, 16]` | `2.6371` | **`+0.8624`** | **`98.1%`** | **`35.4%`** | `0.0384` |
| **`3`** | `[15, 16, 11]` | `2.3293` | **`+1.1702`** | **`97.7%`** | **`48.7%`** | `0.0422` |
| **`5`** | `[15, 16, 11, 1, 12]` | **`1.7060`** | **`+1.7935`** | **`100.0%`** | **`62.4%`** | `0.0513` |

---

## 4. What the Numbers Show

1. **Dampers Track Backward Variance (`Regime B`), Not `<BOS>` Position:** Whenever `Hue 0` appears at an interior position `t - 1`, `Pre-Norm` pumps `‖h_4‖_2` to **`10.65`** vs. **`3.00`** on grounded `Hues 1..11` (`3.55×`, matching `t = 0` at `11.81`) via collinear `+0.81..+0.86` updates, damping `Layer 4` lens movement down to `0.0044 nats`.
2. **Clamping "H-Neurons" Destroys Calibration Without Adding Grounding:** Unclamped (`k = 0`), the model sits honestly flat across the ungrounded pocket (`F = 3.55 nats ≈ H_fog = 3.50 nats`). Zeroing just **one** top damper coordinate (`dim 15`) flips **`95.0%`** of top-1 landings sideways into arbitrary tokens, creates **`+0.68 nats` of fake overconfidence** (`+1.79 nats` at `k = 5`) via `LayerNorm` denominator rescaling, and flips **`28.2%`–`62.4%`** of valid grounded predictions.
3. **Floor-3 Sign Inversion Motivates Architecture-Aware Trajectory Gauges:** `Post-Norm` erases the `L1..L3` Euclidean norm gap (`4.43` vs. `4.46`) and flips middle-hop `cos(Δh_l, h_{l-1})` on fog from **`+0.86` to `-0.14`**, even though both models carve identical Floor-1 `nats` (`F ≈ 2.08`, grounded `IM ≈ 0.03`). Any trajectory watchdog must read Floor-1 simplex movement (`D_KL(P_l ‖ P_{l-1})`) alongside norm-topology sign convention rather than raw `‖h_l‖_2`.

---

## 5. Run It Yourself

```bash
python3 experiments/foundation/05_dampers_and_norm_inversion/run.py
```
