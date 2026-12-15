# Geometry Levels — Simplex Manifolds, Folding Lenses, and Euclidean Shadows
> Bench classification of experimental gauges by the mathematical space they live in
>
> Companion files: [`conventions.md`](conventions.md) · [`symbols.md`](symbols.md) · [`equations.md`](equations.md) · [`glossary.md`](glossary.md) · [`mlpoking/foundation/geometry.md`](https://github.com/cepunkt/mlpoking/blob/master/foundation/geometry.md) · License: CC0-1.0

---

## 1. The Three Distinct Mathematical Floors

At inference (`Δθ = 0`), no operator inside an autoregressive transformer computes Euclidean distance. Every forward step resolves two conserved `1.0` probability simplexes (`Δ^{t-1}` on input context, `Δ^{|V|-1}` on output readout). Interpreting bench measurements without category errors requires knowing which floor an instrument reads:

| Floor | Mathematical Space | Exact Invariances | What Lives Here |
|-------|--------------------|-------------------|-----------------|
| **1. Intrinsic Geodesic & Simplex Manifold** | Conserved `1.0` probability simplexes (`Δ^{t-1}`, `Δ^{\|V\|-1}`) under Shannon / Fisher-Rao / `D_KL` divergence (`nats`) | Orthogonal rotations of `R^d`, positive pre-norm radial scaling `c · h`, global logit shifts `z + c · 1` | **Actual behavioral state and exclusion walls.** Readout probabilities, target surprise, wall leakage, survivor tilt, and cross-model `nat` differentials. |
| **2. Non-Linear Folding & Tangent Lenses** | Curved many-to-one operators (`LayerNorm` / `RMSNorm`, `softmax(QK^T / √d_k)`, `GELU` / `SwiGLU`, `softmax(z)`) and local step Jacobians `J(θ)` | Local operating-point dependent (`1 / ‖x‖_2` shell radius, `w_i(1 - w_i)` simplex saturation) | **Transmission gears.** Context attention allocations, readout-projected intermediate layer trajectories, and first-order parameter-step tangents `δz = J(θ) Δθ`. |
| **3. Euclidean Observer Shadows** | Flat `R^d` and `R^{\|V\| × d}` coordinate arrays (`‖h_l‖_2`, pairwise `cos`, Euclidean `L2`, `SVD` singular values `σ_i`, participation ratios `PR`) | Rigid orthogonal rotations only *(breaks under radial scaling, coordinate shear, or non-linear folding)* | **Hardware housing diagnostics.** Linear throat occupancy (`d_eff / d`), un-fenced null-space slack (`d - d_eff`), readout nozzle packing, and backward `O(1 / ‖x‖_2)` Jacobian damping. |

---

## 2. Experimental Gauges Classified by Floor

| Gauge Category | Floor | Primary Bench Quantities | What It Measures (and What Not to Over-Read) |
|----------------|-------|--------------------------|----------------------------------------------|
| **Source & Rule Floors** | **1 · Simplex (`nats`)** | `H(P_D)`, `H(P_rule)`, `HardElim`, `N_eff` | Exact external constraint floor in `nats`. Zero dependence on internal model coordinates. |
| **Closed-Rule Boltzmann Ledger** | **1 · Simplex (`nats`)** | `F = H(P_θ)`, `Elim_live`, `InvalidMass`, `Wall_Leak`, `Surv_Tilt`, `Margin` | Exact exclusion-wall integrity and within-cone survivor flatness on `Δ^{\|V\|-1}` where `V_live` is known. |
| **Open-Alphabet Trajectory Ledger** | **1 · Simplex (`nats`)** | `(F, ℓ, g = F - ℓ)`, cumulative fed surprise `S_fed`, carving efficiency `κ`, step displacement `D_KL(P_{c-1} ‖ P_c)` | Coordinate-free carving progress and trajectory arc movement without requiring a closed-rule oracle (`s² = Var_v(z)` sits at the Floor `2 → 1` boundary, still invariant to `z + c · 1`). |
| **Reference-Cone Differentials** | **1 · Simplex (`nats`)** | Shared-vocab `S_out`, `S_narrow`, `D_KL(P_full ‖ P_min)` (`Bridge A`); cross-tokenizer UTF-8 span `nats` (`Bridge B`) | Coordinate-free territory and bluff audit against cramped reference cones (`0` hidden-state alignment required). |
| **Counterfactual Lag Sensitivity** | **1 · Simplex (`nats`)** | `D_KL(P_base ‖ P_pert)` across history lag `k = t - src_pos` | True output-simplex causal sensitivity to history swaps at lag `k`. |
| **Closed-Loop Rollout Survival** | **1 · Simplex (+ Landauer Stamp)** | `Fine Legal %`, `Coarse Legal %`, `Repeat %`, subclass shares, `first_illegal_pos` | Multi-step survival after irreversible discrete token sampling refed into `N - 1`. |
| **Input Attention Simplex** | **2 · Non-Linear Folding** | `w_{t,j}` (`Σ_{j ≤ t} w_{t,j} = 1`), `H(w_t)`, `<BOS>` / turn-delimiter sink shares, prompt-content share | Exact horizontal allocation of the conserved `1.0` context simplex prior to `V` value collapse. |
| **Layerwise Readout Lens** | **2 → 1 · Lens Probe** | `P_l = softmax(W_U Norm_f(h_l))`, `D_KL(P_l ‖ P_{l-1})`, `H(P_l)`, `Elim_coarse(l, t)` vs. `Elim_fine(l, t)` | Passes intermediate `h_l` through the final normalization and unembedding lens to separate mid-layer constraint folding from coasting (`D_KL,mid → 0`) and final-hop readout panic (`D_KL,fin ≫ ref`). Subspaces orthogonal to `W_U` remain dark until later hops fold them toward readout. |
| **First-Order Step Pressure** | **2 · Local Tangent (`J(θ)`)** | `δz = J(θ_pre) Δθ`, `Var(δz)`, Kirchhoff branch covariance shares `Share_m` (`Σ_m Share_m = 1.0`), `TaylorErr` | Exact linear tangent kick across all non-linear lenses at `θ_pre`. `TaylorErr > 0.3` flags finite step overshoot across curved terrain. |
| **Sublayer Collinearity & Norm Scale** | **3 → 2 · Coupling Shadow** | `cos(Δh_l, h_{l-1})`, `‖Δh_attn‖_2 / ‖Δh_ffn‖_2`, `Pre-Norm` rail drop (`ref_L2 / ‖h_L‖_2`) vs. `Post-Sublayer` surge (`‖h_L‖_2 / ref_L2`) | Basis-free geometry of residual accumulation. Sign depends strictly on normalization wiring: collinear chute slides inflate `‖h_L‖_2` under `Post-Sublayer RMSNorm` and invert naive `‖Δh_L‖_2 / ‖h_L‖_2` ratios. |
| **Residual & FFN Dampers** | **3 · Euclidean Shadow** | Pre-norm `‖h_l‖_2`, `Channel_PR`, `max_ch / rms`, `FFN_PR / d_mlp` | `‖h_L‖_2` has **zero** forward effect after final normalization divides it out; its dynamic role during carving is setting the `O(1 / ‖x‖_2)` **backward** gradient damper on irreducible-entropy slots. |
| **Effective Rank & Slack** | **3 · Euclidean Shadow** | `SVD` Shannon effective rank `d_eff = exp(H(p_σ))`, un-fenced slack `d - d_eff` | Measures the flat hyperplane bounding box of centered activations (`S¹` ring = `2` flat SVD dims), diagnosing throat crowding vs. un-fenced orthogonal null-space slack. |
| **Nozzle Packing & Parameter Travel** | **3 · Euclidean Shadow** | Within-class vs. cross-class `cos` in `token_emb` / `W_U`, `‖W‖_2`, `‖θ(t) - θ(0)‖_2` | Angular hyperplane packing at the `W_U` readout nozzle and raw float displacement. |

---

## 3. Fast Bench Reading Rules

1. **Judge behavioral change and wall integrity on Floor 1 (`nats`):** Check `(F, ℓ, g)`, `D_KL = Wall_Leak + Surv_Tilt`, `(Elim_live, InvalidMass)` jointly, and reference-cone `nat` differentials first.
2. **Locate internal bottlenecks on Floor 2:** Use branch covariance shares (`Share_m`), horizontal `1.0`-simplex concentration/sinks, and depth-projected `D_KL(P_l ‖ P_{l-1})` to see where folding occurred or stalled.
3. **Never mistake Floor-3 shadows for Floor-1 causes:**
   - Non-zero Euclidean weight travel `‖Δθ‖_2` inside a `LayerNorm` mean-subtraction null space produces **`0.0` Floor-1 logit change**.
   - Intact `SVD d_eff` does **not** rule out Floor-1 tail collapse: narrow post-training warps can reprice early trajectory forks (`Elim_live > 0`) and flip `> 90%` of rollouts while leaving `d_eff` unchanged.
   - Clamping sparse Floor-3 damper coordinates ("hallucination neurons") disturbs shared Kirchhoff pathways and shifts ungrounded Floor-1 mass sideways into adjacent floodplain fabrications without creating an internal `null` state.
