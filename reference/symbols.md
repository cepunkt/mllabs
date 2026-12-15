# Symbols & Bench Gauge Decoder
> Human-scale lookup for mathematical symbols, table headers, units, and clean reference anchors across `mllabs` experiments
>
> Companion files: [`conventions.md`](conventions.md) · [`geometry-levels.md`](geometry-levels.md) · [`equations.md`](equations.md) · [`glossary.md`](glossary.md) · [`mlpoking/foundation/notation.md`](https://github.com/cepunkt/mlpoking/blob/master/foundation/notation.md) · License: CC0-1.0

All entropy, surprise, divergence, and log-odds margin quantities are measured in **nats** (`base e`) unless explicitly marked `bits` (`1 nat = 1 / ln 2 ≈ 1.4427 bits`; `1 bit = ln 2 ≈ 0.6931 nats`).

---

## 1. Sequence, Rule Set, and Apparatus Symbols

| Symbol | Unit / Type | Reference Anchor | Meaning |
|--------|-------------|------------------|---------|
| **`V_nom`** (`\|V_nom\|`) | Token alphabet | Nominal ceiling `ln\|V_nom\|` | Full discrete readout vocabulary (including special tokens `<BOS>`, `<EOS>`, `<PAD>`). Every output softmax denominator sums over all `\|V_nom\|` entries. |
| **`V_coarse(c)`** | Token subset | `V_live(c) ⊆ V_coarse(c) ⊆ V_nom` | Coarse category fluency set legal after prefix `c` ignoring fine history constraints (e.g., all items in the active category before non-replacement filtering). |
| **`V_live(c)`** (`K(t)`) | Token subset | `K(t) = \|V_live(c)\|` | Exact set of fine-rule-valid continuations after prefix `c` on closed-rule tasks. |
| **`C_t`** (`Σ_t \|C_t\|`) | Distinct subsets | `≥ 1` per position | Distinct valid survivor cones `V_live(c)` reachable at position `t`. `Σ_t \|C_t\|` sets the combinatorial separation demand on the readout projection `R^d → R^{\|V_nom\|}`. |
| **`c`** / **`X_<t`** | Token sequence | Causal prefix `x_0 .. x_{t-1}` | Visible `0`-based causal history conditioning step `t ∈ {0, ..., T - 1}` (`t = 0` is always the first token). **`N - 1`** denotes the immediate frontier slot `x_{t-1}`. |
| **`T`** | Tokens | Sequence length | Number of evaluated or generated sequence positions. |
| **`N`** | Sequences | Corpus / cohort size | Number of sequences in a training pool or evaluation cohort. |
| **`d`** (`d_model`) | Dimensions | Residual bus width | Hidden vector width (`h_l(t) ∈ R^d`). Hardware coordinate width, never an information unit. |
| **`d_min`** / **`rec_d`** | Dimensions | `ceil(log_2(Σ\|C_t\| + 1))` | Binary hyperplane lower bound (`d_min`) and pre-flight cone-adaptive width call (`2 · d_min` rounded up to a multiple of `4`, floor `8`). |
| **`L`** (`n_layers`) | Blocks | `l ∈ {0, 1, ..., L}` | Sequential transformer hop budget (`l = 0` is the input embedding state before Block `1`). |
| **`H`** (`n_heads`) | Heads | Divides `d` (`d_k = d / H`) | Parallel attention heads per block; each head holds an independent conserved `1.0` context simplex over projection subspace width `d_k`. |
| **`d_mlp`** | Hidden units | Typically `2d`–`4d` | FFN intermediate width (count of rank-1 non-linear addends summed per block). |
| **`\|θ\|`** | Float count | Parameter footprint | Total trainable float parameters. Apparatus memory/compute footprint only. |

---

## 2. Floor-1 Output-Simplex & Carving-Stream Symbols (`nats`)

| Symbol | Unit & Range | Clean Anchor | Meaning |
|--------|--------------|--------------|---------|
| **`z_v`** | Logit (`nats`) | Shift-invariant (`z + c·1`) | Raw unembedding score for token `v` (`z_v = -E_v`; `P_θ(v \| c) ∝ exp(z_v / T)`). |
| **`P_D`** / **`P_rule`** / **`P_θ`** | Simplex (`Σ = 1`) | `InvalidMass = 0` on `P_D, P_rule` | `P_D`: empirical corpus distribution. `P_rule`: closed-form rule oracle on `V_live`. `P_θ`: model readout offer. |
| **`F`** (`Freedom`) | `nats` `[0, ln\|V_nom\|]` | `H(P_rule)` when clean | Output-simplex Shannon entropy `H(P_θ)`—spread of the probability offer regardless of legality. |
| **`ℓ`** (`surprise`) | `nats` `[0, ∞)` | `H(P_D)` floor | Step cross-entropy loss `-ln P_θ(y \| c)` on observed target `y`. |
| **`g`** (`gap`) | `nats` `(-∞, ln\|V_nom\|]` | **`0.0`** at calibrated floor | `F - ℓ` (readout spread minus target surprise). **`g > 0`**: offer wider than target surprise (early wall framing). **`g < 0`**: mass concentrated away from `y` (typical held-out over-tilt / memorization signature). |
| **`s²`** | `nats²` `[0, ∞)` | `≈ 0` at small init | Shift-invariant vocabulary logit variance `Var_{v ∈ V_nom}(z_v / T)`. At Step 0, `F_0 ≈ ln\|V_nom\| - s²/2`, `ℓ_0 ≈ ln\|V_nom\| + s²/2`, `g_0 ≈ -s²`. |
| **`H(P_D)`** / **`H(P_rule)`** | `nats` `[0, ln\|V_nom\|]` | Irreducible source floor | True conditional entropy of the empirical dataset (`H(P_D)`) or uniform legal rule (`mean(ln K(t))`). Full-distribution `E[ℓ] ≥ H(P_D)` (`D_KL ≥ 0`). |
| **`D_KL`** | `nats` `[0, ∞)` | **`0.0`** | Residual divergence `E[ℓ] - H(P_D) = D_KL(P_D ‖ P_θ)`. On uniform closed rules, decomposes identically into **`Wall_Leak + Surv_Tilt`**. |
| **`Wall_Leak`** | `nats` `[0, ∞)` | **`0.0`** (airtight walls) | `E[-ln(1 - m)]`: portion of `D_KL` caused by probability mass `m` escaping onto illegal tokens (`v ∉ V_live`). |
| **`Surv_Tilt`** | `nats` `[0, ∞)` | **`0.0`** (flat plateau) | Portion of `D_KL` caused by uneven probability tilt among valid tokens inside `V_live`. Lowering `Surv_Tilt` via LR decay reduces `ℓ` even if `Wall_Leak` worsens. |
| **`Elim_nom`** | `nats` `[0, ln\|V_nom\|]` | `HardElim` | `ln\|V_nom\| - F`: uncertainty removed relative to the full nominal alphabet (oracle-free). |
| **`Elim_live`** | `nats` `[-HardElim, ln K]` | **`0.0`** (carved-to-rule) | `ln\|V_live\| - F`: uncertainty removed relative to valid rule survivors. **`0.0`** = flat neutral plateau across `V_live`; **`< 0`** = illegal leakage; **`> 0`** = finite-coverage over-elimination pricing valid options out. Read jointly with `InvalidMass`. |
| **`HardElim`** | `nats` `[0, ln\|V_nom\|]` | `ln\|V_nom\| - ln K(t)` | Exact exclusion required by the rule (`Elim_nom - Elim_live = HardElim`), splitting into `HardElim_coarse + HardElim_fine`. |
| **`m`** (`InvalidMass`) | Probability `[0, 1]` | **`0.0`** | Total readout probability mass placed outside `V_live` (`CoarseInvalidMass` measures mass outside `V_coarse`). |
| **`Margin`** | `nats` `(-∞, +∞)` | `≫ 0` (steep wall) | `logsumexp(z_live / T) - logsumexp(z_invalid / T) = ln[(1 - m) / m]`: aggregate log-odds wall height. |
| **`N_eff`** | Pseudo-samples | `→ ∞` as `Elim_live → 0⁺` | `(K(t) - 1) / (2 · Elim_live(t))`: effective sample exposure implied by asymptotic multinomial over-elimination (`Elim_live > 0`). |
| **`S_fed`** / **`κ`** | `nats` / `step⁻¹` | Fuel & carving efficiency | Cumulative training surprise fed `S_fed = Σ ℓ_k` and cadence-normalized freedom carved per step per nat fed `κ = (F_{c-1} - F_c) / (Δt · ℓ̄)`. |
| **`P̂_fed(≤ t)`** | Simplex (`Σ = 1`) | Empirical fed stream | Actual conditional transition distribution delivered in batches through step `t` (order-dependent: `A → B ≠ B → A`). |

---

## 3. Floor-2 Folding Lenses & Tangent Pressure Symbols

| Symbol | Unit & Range | Clean Anchor | Meaning |
|--------|--------------|--------------|---------|
| **`w_{t,j}`** / **`H_attn`** | Simplex `[0, 1]` / `nats` | `Σ_{j=0}^t w_{t,j} = 1.0` | Horizontal causal attention weight from step `t` onto position `j ∈ {0, ..., t}`, and its Shannon concentration `H_attn = -Σ_{j=0}^t w_{t,j} ln w_{t,j}`. |
| **`sink_delim`** / **`content_share`** | Simplex share `[0, 1]` | Sum with history `= 1.0` | Attention budget parked on content-null `<BOS>` / turn-delimiter anchors vs. active prompt content tokens. |
| **`P_l(· \| c)`** | Simplex (`Σ = 1`) | `P_L = P_θ` at `l = L` | Intermediate state `h_l` projected through the final normalization and unembedding lens (`softmax(W_U Norm_f(h_l))`). |
| **`D_KL(P_l ‖ P_{l-1})`** | `nats` `[0, ∞)` | Active mid, settled at `L` | Per-hop distributional update across depth. Mid-layer collapse (`→ 0`) flags chute coasting; final-hop spike (`l = L`) flags collision panic. |
| **`Elim_coarse(l, t)`** / **`Elim_fine(l, t)`** | `nats` | Early coarse → deep fine | Depth-resolved coarse category exclusion vs. within-category fine history exclusion. |
| **`Δθ`** (`Σ_m Δθ_m`) | Parameter delta | `θ_post - θ_pre` | Single-step parameter update partitioned across disjoint branches `m ∈ {embedding, attention_qk, attention_vo, mlp, output}`. |
| **`δz`** / **`δz̃`** | Logit tangent (`nats`) | `mean_v(δz̃) = 0` | Exact first-order JVP logit kick `J_z(θ_pre) Δθ`, vocabulary-centered (`δz̃`) to strip softmax shift invariance. |
| **`Var(δz)`** / **`Share_m`** | `nats²` / fraction | `Σ_m Share_m = 1.0` | Step logit turbulence `mean(δz̃²)` and exact Kirchhoff branch covariance share `Cov(δz̃_m, δz̃) / Var(δz)` (`< 0` = branch opposing net kick). |
| **`TaylorErr`** | Relative L2 ratio | `< 0.1` linear tangent | `‖Δz̃_exact - δz̃‖_2 / ‖Δz̃_exact‖_2`: audits whether finite step size stayed inside local first-order geometry. |

---

## 4. Floor-3 Euclidean Shadows & Reference-Cone Symbols

| Symbol | Unit & Range | Clean Anchor | Meaning |
|--------|--------------|--------------|---------|
| **`‖h_l‖_2`** | L2 norm `[0, ∞)` | Topology-dependent | Pre-normalization residual magnitude. Erased going forward by `Norm_f`; sets `O(1 / ‖x‖_2)` backward gradient damping during carving and reflects `Pre-Norm` rail drop vs. `Post-Sublayer RMSNorm` collinear surge at inference. |
| **`cos(Δh_l, h_{l-1})`** | Cosine `[-1, +1]` | `≈ 0` orthogonal folding | Angle between block update `Δh_l = h_l - h_{l-1}` and incoming stream `h_{l-1}`. Sustained `> 0` across mid-layers flags collinear chute sliding. |
| **`FFN_PR / d_mlp`** | Fraction `(0, 1]` | Broad (`> 0.3`) | Normalized participation ratio of squared rank-1 FFN addend norms `e_m = a_m² ‖w_m‖_2²`. Collapse toward `1 / d_mlp` indicates single-spike domination. |
| **`Channel_PR`** / **`max_ch / rms`** | `[1, d]` / `[1, √d]` | `max_ch / rms ≈ 1.5–2.5` | Residual channel participation ratio and peak outlier ratio; elevated `max_ch / rms` flags a localized Regime-B magnitude damper channel. |
| **`d_eff`** / **`d - d_eff`** | Dimensions `[1, d]` | Small un-fenced slack | Post-carve `SVD` Shannon effective rank `exp(H(p_σ))` of centered activations, and remaining un-fenced orthogonal null-space dimensions `d - d_eff`. |
| **`same_class_cos` / `cross_class_cos`** | Cosine `[-1, +1]` | Cross `≈ -c_same / (S - 1)` | Angular packing of `S` coarse equivalence partitions in `token_emb` or `W_U` against regular `(S - 1)`-simplex geometry. |
| **`Cone_min`** (`S_out`, `S_narrow`) | Subset / `[0, 1]` / `nats` | `S_out → 0, S_narrow > 0` | **Bridge A (shared vocabulary):** `99%`-mass top-token cone of cramped reference twin `θ_min`; `S_out` = `P_full` mass outside `Cone_min`; `S_narrow` = matched-support entropy reduction inside `Cone_min`. |
| **`S_pos(t)` / `S_neg(t)`** | `nats/char` or `nats/word` | `S_pos - S_neg < 0` grounded | **Bridge B (cross-tokenizer):** UTF-8 character-overlap-attributed surprise from cramped positive domain cones (`Parallel`) vs. negative bluff/chute cones (`Series`), conserving total span `nats`. |
