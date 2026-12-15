# Equations & Implemented Bench Identities
> Exact mathematical definitions for `mllabs` gauges across Floor 1 (`nats`), Floor 2 (folding lenses), and Floor 3 (Euclidean shadows)
>
> Companion files: [`conventions.md`](conventions.md) · [`geometry-levels.md`](geometry-levels.md) · [`symbols.md`](symbols.md) · [`glossary.md`](glossary.md) · [`mlpoking/foundation/notation.md`](https://github.com/cepunkt/mlpoking/blob/master/foundation/notation.md) · License: CC0-1.0

All logarithms use base `e` (**nats**). Convert `nat` quantities to `bits` by dividing by `ln 2 ≈ 0.69314718` (`Var(δz)` and `s²` scale by `(ln 2)²`).

---

## 1. Output Simplex, Elimination Ledger & Exact `D_KL` Split (Floor 1)

For readout logits `z ∈ R^{|V_nom|}` after causal prefix `c` at temperature `T > 0` (`T = 1` native scale):

```text
P_θ(v | c)        = exp(z_v / T) / Σ_{u ∈ V_nom} exp(z_u / T)        (Σ_{v ∈ V_nom} P_θ(v | c) = 1.0)
Freedom F(c)      = H(P_θ(· | c)) = -Σ_{v ∈ V_nom} P_θ(v | c) ln P_θ(v | c)
Elim_nom(c)       = ln|V_nom| - F(c)
Elim_live(c)      = ln|V_live(c)| - F(c)                              (ideal = 0.0 when m(c) = 0)
HardElim(c)       = ln|V_nom| - ln|V_live(c)| = HardElim_coarse(c) + HardElim_fine(c)
HardElim_coarse   = ln|V_nom| - ln|V_coarse(c)|
HardElim_fine     = ln|V_coarse(c)| - ln|V_live(c)|
Offset Identity   : Elim_live(c) - Elim_nom(c) = -HardElim(c)

InvalidMass m(c)  = Σ_{v ∉ V_live(c)} P_θ(v | c)
CoarseInvalidMass = Σ_{v ∉ V_coarse(c)} P_θ(v | c)
```

Exact entropy validity partition (`H_b(m) = -[m ln m + (1 - m) ln(1 - m)]`, `0` at `m ∈ {0, 1}`):

```text
H(P_θ) = H_b(m) + (1 - m) · H(P_θ | V_live) + m · H(P_θ | V_invalid)
```

Exact residual `D_KL` decomposition on uniform closed-rule tasks (`P_D(· | c) = Uniform(V_live(c))`, `q_θ(v | c) = P_θ(v | c) / (1 - m(c))` for `v ∈ V_live(c)`):

```text
E[ℓ] - H(P_D) = D_KL(P_D ‖ P_θ) = Wall_Leak + Surv_Tilt

Wall_Leak     = E_c[ -ln(1 - m(c)) ]                                  (≥ 0; 0 iff m(c) = 0 everywhere)
Surv_Tilt     = E_c[ D_KL(Uniform(V_live(c)) ‖ q_θ(· | c)) ]          (≥ 0; 0 iff q_θ is flat on V_live)
```

Aggregate log-odds wall margin (`0 < |V_live(c)| < |V_nom|`) and finite-coverage effective sample count (`K(t) = |V_live| > 1`, `Elim_live(t) > 0`):

```text
Margin(c) = logsumexp_{v ∈ V_live(c)}(z_v / T) - logsumexp_{u ∉ V_live(c)}(z_u / T) = ln[ (1 - m(c)) / m(c) ]
N_eff(t)  = (K(t) - 1) / (2 · Elim_live(t))
```

---

## 2. Open-Alphabet Carving Ledger & Three-Invariant Self-Test (Floor 1)

Evaluated with zero closed-rule oracle access:

```text
F_k = H(P_θ(· | c_k))                    (output-simplex freedom, nats)
ℓ_k = -ln P_θ(y_k | c_k)                 (observed target surprise, nats)
g_k = F_k - ℓ_k                          (simplex gap; 0.0 at calibrated floor)
s²  = mean_k[ Var_{v ∈ V_nom}(z_{k,v} / T) ]
```

Step-0 small-variance (`s² ≪ 1`) second-order Taylor anchors around uniform `ln|V_nom|`:

```text
F_0 ≈ ln|V_nom| - s² / 2,      ℓ_0 ≈ ln|V_nom| + s² / 2,      g_0 ≈ -s²
```

Cumulative stream totals and cadence-normalized carving efficiency across `Δt` optimizer steps with mean batch surprise `ℓ̄`:

```text
S_fed = Σ_{steps} Σ_{batch_tokens} ℓ_k,      W_cum = Σ_{steps} Σ_{batch_tokens} F_k,      G_cum = W_cum - S_fed
κ(c)  = (F_{c-1} - F_c) / (Δt · ℓ̄)
```

**Three-Invariant Gauge Self-Test:**
1. *Capacity bound:* `max_k F_k ≤ ln|V_nom| + 10⁻⁶`
2. *Exact identity closure:* `|(ℓ_0 - ℓ_t) - [(F_0 - F_t) + (g_t - g_0)]| ≤ 10⁻⁵`
3. *Shannon Gibbs floor* (on `N` evaluated sequences with known `H(P_D)`): `ℓ_t ≥ H(P_D) - (3 / √N + 10⁻⁴)`

---

## 3. First-Order Step Pressure & Kirchhoff Branch Shares (Floor 2)

For single-step parameter delta `Δθ = θ_post - θ_pre = Σ_m Δθ_m` partitioned across disjoint parameter groups `m ∈ {embedding, attention_qk, attention_vo, mlp, output}`:

```text
δz        = J_z(θ_pre) · Δθ                           (exact forward-mode JVP at θ_pre)
δz_m      = J_z(θ_pre) · Δθ_m                         (Σ_m δz_m = δz identically by linearity)
δz̃        = δz - mean_{v ∈ V_nom}(δz)                 (centered to remove z + c·1 shift mode)

Var(δz)   = mean_{n, t, v}[ (δz̃_{n,t,v})² ]           (total logit-space step pressure, nats²)
Cov_m     = mean_{n, t, v}[ δz̃_{m,n,t,v} · δz̃_{n,t,v} ]
Share_m   = Cov_m / Var(δz)                           (Σ_m Share_m = 1.0 identically)

Δz̃_exact  = [ z(θ_post) - z(θ_pre) ]_centered
TaylorErr = ‖Δz̃_exact - δz̃‖_2 / ‖Δz̃_exact‖_2          (first-order tangent validity check)
```

---

## 4. Attention Simplex, Layerwise Readout Lens & Norm-Topology Envelope (Floors 2 → 1 & 3)

Horizontal input attention simplex at block `l`, head `h`, step `t`:

```text
Σ_{j=0}^t w_{l,h,t,j} = 1.0,        H_attn(l, h, t) = -Σ_{j=0}^t w_{l,h,t,j} ln w_{l,h,t,j}
content_share(l, h, t) = 1.0 - sink_bos(l, h, t) - sink_turn(l, h, t) - self_ans_share(l, h, t)
```

Vertical layerwise readout projection (`P_l(· | c) = softmax(W_U Norm_f(h_l))`, applying `tanh(z / cap) · cap` when final logit softcapping is present):

```text
D_KL(P_l ‖ P_{l-1}) = Σ_{v ∈ V_nom} P_l(v) ln[ P_l(v) / P_{l-1}(v) ]
cos_step(l, t)      = (Δh_l(t) · h_{l-1}(t)) / (‖Δh_l(t)‖_2 · ‖h_{l-1}(t)‖_2),     Δh_l = h_l - h_{l-1}
```

Zero-parameter Two-Wing trajectory envelope (`¬Coast ∧ ¬Panic`) calibrated from three unlabeled reference medians `(ref_L2, ref_mid, ref_fin)` with norm-topology sign selection:

```text
norm_scale(t) = ref_L2 / ‖h_L(t)‖_2          (pure Pre-Norm: off-rail alignment drop)
              = ‖h_L(t)‖_2 / ref_L2          (Post-Sublayer RMSNorm: collinear chute surge)

coast_wing(t) = √( ref_mid / max(D_KL,mid(t), ε · ref_mid) ) · norm_scale(t)
panic_wing(t) = √( D_KL,fin(t) / ref_fin ) · norm_scale(t) · (1 + λ_sink · sink_delim(t))
two_wing(t)   = max( coast_wing(t), panic_wing(t) )
```

---

## 5. Dampers, Effective Rank, Cone Sizing & Nozzle Packing (Floor 3)

FFN rank-1 addend participation (`a ∈ R^{d_mlp}`, `w_m = W_down[:, m]`) and pre-normalization residual damper concentration (`x ∈ R^d`):

```text
e_m        = a_m² · ‖w_m‖_2²,         FFN_PR     = (Σ_{m=0}^{d_mlp-1} e_m)² / Σ_{m=0}^{d_mlp-1} e_m²
Channel_PR = (Σ_{j=0}^{d-1} x_j²)² / Σ_{j=0}^{d-1} x_j⁴,   max_ch / rms = max_j |x_j| / √((1 / d) Σ_{j=0}^{d-1} x_j²)
```

`SVD` Shannon effective rank on centered `[N · T, d]` activations with singular values `σ_i > 10⁻¹²` and pre-flight cone-adaptive width:

```text
p_i            = σ_i / Σ_j σ_j
d_eff          = exp( -Σ_i p_i ln p_i ),             un_fenced_dims = max(0, d - d_eff)
d_min          = max(2, ceil(log_2(max(2, Σ_t |C_t| + 1)))),   rec_d = max(8, 4 · ceil((2 · d_min) / 4))
```

Regular `(S - 1)`-simplex angular packing across `S` mutually exclusive coarse clusters `G_0 .. G_{S-1}` with mean within-cluster cosine `c_same`:

```text
centroid_simplex_cos = -1 / (S - 1),                 expected_cross_cos ≈ -c_same / (S - 1)
```

---

## 6. Reference-Cone Differentials (`Bridge A` & `Bridge B`) (Floor 1)

**Bridge A — Shared-Vocabulary Freedom Cone** (`θ_full` vs. cramped `θ_min` sharing `V_nom`, coverage `p_cov = 0.99`):

```text
Cone_min(c) = minimal top-probability subset of P_min(· | c) with Σ_{v ∈ Cone_min} P_min(v | c) ≥ p_cov
S_out(c)    = Σ_{v ∉ Cone_min(c)} P_full(v | c)                                     (cone departure ∈ [0, 1])
S_narrow(c) = H(P_min(· | c) | Cone_min(c)) - H(P_full(· | c) | Cone_min(c))        (matched-support narrowing, nats)
```

**Bridge B — Cross-Tokenizer UTF-8 Span `Nat` Attribution** (reference cone tokenization `m = 0 .. M - 1` with UTF-8 character spans `[a_m, b_m)` and token surprises `ℓ_m = -ln P_cone(y_m | ctx_<m)` projected onto plant tokens `t = 0 .. T - 1` with UTF-8 spans `[u_t, v_t)`):

```text
overlap(m, t)   = max(0, min(b_m, v_t) - max(a_m, u_t))
S_cone_tok(t)   = Σ_{m=0}^{M-1} ℓ_m · [ overlap(m, t) / Σ_{t'=0}^{T-1} overlap(m, t') ]   (nearest-midpoint fallback if Σ overlap = 0)
Conservation    : Σ_{t=0}^{T-1} S_cone_tok(t) = Σ_{m=0}^{M-1} ℓ_m                         (exact total-nats invariance)
S_cone_char(t)  = S_cone_tok(t) / max(1, v_t - u_t)                                       (density in nats / UTF-8 char)
```
