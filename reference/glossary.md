# Bench Glossary & Reading Discipline
> Operational definitions, measurement regimes, and reading rules for `mllabs` experiments
>
> Companion files: [`conventions.md`](conventions.md) · [`geometry-levels.md`](geometry-levels.md) · [`symbols.md`](symbols.md) · [`equations.md`](equations.md) · [`mlpoking/foundation/glossary.md`](https://github.com/cepunkt/mlpoking/blob/master/foundation/glossary.md) · License: CC0-1.0

---

## 1. Distributions, Rule Sets & Exclusion Mechanics

| Term | Definition |
|------|------------|
| **Shannon Family** | Distributions defined by closed-form task rules (`P_rule`) or empirical corpus counts (`P_D`). Support on closed-rule tasks is strictly legal (`InvalidMass = 0`). |
| **Boltzmann Family** | Model readout distributions computed from unembedding logit energies (`P_θ(v \| c) ∝ exp(z_v / T)`). Because `softmax` sums to `1.0` across all `\|V_nom\|` tokens with zero internal `null` state (*ansurance*), `P_θ` can place mass outside the legal set (`InvalidMass > 0`). |
| **Via Negativa (`RIGHT ≈ ¬WRONG`)** | Raise-only carving under Noether zero-sum logit gradients (`Σ_{v ∈ V_nom} ∂ℓ/∂z_v = 0`). Structure is stored on exclusion walls against rule violations; unopposed valid survivors cancel into a flat plateau. |
| **Bench Rig** | Deterministic closed-rule universe defining nominal alphabet `V_nom`, coarse category set `V_coarse(c)`, exact valid survivor set `V_live(c)`, and closed-form rule entropy `H(P_rule)` so mechanism claims face an exact `nat` null hypothesis without unaudited corpus noise. |
| **Live Fed Stream (`P̂_fed(≤ t)`)** | Empirical conditional transition distribution actually delivered in batches up to optimizer step `t`, distinct from the static dataset histogram `P_D`. Because each step updates at `θ(t - 1)`, curriculum delivery order is non-commutative (`A → B ≠ B → A`). |
| **Survivor Cone (`C_t`) & `rec_d`** | One distinct valid continuation subset `V_live(c) ⊆ V_nom` reachable at position `t`. Total distinct cones `Σ_t \|C_t\|` sets the linear hyperplane separation floor `d_min = ceil(log_2(Σ_t \|C_t\| + 1))` and pre-flight cone-adaptive width `rec_d`, replacing parameter-to-token ratio heuristics. |
| **Un-Fenced Orthogonal Slack (`d - d_eff`)** | Residual dimensions carrying negligible post-carve singular-value variance (`d - exp(H(p_σ))`). Excess un-fenced width leaves orthogonal null-space directions unconstrained where perturbations drift and `k = 1` singletons lodge; starving `d - d_eff → 0` actively prices out low-frequency singletons. |
| **Wall Leakage vs. Survivor Tilt** | Exact decomposition `D_KL(P_D ‖ P_θ) = Wall_Leak + Surv_Tilt` on uniform closed rules. **Wall Leakage** measures probability mass escaping onto illegal tokens (`v ∉ V_live`); **Survivor Tilt** measures uneven probability jitter among valid tokens inside `V_live`. |
| **Two-Stage Failure Shedding** | Under width or hop bottlenecks, fine multi-lag history exclusions shed first (e.g., valid-category repeats rise while coarse category walls hold near `95%–99%`); coarse category walls buckle only when ambient capacity drops below coarse cone separation. |
| **Variance Regimes (`A / B / C`)** | **Regime A (Dense Clean):** repeated confirmations cancel survivor tilt (`Elim_live → 0`) while violations build steep walls. **Regime B (Dense Irreducible):** high-entropy or singleton slots (`K(x) ≈ \|x\|`) fire perpetual cancelling gradients. **Regime C (Thin Sparse):** finite sample coverage over-eliminates unseen valid tails (`Elim_live > 0`). |
| **Residual Norm Damper** | Localized inflation of pre-normalization residual norm `‖h_l‖_2` on Regime-B irreducible-entropy slots. Erased going forward by `LayerNorm` / `RMSNorm`, `‖h_l‖_2` scales the backward normalization Jacobian as `O(1 / ‖x‖_2)` to damp persistent zero-mean gradient shocks. |
| **Structured Tail Collapse & Directed Repricing** | Under nested grammars (`V_slop ⊂ V_human ⊂ V_nom`), narrow synthetic center confirmations (`V_slop`) outvote dispersed tail variety (`V_human`) on shared prefixes (`1 + [α / (1 - α)] K`). Late center-heavy post-training induces `Elim_live > 0` at early forks—tipping free rollouts onto `V_slop` while leaving `d_eff` intact (**directed repricing, not weight erasure**). |

---

## 2. Trajectory Regimes, Reference Cones & Measurement Modes

| Term | Definition |
|------|------------|
| **Oracle-Closed vs. Oracle-Free Mode** | **Oracle-Closed:** Closed-rule bench runs querying `V_live(c)` for exact `Elim_live`, `InvalidMass`, and `Wall_Leak + Surv_Tilt`. **Oracle-Free:** Open-wire runs using zero rule-set labels—relying strictly on `(F, ℓ, g)`, step tangent pressure `δz`, layerwise readout lenses, and reference-cone differentials. |
| **Carving Regulator vs. Inference Vortex** | During carving, `GAA` closes a complete Wiener–Ashby loop (`1_{v=y}` out-of-band comparator → optimizer filter → `Δθ` weight actuator). Freezing `Δθ = 0` at inference amputates the actuator and feeds discrete sampler stamps back into `N - 1`, turning un-gated multi-step generation into a self-feeding open vortex. |
| **Two-Wing Trajectory Envelope (`¬Coast ∧ ¬Panic`)** | Grounded multi-hop recall executes active orthogonal mid-layer constraint folding (`cos(Δh_l, h_{l-1}) ≈ 0`, non-trivial mid-depth `D_KL(P_l ‖ P_{l-1})`) and settles prior to readout (`D_KL(P_L ‖ P_{L-1}) → 0`). Ungrounded walks fail on one of two wings: **Mode A (Chute Coast)** slides collinearly down a post-training template at `H(P_L) → 0` (`D_KL,mid ≪ ref_mid`); **Mode B (Collision Panic)** lurches unresolved at the final readout hops (`D_KL,fin ≫ ref_fin`) while shedding horizontal `1.0`-simplex mass onto delimiter sinks. |
| **Cramped Cones as Low-Pass Filters** | Restricting throat capacity (`d_coarse ≤ d_min < d_fine` or low-rank `r`, `d - d_eff → 0`) acts as a **structural low-pass filter**: coherent low-Kolmogorov domain rules confirmed repeatedly across batches pass cleanly through the narrow subspace, whereas uncorrelated noise, rare `k = 1..3` specialist tails, and `K(x) ≈ \|x\|` singletons lack orthogonal slack and are attenuated/evicted. |
| **Bridge A vs. Bridge B Reference Cones** | **Bridge A (Shared Vocabulary):** Compares primary plant `θ_full` against a cramped reference twin `θ_min` over an identical `V_nom` simplex via `99%`-mass `Cone_min` departure `S_out` and narrowing `S_narrow`. **Bridge B (Cross-Tokenizer UTF-8):** Attributes a cramped reference cone's token surprises `ℓ_m` proportionally across UTF-8 character overlaps onto any target plant's spans with exact total-`nats` conservation—decoupling monitor cones from plant tokenizers and weights. |
| **Parallel vs. Series Reference Cones** | **Parallel Cones (`Positive`):** Cramped low-pass adapters carved on external real-world domain slices (passing shared domain rules while filtering additive noise and evicting `k = 1` singletons). **Series Cones (`Negative`):** Cramped low-pass adapters carved directly on raw output traces emitted by the target plant itself—attenuating rare factual recalls while passing the plant's high-frequency SFT bluff chutes and evasion templates with zero hallucination labels. |
| **`0`-Vocabulary Bidirectional Path Reader** | Compact bidirectional encoder operating over completed depth-normalized (`s ∈ [0, 1]`) trajectory and reference-cone telemetry (`A ↔ B`) with **zero word embeddings**—lifting the autoregressive `-∞` causal blindfold without introducing `CVE-2017-LLM` lexical topic overfitting. |

---

## 3. Bench Reading Discipline

1. **Ideal `Elim_live` is `0.0`, never a maximum.** On an airtight survivor cone (`InvalidMass = 0`), `Elim_live = 0.0` marks flat neutral coverage across all valid continuations; `Elim_live > 0` marks finite-sample over-elimination pricing valid options out; `Elim_live < 0` marks illegal leakage.
2. **Read `(Elim_live, InvalidMass)` jointly.** When `InvalidMass > 0`, a narrow tilted spike inside `V_live` plus leakage outside `V_live` can cancel numerically into `Elim_live ≥ 0`. Never certify wall integrity from `Elim_live` alone—verify `(Elim_live → 0, InvalidMass → 0)` as a pair.
3. **Scalar cross-entropy `ℓ` does not rank wall integrity.** Annealing learning rates flattens `Surv_Tilt` and lowers `ℓ` (and total `D_KL`) even when `Wall_Leak` and open-loop rollout illegality worsen. Separate boundary enforcement (`Wall_Leak`, `InvalidMass`, or `S_out`) from within-cone survivor flatness.
4. **Unprompted rollout `Pass@1` does not certify tail preservation.** Collapsing onto a narrow subset `V_slop ⊂ V_human` lowers scalar loss and raises free-rollout validity while repricing valid held-out forks shut (`Elim_live > 0`). Audit conditioned held-out `(Elim_live, InvalidMass)` alongside rollout subclass diversity.
5. **Keep the three geometry floors distinct and exploit ports closed.** Report Floor-1 simplex `nats`, Floor-2 folding/tangent shares, and Floor-3 Euclidean substrate shadows on their respective floors (see [`geometry-levels.md`](geometry-levels.md))—never rebranding exclusion walls, survivor cones, or backward norm dampers as "confidence," "reasoning," or "hallucination neurons."
