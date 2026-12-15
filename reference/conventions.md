# Experimental & Accounting Conventions
> Binding counting, indexing, and split-hygiene rules across `mllabs` experiments
>
> Companion files: [`geometry-levels.md`](geometry-levels.md) · [`symbols.md`](symbols.md) · [`equations.md`](equations.md) · [`glossary.md`](glossary.md) · License: CC0-1.0

---

## 1. Units & Denominator Accounting

1. **Nats (`base e`) throughout:** All surprise, entropy, divergence, and log-odds margin gauges run in natural-logarithm **nats** (`-ln P`). Report `bits` only via explicit `/ ln 2` conversion (`Var(δz)` and `s²` scale by `(ln 2)²`).
2. **`|V_nom|` includes special tokens:** `<BOS>`, `<EOS>`, `<PAD>`, and any capture/delimiter tokens in the readout matrix are position-conditioned eliminations, not furniture. Omitting `k` special rows from an `M`-token task shifts every nominal `nat` gauge by `ln((M + k) / M)`.
3. **Never mix nominal and incremental elimination:** Nominal elimination (`ln|V_nom| - H(P_θ(· | X_<t))`) and incremental interior step elimination (`H(t - 1) - H(t)`) measure different baselines. State the convention per table and never average them into a single summary figure.

---

## 2. Zero-Based Indexing (`0 .. T - 1`)

All sequence, vocabulary, and tensor indices follow `0`-based array conventions (`0 .. N - 1`) so equations match code slices (`seq[0] .. seq[T - 1]`) with zero off-by-one translation:

1. **Token positions (`t ∈ {0, ..., T - 1}`):** **`t = 0` is always the first token of the sequence (`x_0`)**, independent of whether the experiment wraps sequences in `<BOS>` / `<EOS>` or runs bare content tokens:
   - Causal prefix conditioning slot `t`: `X_<t = (x_0, ..., x_{t-1})` (at `t = 0`, `X_<0` is empty or the prepended start-state vector).
   - Immediate frontier slot (`N - 1` shorthand): when predicting target `x_t` (`t ≥ 1`), the most recently realized token sits at `x_{t-1}`.
   - Causal attention sum at target slot `t`: `Σ_{j=0}^t w_{t,j} = 1.0`.
2. **State depth (`l ∈ {0, ..., L}`):** `h_0(t)` denotes the input embedding state entering the first block; `h_l(t)` (`l = 1 .. L`) denotes the residual stream exiting Block `l` (`0`-indexed module array `blocks[l - 1]` maps `h_{l-1} → h_l`), and `h_L(t)` feeds final normalization and `W_unembed`.

---

## 3. Coverage, Splits & Reproducibility Hygiene

1. **Input audit rule:** Never interpret output distributions on frozen `θ` without auditing or controlling source entropy `H(P_D)` (or closed-form `H(P_rule)`). Output probes without an audited input ledger are Rorschach blots.
2. **Explicit coverage regime (`complete` vs. `incomplete`):** Name the empirical entropy estimator explicitly in every run config—exact plug-in counts on exhaustively enumerated domains (`complete`) vs. finite-sample bias correction such as Miller–Madow on sampled subsets (`incomplete`). Never rely on silent `auto` coverage heuristics in published receipts.
3. **Prompt-root deduplication across splits:** Partition train, calibration, and evaluation cohorts by normalized prompt or entity root rather than row index so multiple sampled completions of the same query never straddle train and test splits.
4. **Decoupled RNG seeds:** Keep independent, logged seeds for parameter initialization (`model_seed`), dataset/holdout construction (`dataset_seed`), and batch delivery order (`stream_seed`) so variance along each axis can be varied or pinned independently.
