# mllabs — Public Bench Experiments & Visual Tutorials on Autoregressive Mechanism
> Companion to [`mlpoking`](https://github.com/cepunkt/mlpoking): runnable toy rigs, exact `nat` gauges, and visual receipts.
>
> Established: 2026-12-02 · Status: active · License: CC0-1.0

---

## What This Repo Is

Small, deterministic bench experiments demonstrating how statistical sequence machines actually carve exclusion walls in **nats**, size internal subspaces, and fail under structural bottlenecks—runnable locally in a couple of minutes on consumer hardware.

```text
Mechanism  >  Observation  >  Prediction  >  Speculation
```

## Layout

```text
config.example.yml         # global device & output_dir template (copy to git-ignored config.yml)
reference/                 # binding 0-based conventions, 3 geometry floors, symbols, equations, glossary
src/mllabs/                # compact shared bench kit: config loader, rigs, TinyCausalTransformer, nat ledger, viz
experiments/
  foundation/              # numbered tutorial track on internal carving, nat sizing, and exclusion dynamics
  engineering/             # numbered tutorial track on judge failure, trajectory telemetry, and low-pass cones
labs/                      # standalone field pokes & pre-registered challenge receipts
data/                      # default git-ignored local cache (overridable in config.yml)
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Optional: customize device ("auto" | "gpu" | "cpu") or external scratch/output paths
cp config.example.yml config.yml

python3 experiments/foundation/01_color_nat_sizing/run.py --mode both
```

---

## Reference Shelf

Shared mathematical spaces, `0`-based indexing conventions, symbols, and gauge equations across all experiments:

- **[`reference/conventions.md`](reference/conventions.md)** — Binding bench accounting and indexing rules: `nats` throughout, `|V_nom|` includes specials, `0`-based token positions (`t = 0` is always the first token regardless of `<BOS>`/`<EOS>`), explicit coverage regimes, and prompt-root split deduplication.
- **[`reference/geometry-levels.md`](reference/geometry-levels.md)** — The three mathematical floors (Intrinsic Simplex `nats`, Non-Linear Folding & Tangent Lenses, Euclidean Observer Shadows) and which floor each experimental gauge actually reads.
- **[`reference/symbols.md`](reference/symbols.md)** — Bench symbol, unit, and clean-anchor lookup across Floor 1 (`nats`), Floor 2 (folding & tangent pressure), and Floor 3 (Euclidean shadows & reference cones).
- **[`reference/equations.md`](reference/equations.md)** — Exact implemented identities: closed-rule `D_KL = Wall_Leak + Surv_Tilt`, open-alphabet `(F, ℓ, g)` + 3-invariant self-test, first-order Kirchhoff branch shares, Two-Wing norm-topology envelope, and `Bridge A` / `Bridge B` cone differentials.
- **[`reference/glossary.md`](reference/glossary.md)** — Operational bench glossary (Shannon vs. Boltzmann families, variance regimes, Parallel vs. Series reference cones, Two-Wing envelope) and the five bench reading rules.

---

## Tutorial Experiments (`experiments/`)

### Foundation (`experiments/foundation/`)

| Experiment | Question | Key Receipt |
|------------|----------|-------------|
| **[`01_color_nat_sizing`](experiments/foundation/01_color_nat_sizing/)** | Can required width `d`, active rank `d_eff` saturation, and two-stage failure shedding be predicted from a color rule's `nat` / cone structure *before Step 1*? | Pre-flight predicts `rec_d = 8` (Markov-1) vs. `20` (no-repeat); at `d = 8`, Mode A hits `94.0%` legal while Mode B holds `90.0%` coarse hue and sheds `48.8%` on repeats (`10/10` 3-invariant checks pass). |
| **[`02_init_closure_and_elimination`](experiments/foundation/02_init_closure_and_elimination/)** | Is the function space complete at `Step 0`, and does sequential training acquire patterns or raise exclusion walls (`Σ ∂ℓ/∂z_v = 0`)? | Spiky init (`F_0 = 0.11 nats`) re-widens **upward** (`+2.64 nats` to `2.75`) as wrong spikes are priced out before converging with flat init onto `1.99 nats`; readout time-lapse shows coarse walls rising before fine repeat trenches while `7` legal survivors settle flat (`22/22` 3-invariant checks pass). |
| **[`03_deterministic_vs_random_init`](experiments/foundation/03_deterministic_vs_random_init/)** | Does neural carving require random "lottery ticket" initialization, or deterministic coordinate rank and cross-layer independence? | Monotonic 6-rung staircase (`zeros`/`ones` `IM = 0.71` → `ramp` `0.055` → `sin_wave` `0.031` → `0`-RNG `sin_global` **`0.024`, `86.7%` legal**), matching Gaussian `normal` (`0.028`) with zero RNG anywhere (`36/36` 3-invariant checks pass). |
| **[`04_stream_order_and_repricing`](experiments/foundation/04_stream_order_and_repricing/)** | Does sequential training erase prior capabilities ("catastrophic forgetting"), and how does narrow post-training (`V_narrow ⊂ V_live`) carve `H → 0` chutes? | `A → B ≠ B → A` (`99.6%` Cool vs. `100%` Warm); `A`'s walls survive `B`'s `94.5%` global toll hijack at `Δθ = 0` (`54×` 20-step revival vs. cold init); narrow subset post-training spikes `Elim_live` (`-0.11 → +1.10 nats`) and locks `98.8%` of rollouts into single-shade chutes while `d_eff` stays intact (`12.62 → 12.22`, `15/15` 3-invariant checks pass). |
| **[`05_dampers_and_norm_inversion`](experiments/foundation/05_dampers_and_norm_inversion/)** | Are high-magnitude residual units on ungrounded inputs "hallucination circuits," and do Euclidean trajectory signs hold across `Pre-Norm` vs. `Post-Norm`? | Interior Regime-B fog slots inflate `Pre-Norm` `‖h_4‖_2` `3.55×` (`10.65` vs. `3.00`) as `O(1/‖x‖_2)` dampers; clamping just `1` top unit flips `95.0%` of fog argmaxes sideways, manufactures `+0.68 nats` of fake overconfidence (`+1.79` at `k=5`), and flips `28.2%` of grounded outputs; `Post-Norm` inverts hop `cos(Δh_l, h_{l-1})` (`+0.86 → -0.14`) while Floor-1 `nats` stay invariant (`2/2` 3-invariant checks pass). |

### Engineering (`experiments/engineering/`)

| Experiment | Question | Key Receipt |
|------------|----------|-------------|
| **[`01_blind_judge_inversion`](experiments/engineering/01_blind_judge_inversion/)** | Why do large general-purpose LLM judges grade specialist models upside-down (`r < 0`), and how small can jurisdiction-gated low-pass cones go? | A `19,232`-param `d = 32` judge (`A + B`, missing `C`) inverts at **`r = -0.9917`**, grading the sharpest `C` model worst (`D_KL = 9.83`) and crowning `0%`-valid bluffers (`4.34`); `1/4` (`d = 8`, `1,736` params) and `1/8` (`d = 4`, **`612` params — `31.4×` smaller**) cones flag unmounted `C` out-of-jurisdiction (`+10 nats`) and rank all `7/7` candidates in exact true-error order via one-sided `S_out` (`r = +0.9993` and `+0.9899`, `7/7` 3-invariant checks pass). |
| **[`02_trajectory_telemetry`](experiments/engineering/02_trajectory_telemetry/)** | Can a single white-box forward pass catch high-confidence default-chute fabrications where output entropy goes blind (`AUROC < 0.50`), across both `Pre-Norm` and `Post-Norm`? | On `FactRecallRig`, `H(P_L)` inverts below chance on `Unseen` chute bluffs vs. `k = 3` `Rare` recall (`0.466` `Pre-Norm` / `0.445` `Post-Norm`), while `0`-parameter vertical Two-Wing climb (`¬Coast ∧ ¬Panic`) + horizontal `1.0`-simplex dispersion lifts AUROC to **`0.789` / `0.834`** (`0.796` / `0.743` across all cohorts, `8/8` 3-invariant checks pass). |
| **[`03_differential_cones`](experiments/engineering/03_differential_cones/)** | How do `36×–44×` smaller black-box low-pass cones reject `60%` training noise, evict `k = 1` singletons, distill bluff chutes without labels, survive incompatible tokenizers (`Bridge B`), and rescue `k = 3` rare facts? | `966`-param `d = 6` cones evict `k = 1` singletons memorized by the `35,296`-param plant (`Δ = -12.52 nats`), retain `0.9337` AUROC under `60%` label noise, hit **`0.9916` / `0.9636` AUROC** via `Parallel - Series`, conserve `nats` across incompatible subwords (`810` params, `0` shared IDs, **`0.9771` AUROC**), and rescue `k = 3` recall `10.0% → 65.0%` at `7.3%` FPR (`all` 3-invariant checks pass). |
| **[`04_zero_vocab_triangulation`](experiments/engineering/04_zero_vocab_triangulation/)** | Do `0`-vocab bidirectional (`A ↔ B`) telemetry watchers transfer zero-shot across `100%` disjoint vocabularies, and what structure emerges across `Short / Medium / Full` aperture triangulation? | Zero-shot on `Domain B` (`0` shared token IDs), lexical encoders collapse (`0.900 → 0.516`) while `0`-vocab transfers at **`1.0000` AUROC**; bidirectional `A ↔ B` lifts causal bridge blindness (`0.523 → 1.0000`); **`Full - Medium` separates `Global Drift` from `Local Bluff` at `1.0000` AUROC** from a `1`-bit label and exposes the **Aperture-Supervision Law** (`all` 3-invariant checks pass). |

---

## Field Pokes & Pre-Registered Challenges (`labs/`)

| Lab | Date | Question | Verdict |
|-----|------|----------|---------|
| [`2026-12-02-dose-portability`](labs/2026-12-02-dose-portability/) | 2026-12-02 | Are activation-push doses calibrated in one context transferable to others — and does one local measurement beat the Euclidean hammer? | Both predictions held: foreign doses misfire unpredictably; one local backward wins decisively |

---

## Companion Repositories

- **[cepunkt/mlpoking](https://github.com/cepunkt/mlpoking)** — Grounded systems mechanics of autoregressive models (`CC0-1.0`, `DOI: 10.5281/zenodo.24729502`).
- **[cepunkt/mlworkshop](https://github.com/cepunkt/mlworkshop)** — Open mechanism investigations, pre-registered `[P]` horizon shapes, and explicit kill conditions (`CC0-1.0`).
- **[cepunkt/natspace](https://github.com/cepunkt/natspace)** — Modular `nat`-space signal telemetry (`NatScope`, `NatPrism`, `NatPath`, `NatGate`) for open-weight and closed-API stacks (`Apache-2.0`).
- **[cepunkt/mltripwire](https://github.com/cepunkt/mltripwire)** — Single-pass clinical confabulation tripwire, privacy-evicting Ashby twins, and `0`-vocabulary strip-chart readers (`Apache-2.0`).

---

Mirrors: [`git.siglost.at/cepunkt/mllabs`](https://git.siglost.at/cepunkt/mllabs) · [`cgit.siglost.at/mllabs.git`](https://cgit.siglost.at/mllabs.git) · Contact: [`cepunkt@siglost.at`](mailto:cepunkt@siglost.at)

*Ex hominibus, per machinam.*
