# mllabs — Public Bench Experiments on Autoregressive Mechanism
> Companion to [`mlpoking`](https://github.com/cepunkt/mlpoking): where the mechanism prose gets receipts.
>
> Established: 2026-12-02 · Status: active · License: CC0-1.0

---

## What This Repo Is

Deterministic bench experiments probing how statistical sequence machines
actually behave, published with **pre-registered predictions and committed
receipts**. Each lab folder is a self-contained record: question, predictions,
method, results, and verdict — readable standalone, no context required.

The epistemic order is enforced by structure:

```text
Mechanism  >  Observation  >  Prediction  >  Speculation
```

Predictions are committed **before** their receipts. The git history is the
notary: anyone can verify with `git log` that the predictions section of a lab
README predates the run outputs it is judged against. Retro-fitting is left to
the rest of the field.

## Layout

```text
labs/
└── YYYY-MM-DD-<slug>/       # one folder = one experiment = the whole story
    ├── README.md            # question, pre-registered predictions, kill conditions,
    │                        #   method, receipts summary, report, caveats
    ├── code/                # the rig and gauges, as close to as-run as possible
    └── receipts/            # committed run outputs: JSON, seeds, config hashes
```

Rules of the house:

1. **Predictions above receipts.** The README's pre-registered section lands
   first; every prediction names its own kill condition.
2. **Wrong counts as data.** A falsified prediction stays in the README,
   marked as inverted. Unfavorable results are content, not shame.
3. **Receipts are committed, not promised.** Seeds, config snapshots, and
   outputs ship as-is. Bench-grade code is labeled bench-grade; no
   regeneration theater.
4. **Public mechanisms only.** Experiments reference the published baseline
   (`mlpoking`); private bench hypotheses stay out.

## Reference Shelf

Shared mathematical spaces, symbols, and gauge definitions across all bench folders:

- **[`reference/conventions.md`](reference/conventions.md)** — Binding bench accounting and indexing rules: `nats` throughout, `|V_nom|` includes specials, `0`-based token positions (`t = 0` is always the first token regardless of `<BOS>`/`<EOS>`), explicit coverage regimes, and prompt-root split deduplication.
- **[`reference/geometry-levels.md`](reference/geometry-levels.md)** — The three mathematical floors (Intrinsic Simplex `nats`, Non-Linear Folding & Tangent Lenses, Euclidean Observer Shadows) and which floor each experimental gauge actually reads.
- **[`reference/symbols.md`](reference/symbols.md)** — Bench symbol, unit, and clean-anchor lookup across Floor 1 (`nats`), Floor 2 (folding & tangent pressure), and Floor 3 (Euclidean shadows & reference cones).
- **[`reference/equations.md`](reference/equations.md)** — Exact implemented identities: closed-rule `D_KL = Wall_Leak + Surv_Tilt`, open-alphabet `(F, ℓ, g)` + 3-invariant self-test, first-order Kirchhoff branch shares, Two-Wing norm-topology envelope, and `Bridge A` / `Bridge B` cone differentials.
- **[`reference/glossary.md`](reference/glossary.md)** — Operational bench glossary (Shannon vs. Boltzmann families, variance regimes, Parallel vs. Series reference cones, Two-Wing envelope) and the five bench reading rules.

## The Labs

| Lab | Date | Question | Verdict |
|-----|------|----------|---------|
| [`2026-12-02-dose-portability`](labs/2026-12-02-dose-portability/) | 2026-12-02 | Are activation-push doses calibrated in one context transferable to others — and does one local measurement beat the Euclidean hammer? | Both predictions held: foreign doses misfire unpredictably; one local backward wins decisively |

---

*Hypotheses non fingo.*
