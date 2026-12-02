# Lab: Dose Portability — Activation Pushes and the Euclidean Hammer
> Registered: 2026-12-02 · Status: complete (PoC rig) · Registrant: cepunkt & crew
>
> Question: is a calibrated activation push ("lesson") transferable across contexts — and can one local measurement replace the foreign dose?

---

## 1. Background

Test-time steering methods that add a fixed vector `ε·d̂` to a hidden state —
probe-gated "lessons" at a chosen layer, as popular across the
activation-steering / test-time-training genre — implicitly assume
that a dose calibrated on one distribution acts comparably on others. Network
mechanics predicts the opposite: a transformer is one continuous parameter
mesh (Kirchhoff `Summensatz`, no local provenance); pushing a state at one
operating point re-prices a *different* effective displacement at every other
operating point, because LayerNorm renormalization, anisotropic spectra, and
the nonlinear fold between insertion site and readout all remix the push.

This lab quantifies the gap on a deterministic rig where "correct dose" is
exactly measurable, and tests whether a single autograd backward pass at the
destination — a local geodesic-length estimate ∫‖J·dh‖ approximated at first
order — restores portability.

Related published baseline: [`mlpoking`](https://github.com/cepunkt/mlpoking)
§ attention (conserved simplex), § measurement (eviction over clustering),
§ derivations (static Euclidean probes on a carved mesh).

## 2. Rig

Checkpoint `poc_s2r4c4_holdout` (orrery bench, 2026-11-20): 8-card vocabulary
(`S/H` × ranks `2–5`), in-suit permutation continuation task, `d_model=16`,
`L=2`, learned positional encoding, step-300 snapshot. 24 in-suit two-card
prefix contexts; the intervention promotes the currently lesser-picked legal
continuation ("alt") by shifting the log-margin `logit(top) − logit(alt)` by
**−1 nat** (raise-only reading: the alt becomes the least-raised survivor).

**Honest scale caveat:** this is the 8-card PoC holdout rig, *not* the
28-card `|V|`-matched protocol from the measurement baseline. Gauge behavior
is direction-indicative, not a scale pin.

Two insertion sites:
- **`blk1` ("penthouse"):** after the last block, pre-final-norm — quasi-linear
  to readout, analogous to late-layer steering.
- **`emb` ("basement"):** at the embedding sum, before both nonlinear blocks —
  maximal remixing between insertion and readout.

## 3. Pre-Registered Predictions

*(Stated on the bench before the first sweep ran.)*

- **Pred-A — Euclid hammer, wrong tool.** Doing Euclidean dosing inside a
  geodesic function is the wrong solution: a push magnitude calibrated in raw
  coordinates at one operating point does not transfer to others, while one
  local measurement of the response at the destination (a first-order geodesic
  length estimate, one autograd backward) restores dosing.
  *Kill condition:* if foreign-dose transfer error is comparable to
  home-dose error, the mesh-remix account is wrong for this rig.
- **Pred-B — Node change, mesh consequence.** Changing one node in a Kirchhoff
  mesh breaks the mesh in unpredictable ways: the effect of a fixed push at a
  new context is not predictable from any static, population-level property
  of the vector — and home-context checks cannot certify behavior elsewhere.
  *Kill condition:* if a single fixed dose achieves its target uniformly
  across contexts (up to sampling noise), the nodes decouple and the mesh
  account loses this rig.

## 4. Method

**Arm 1 (portability census).** For each site:
1. Per-context naive levers via autograd wrt the pushed state; population
   lever `d̄` = mean of normalized per-context levers (one stored "lesson").
2. For each context: bisect `ε*` achieving the −1 nat target under `d̄`;
   record spread, plus a random-direction control.
3. Transfer matrix: dose `ε*` from a foreign home context applied at the
   destination; measure achieved delta vs. target (300 sampled pairs, both
   endpoints drawn from the solvable-context pool).

**Arm 2 (geodesic ruler vs. hammer).** Two dosing policies at each
destination: **EUCLID** = foreign home-calibrated `ε*` (zero on-site
information); **GEODESIC** = `target / local_gain`, where `local_gain` comes
from ONE autograd backward at the destination. Compare achieved deltas.

## 5. Receipts Summary

Full data: [`receipts/results.json`](receipts/results.json),
[`receipts/arm2_and_probe_output.txt`](receipts/arm2_and_probe_output.txt).

### Arm 1 — dose landscape (population lever `d̄`)

| Gauge | Penthouse (`blk1`) | Basement (`emb`) |
|---|---|---|
| `ε*` spread across contexts | **8.5×** excl. one wrong-sign wraparound (1211× incl.: median 0.92, outlier context `S5+S2` demands `ε*=587` ≈ 170× its state norm after wrapping the landscape) | 5.1× (median 0.34) |
| Targets unreachable (`ε*` divergent) | 3 / 24 | 4 / 24 |
| Random-direction control: unreachable | 15 / 24 | 10 / 24 |
| Foreign-dose transfer (300 pairs) | median abs err **0.57 nats** (target: 1.0), 4.3% wrong-way, 24% overshoot >2× | 0.47 nats, 1.7% wrong-way, 16% overshoot |

Spread decomposition (`blk1`): Spearman `ρ(ε*, state-radius)` ≈ 0.41,
`ρ(ε*, 1/local-gain)` ≈ 0.70 — radius and gain explain part of the variance;
the remainder is curvature/saturation (the `S5+S2` outlier has wrong-signed
local gain at `ε=0`, so any positive dose walks the wrong way until the
response wraps). No static, population-level property of the vector predicts
the dose; only measuring the local response does.

### Arm 2 — one local backward as the ruler

*(Denominator note: Arm 1's transfer row draws both endpoints from the
solvable-context pool (`for a in ok for b in ok`), hence its gentler
wrong-way rates; Arm 2 samples all 24×23 context pairs and books
unsolvable homes — and unsolvable destinations — as failures. Letting
destinations back into the pool is exactly what raises the observed
wrong-way rate, since a foreign dose aimed at a locally-unsolvable target
has nothing honest to hit. The two EUCLID rows are not directly comparable
in rate.)*

| Policy | Penthouse (`blk1`) | Basement (`emb`) |
|---|---|---|
| EUCLID (foreign dose, home-bisected) | miss 0.65, 13.7% wrong-way, 18.6% overshoot; 263/300 homes solvable | miss 0.58, 17.2% wrong-way, 10.8% overshoot; 250/300 homes solvable |
| **GEODESIC** (`target / gain_dest`, signed) | **miss 0.09, 0% wrong-way, 0% overshoot, 300/300** | **miss 0.23, 4.3% wrong-way, 14% overshoot, 300/300** |

## 6. Report — Verdicts Against Predictions

| Prediction | Verdict |
|---|---|
| Pred-A Euclid hammer wrong tool | **Held, decisively.** Foreign home-calibrated doses miss the 1.0-nat target by 0.58–0.65 nats (median) and land wrong-signed 14–17% of the time. One local backward at the destination cuts the penthouse miss 7.5× (0.09 nats, 0% wrong-way) and solves every destination the raw-dose policy left stranded. |
| Pred-B node change breaks the mesh unpredictably | **Held.** A single fixed direction requires doses spanning 8.5× across contexts (1211× counting one wrong-sign wraparound where the local gain reverses at ε=0 — no static property flags it in advance: state radius ρ≈0.41, local gain ρ≈0.70, remainder curvature). A third of random-direction targets are unreachable outright. Home checks bisect cleanly to target — certifying exactly the one operating point where the dose was calibrated. |

Secondary observations along the way:

- **Angles, qualified.** Within one family of gradient-derived levers, static
  cosine ranks functional gain well (ρ ≈ 0.94–0.96); across lever families it
  does not — consistent with eviction-not-clustering (Euclidean similarity
  readings on a carved mesh are family-relative artifacts).
- **Site dependence is real but not monotone.** The quasi-linear penthouse
  shows the widest dose spread and highest overshoot — Euclidean intuition
  feels safest exactly where doses vary most — yet its wrong-way rate is
  comparable to the basement's. Distance-from-readout does not order the
  damage.

**Net verdict:** dose calibration in one operating point does not transfer —
transfer error consumes most of the target effect, a substantial minority of
destinations receive the wrong-signed push, and nothing computable *before*
arrival predicts which. One autograd evaluation at the destination is the
cheap, honest replacement. Operationally: any runtime scheme that swaps
steering payloads across contexts (probe-gated lesson hooks, out-of-band
adapter swaps) inherits thrust that is mis-sized — and occasionally reversed —
at the new operating point.

Favorable residue for the steering genre: within-family cosine ranking works,
and check-gated, subject-gated, removable hooks *can* hold most outcomes
sign-correct at home. The failure is the transfer claim, not the local
machinery.

## 7. Caveats and Follow-Ups

1. **Scale:** PoC rig (`d=16`, `L=2`, 8 cards). Confirmation owed on the
   28-card `|V|`-matched twin protocol; prediction direction registered here
   applies unchanged.
2. **First-order ruler:** `target / gain_dest` is a linearization; it degrades
   where curvature/saturation dominates — visible as the basement site's
   residual 14% overshoot and 0.23 median miss (vs 0.09 at the penthouse,
   where the map to readout is closer to linear). A two-point secant along
   `d_bar` is the obvious upgrade.
3. **Genre scope:** one population lever; probe-gated variants (magnitude
   modulation per context) shrink but do not remove the gap, since the gates
   themselves are fitted off-distribution. Nor do gated hook magnitudes repeal
   the mesh-coupling they ride on: attenuation below an instrument's detection
   floor is not absence of deformation — a Kirchhoff-mesh push reprices every
   corridor sharing its subspace, and coarse aggregate readouts (e.g.
   multiple-choice accuracy on foreign benchmarks of n ≈ 200–600, deltas of
   ±1 question inside a ±5–7 question noise band) are underpowered to detect
   it. Reporting "unchanged" from such instruments confuses absence of
   evidence with evidence of absence; gate-culled candidates additionally
   truncate the visible damage distribution upstream of any results table.
4. **Backward-attach sibling:** the same directed-transport measurement is the
   inference-time cousin of directed repricing during continued carving
   (task-A/task-B pullback costs); a carve-side counterpart rig is the
   natural next registration.

---

*Hypotheses non fingo.*
