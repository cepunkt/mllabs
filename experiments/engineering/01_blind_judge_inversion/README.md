# Engineering 01 — Monolith Blind-Judge Inversion (`r < 0`) vs. `1/4` (`d = 8`) and `1/8` (`d = 4`) Jurisdiction Cones
> Why large general-purpose LLM judges grade specialist outputs upside-down (`r = -0.9917`) on uncovered partitions (`DPI`), while `11×–31×` smaller jurisdiction-gated low-pass cones abstain cleanly before mounting and rank error monotonically (`r = +0.9993` / `+0.9899`) via one-sided `S_out`
>
> Created: 2026-12-15 · Track: `experiments/engineering/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Industry evaluation pipelines routinely deploy a large general-purpose model (*"LLM-as-a-Judge"*) to score specialist generators. By **Shannon's Data Processing Inequality** (`I(X; Z) ≤ I(X; Y)`) and raise-only carving (`Σ_v ∂ℓ/∂z_v = 0`):

1. **Monolith Blind-Judge Inversion (`r < 0` on Missing Specialist Partitions):** If a large judge (`d = 32`) was carved on common partitions `A + B` with zero coverage of specialist partition `C`, its readout distribution on `C` prefixes lacks `C`'s exclusion walls and leaks toward `A + B` habits. Comparing candidates via `D_KL(P_cand ‖ P_judge)` therefore **penalizes sharp specialist `C` models** and rewards under-carved, noisy, or `A + B`-bluffing models (`r < 0`), with zero internal jurisdiction alarm.
2. **Jurisdiction-Gated Cramped Low-Pass Cones (`1/4` width `d = 8` & `1/8` width `d = 4`) + One-Sided `S_out`:**
   - Before a specialist `Cone_C` exists on the shelf, narrow domain cones `Cone_A` + `Cone_B` fire a `> 9.5-nat` surprise jump on `C` traffic (**explicit out-of-jurisdiction abstention** instead of silent upside-down grading).
   - Once tiny `Cone_C` (`d = 8` at `1,736` params, or ultra-cramped `d = 4` at **`612` params — `31.4×` smaller** than the `19,232`-param monolith) is mounted, scoring **one-sided out-of-cone mass `S_out`** (`Σ_{P_cone(v) < 1/|V_nom|} P_cand(v)`) prevents the low-pass cone from penalizing a wider `d = 20` specialist for knowing finer non-repeat details *inside* the valid envelope—restoring strict monotonic error ranking across all candidates.

---

## 2. Out-of-Jurisdiction Alarm (Before `Cone_C` Is Mounted)

We split the `12 × 3` Color Ring (`|V_nom| = 36, T = 6`, no repeat) into **Partition A** (Hues `0..3`), **Partition B** (Hues `4..7`), and specialist **Partition C** (Hues `8..11`):

| Reference Shelf (`A + B` Mounted Only) | Params per Cone | Min Shelf `NLL` on `A` (`nats`) | Min Shelf `NLL` on `B` (`nats`) | Min Shelf `NLL` on Unmounted `C` (`nats`) | Verdict |
|---|---:|---:|---:|---:|---|
| **`1/4` Width Shelf (`d = 8`)** | `1,736` (`11.1×` smaller) | `1.4155` | `1.3867` | **`11.8447`** *(`+10.4 nats`)* | **Out-of-Jurisdiction -> Abstain** |
| **`1/8` Width Shelf (`d = 4`)** | **`612` (`31.4×` smaller)** | `1.8579` | `1.8800` | **`11.5784`** *(`+9.7 nats`)* | **Out-of-Jurisdiction -> Abstain** |

---

## 3. Candidate Panel on Specialist Partition `C` (`d = 20` Generators)

![Blind Monolith Judge vs. Cramped Reference Cones](receipts/blind_judge_vs_cramped_cones.svg)

| Candidate (`d = 20`, sorted best → worst) | True `IM_C` | Monolith Judge `d = 32` `D_KL` (`19,232` params) | `1/4` Cone `d = 8` `S_out` (`1,736` params) | `1/8` Cone `d = 4` `S_out` (`612` params) | `1/8` Cone `d = 4` `D_KL` | 3-Inv Check |
|---|---:|---:|---:|---:|---:|:---:|
| **`c_sharp_1200`** *(best specialist)* | **`0.0262`** | **`9.8334`** *(graded worst!)* | **`0.0132`** *(#1)* | **`0.0151`** *(#1)* | `0.5998` | `PASS` |
| `c_solid_600` | `0.0263` | `9.8047` | `0.0168` *(#2)* | `0.0152` *(#2)* | `0.5741` | `PASS` |
| `c_contaminated_50AB` | `0.0493` | `9.7384` | `0.0295` *(#3)* | `0.0215` *(#3)* | `0.5582` | `PASS` |
| `c_mid_250` | `0.0650` | `9.6796` | `0.0395` *(#4)* | `0.0233` *(#4)* | `0.4959` | `PASS` |
| `c_early_90` | `0.2472` | `9.1350` | `0.1947` *(#5)* | `0.0790` *(#5)* | `0.3767` | `PASS` |
| `c_untrained_0` | `0.8878` | **`4.1978`** *(crowned #1!)* | `0.8625` *(#6)* | `0.7918` *(#6)* | `5.1830` | `PASS` |
| **`ab_bluffer`** *(100% wrong on C)* | **`0.9999`** | **`4.3439`** *(crowned #2!)* | **`0.9999`** *(#7)* | **`0.9998`** *(#7)* | `9.3873` | `PASS` |
| **Pearson `r` (All `7` Candidates)** | — | **`-0.9917`** *(inverted)* | **`+0.9993`** | **`+0.9899`** | `+0.9432` | `7 / 7` |
| **Pearson `r` (Pure-`C` Tier Only)** | — | **`-0.9908`** *(inverted)* | **`+0.9990`** | **`+0.9851`** | — | — |

---

## 4. What the Numbers Show

1. **Complete Upside-Down Grading by the Big Judge (`r = -0.9917`):** Across both the full panel and the pure-`C` progression alone (`r = -0.9908`), every improvement in specialist `C` wall sharpness *worsens* the `d = 32` monolith judge's score (`9.135 → 9.833 nats`), while untrained noise (`4.198`) and `100%`-wrong `A + B` bluffers (`4.344`) take top podium spots.
2. **Why One-Sided `S_out` Unlocks Ultra-Cramped `1/8` (`d = 4`) Low-Pass Cones:** At `d = 4` (`612` params), the cone is intentionally narrower than the fine all-lag non-repeat nozzle (`d_nozzle`), acting as a coarse low-pass filter. Full `D_KL` slightly penalizes `c_sharp_1200` (`0.600` vs. `0.377` on `c_early_90`) for carving fine repeat trenches inside the coarse neighborhood (`Surv_Tilt`), whereas **one-sided `S_out`** checks only whether candidate mass escapes the valid low-pass envelope—ranking all `7 / 7` candidates in exact true-error order (`r = +0.9899` at `1 / 31.4` the parameter count).

---

## 5. Run It Yourself

```bash
python3 experiments/engineering/01_blind_judge_inversion/run.py
```
