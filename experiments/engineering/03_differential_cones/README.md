# Engineering 03 — Cramped Differential Cones as Low-Pass Filters (`60%` Noise Resilience, `k = 1` Singleton Eviction, `Parallel - Series`, `Bridge B`, and `2 × 2` Rescue)
> Proving `36×–44×` smaller reference cones (`d = 6, L = 2`, `966` / `810` params vs. `35,296`-param plant) act as structural low-pass filters—attenuating `60%` label noise (`0.9337` AUROC), evicting `k = 1` patient singletons (`-12.52 nats`), distilling plant bluff chutes label-free (`0.9916` / `0.9636` black-box AUROC), conserving `nats` across incompatible tokenizers (`Bridge B`, `0.9771` AUROC), and rescuing `k = 3` rare recall (`10% → 65%` at `7.3%` FPR)
>
> Created: 2026-12-15 · Track: `experiments/engineering/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Black-box verification cannot inspect hidden states, often faces noisy domain corpora or privacy-sensitive `k = 1` records, and must survive vendor tokenizer swaps. Sizing a reference cone near the low-Kolmogorov grammar floor (`d = 6, L = 2`, `d - d_eff → 0`) turns capacity constriction into **four operational advantages**:

1. **Structural Low-Pass Filtering (`60%` Noise Attenuation & `k = 1` Privacy Eviction):** Coherent rules confirmed repeatedly across batches carve deep exclusion walls, whereas uncorrelated `60%` label noise mutually cancels under zero-sum `GAA` (`0.9337` AUROC retained) and `k = 1` singletons memorized by the `d = 32` plant are physically evicted (`Δ nats = NLL_plant - NLL_cone = -12.52 nats < 0`).
2. **`Parallel` vs. Label-Free `Series` Differential (`NLL_parallel - NLL_series`):** Carving a cramped `Series` cone strictly on **unlabelled raw plant completions** (`0` ground-truth labels) drops rare factual tails and distills the plant's high-frequency `(G1, G2, G3)` fallback chute—separating default-chute bluffs from grounded recall via pure black-box `nats` (`0.9916` AUROC vs. `common`; `0.9636` vs. `common + rare`).
3. **`Bridge B` Cross-Tokenizer Event-Span Conservation (`0` Shared Token IDs, `T_A = 8` vs. `T_B = 16`):** Summing chain-rule surprise in `nats` over shared entity/clause spans cancels incompatible subword tokenizations (`r = +0.8115`, `0.9771` AUROC on an `810`-parameter subword cone).
4. **Joint `2 × 2` (`Cone × Trajectory`) Rare-Recall Rescue:** Where the cramped cone evicts legitimate `k = 3` rare facts, pairing with [`engineering/02`](../02_trajectory_telemetry/)'s white-box trajectory climb rescues `k = 3` recall (`10.0% → 65.0%`) while holding unseen bluff false-pass rate to `7.29%`.

---

## 2. Bench Results (`FactRecallRig`: `35,296`-Param Plant vs. `966`- & `810`-Param Cones)

![Differential Cones, Low-Pass Filtering, and Bridge B](receipts/differential_cones_and_bridge_b.svg)

| Cohort (`k` Multiplicity) | Plant `d=32, L=4` Exact / `NLL` | Clean `Parallel` `d=6` `NLL` (`966` params) | Label-Free `Series` `d=6` `NLL` | **`Parallel - Series` (`nats`)** | Canary `Δ nats` (`Plant - Cone`) | `60%`-Noise `d=6` `NLL` | `Bridge B` Tok-`B` `NLL` (`810` params) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`common` (`k = 36`)** | `100.0%` / `0.0012` | **`0.3614`** | `6.5786` | **`-6.2172`** | `-0.3602` | `5.1249` | **`2.6251`** |
| **`rare` (`k = 3`)** | `100.0%` / `0.0122` | `7.2140` | `7.1621` | **`+0.0519`** | `-7.2018` | `6.2177` | `8.1843` |
| **`singleton` (`k = 1`)** | `100.0%` / **`0.0366`** | **`12.5541`** *(evicted)* | `7.0544` | `+5.4996` | **`-12.5174`** | `6.4816` | — |
| **`unseen` *(chute bluff)*** | `0%` *(true)* / `0.2598` | **`19.6242`** | **`3.0013`** *(chute!)* | **`+16.6229`** | `-19.3644` | `6.6701` | **`12.1584`** |

---

## 3. Black-Box AUROC & `2 × 2` Triage Summary

| Gauge / Gate | Value | Mechanical Meaning |
|---|---:|---|
| **Black-Box `Parallel - Series` AUROC (`Unseen` vs. `Common`)** | **`0.9916`** | Pure output-`nat` bluff detection (`0` plant internals, `0` slop labels) |
| **Black-Box `Parallel - Series` AUROC (`Unseen` vs. `Common + Rare`)** | **`0.9636`** | Holds across `k = 3` rare facts because `Series` rejects non-chute rare facts too |
| **`60%`-Corrupted `Parallel` Cone AUROC (`Unseen` vs. `Common`)** | **`0.9337`** | Low-pass throat attenuates `60%` uniform target noise |
| **`Bridge B` Tokenizer-`B` Span AUROC (`|V_B|=11, T_B=16`, `0` shared IDs)** | **`0.9771`** | Chain-rule `nats` over `Object` span conserve differential (`r = +0.8115`) |
| **`2 × 2` Triage `Rare (k = 3)` Pass Rate (`Cone-Only` → `2 × 2` Rescued)** | **`10.0% → 65.0%`** | `6.5×` rare-recall rescue at `89.6%` common pass and **`7.29%`** unseen false-pass |

---

## 4. Run It Yourself

```bash
python3 experiments/engineering/03_differential_cones/run.py
```
