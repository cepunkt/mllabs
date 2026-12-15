# Engineering 04 — Zero-Vocab Bidirectional Path Reading (`A ↔ B`) and Multi-Range Scale Triangulation
> Proving `0`-vocab continuous `nat` watchers transfer at `1.0000` AUROC across `100%` disjoint vocabularies (`0` shared token IDs, where lexical encoders collapse `0.8995 → 0.5163`), lifting `-∞` causal blinders resolves cross-domain bridges (`0.5229 → 1.0000` AUROC), and multi-range differentials (`Full - Medium`) classify `Global Drift` vs. `Local Fabrication` at `1.0000` AUROC from a 1-bit training label
>
> Created: 2026-12-15 · Track: `experiments/engineering/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Three design questions govern sequence-level telemetry readers placed downstream of plant and reference-cone `nat` channels:
1. **`0`-Vocab Telemetry vs. Lexical Overfitting:** Any verifier carrying a token embedding table `W_E ∈ R^{|V| × d}` binds to domain-specific vocabulary IDs and collapses under entity or domain shifts. Stripping `W_E` completely (**`0`-vocab input:** `[NLL_plant, NLL_cone1, NLL_cone2, min_cone, H_plant]`) forces the watcher onto domain-invariant Floor-1 `nat` geometry.
2. **Bidirectional (`A ↔ B`) vs. Causal (`-∞`) Masking on Cross-Domain Bridges:** When a valid trajectory steps from Subdomain `1` into disjoint Subdomain `2` at token `t_0`, `Cone 1` spikes *before* `Cone 2` locks in over `t_0 + 1..5`. A causal watcher (`≤ t_0`) cannot see the downstream recovery wake and false-alarms (`AUROC ≈ 0.50`), whereas a bidirectional watcher reads `[t_0 - r .. t_0 + r]` and clears the bridge.
3. **Multi-Range Aperture Triangulation (`Short ±1`, `Medium ±5`, `Full ±16`):** Training three strictly windowed bidirectional watchers on the **exact same 1-bit sequence label** (`OK` vs. `ERROR`) exposes both **scale-differential fault classification** and an **aperture-supervision law**.

---

## 2. Bench Setup (`Domain A` Tokens `0..23` → Zero-Shot `Domain B` Tokens `24..47`)

Two independent `8`-hue × `3`-shade continuous ring systems (`T = 32`) occupy **completely disjoint token ID ranges** (`Domain A`: `0..23`; `Domain B`: `24..47`, **`0` shared token IDs**), each monitored by two disjoint sub-domain cones (`Cone 1`: Hues `0..3`; `Cone 2`: Hues `4..7`). All watchers train **exclusively on `Domain A`** (`1`-bit label: `0` for `Clean` & `Valid Bridge`; `1` for `Local Bluff` & `Global Drift`) and read out strictly at anchor `t_0 = 16`:

![Zero-Vocab Transfer, Causal Blinders, and 3-Range Triangulation](receipts/zero_vocab_triangulation.svg)

| Watcher (`Readout at t_0 = 16`) | Receptive Field | Domain `A` Overall AUROC | **Zero-Shot Domain `B` Overall AUROC** | Domain `B` `Bluff` vs. `Valid Bridge` | Domain `B` `Global Drift` vs. `Clean` |
|---|---|---:|---:|---:|---:|
| **`lexical_bi_full`** *(token IDs)* | `[0 .. 31]` | `0.8995` | **`0.5163`** *(collapsed)* | `0.5338` | `0.4869` |
| **`0vocab_causal`** *(`-∞` mask)* | `[0 .. 16]` | `0.8624` | `0.8807` | **`0.5229`** *(blind to wake)* | **`1.0000`** |
| **`0vocab_short_w1`** *(bi `±1`)* | `[15 .. 17]` | `0.8802` | `0.7516` | **`1.0000`** | **`0.4889`** *(blind outside `±1`)* |
| **`0vocab_med_w5`** *(bi `±5`)* | `[11 .. 21]` | `0.8671` | `0.8873` | **`1.0000`** | **`0.5493`** *(blind outside `±5`)* |
| **`0vocab_full_w16`** *(bi `±16`)* | `[0 .. 31]` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

---

## 3. Emergent Structure in Multi-Range Triangulation (Zero-Shot `Domain B`)

| Watcher / Differential | `Clean` (`y = 0`) | `Valid Bridge` (`y = 0`) | `Local Bluff` (`y = 1`) | `Global Drift` (`y = 1`) | Emergent Diagnostic Role |
|---|---:|---:|---:|---:|---|
| `0vocab_causal` (`≤ 16`) | `0.0010` | **`0.5182`** | `0.5294` | `0.9999` | Confuses bridge onset with bluff (`0.52` coin flip) |
| `0vocab_short_w1` (`±1`) | `0.4538` | `0.0016` | `0.5174` | `0.4411` | `1`-token wake (`t = 17`) only partially resolves bluff |
| `0vocab_med_w5` (`±5`) | **`0.5420`** | **`0.0008`** | **`0.9989`** | **`0.5734`** | Locks `4`-token clause wake (`0.999` bluff, `0.001` bridge) |
| `0vocab_full_w16` (`±16`) | **`0.0000`** | **`0.0001`** | **`0.9960`** | **`1.0000`** | Full-span separation (`1.0000` zero-shot AUROC) |
| **`Full - Medium` Differential** | `-0.5420` | `-0.0007` | **`-0.0029`** | **`+0.4266`** | **`1.0000` AUROC separating `Global Drift` from `Local Bluff`!** |
| **`Causal - Full` Differential** | `+0.0010` | **`+0.5181`** | `-0.4666` | `-0.0001` | Uniquely tags **forward-resolved cross-domain bridges** |

---

## 4. Two Load-Bearing Engineering Findings

1. **Free Multi-Class Fault Triangulation from a `1`-Bit Label (`Full - Medium` = `1.0000` AUROC):** Even though no watcher was ever trained to distinguish *local single-clause fabrications* from *distributed multi-clause drift*, `Full - Medium` scores **`-0.0029`** when the fault sits locally inside `Medium`'s `±5` window (`Local Bluff`) and **`+0.4266`** when local clauses look clean while outer context drifts (`Global Drift` — **`1.0000` AUROC** zero-shot on `Domain B`). Simultaneously, `Causal - Full = +0.5181` isolates valid cross-domain handoffs whose justification arrives after `t_0`.
2. **The Aperture-Supervision Law (`P_clean → 0.54` under Global Labels):** Notice that `Short (±1)` and `Medium (±5)` output `~0.45–0.54` (rather than `0.00`) on locally `Clean` spans. Because `Clean (y = 0)` and `Global Drift (y = 1)` are locally identical inside `t = 10..22`, training a narrow-window encoder against **global document-level labels** forces clean local windows onto the out-of-window drift base rate (`0.50`). Production short/medium-aperture watchers must therefore either **(a) train against window-localized span labels**, or **(b) be read differentially (`Full - Medium`, `Medium - Short`)** rather than thresholded in isolation (`all` 3-invariant checks pass).

---

## 5. Run It Yourself

```bash
python3 experiments/engineering/04_zero_vocab_triangulation/run.py
```
