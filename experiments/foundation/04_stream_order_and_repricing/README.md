# Foundation 04 — Stream Order, Directed Repricing (`No Demolition Crew`), and Narrow Chute Warping
> Proving sequential batch order is non-commutative (`A → B ≠ B → A`), apparent "catastrophic forgetting" is readout toll repricing over intact exclusion walls, and narrow post-training (`V_narrow ⊂ V_live`) carves `H → 0` chutes while `d_eff` stays intact
>
> Created: 2026-12-15 · Track: `experiments/foundation/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Two persistent myths treat parameter updates as database writes:
1. **"Catastrophic forgetting" as memory erasure:** When sequential training on distribution `B` stops a model from emitting `A`, folklore claims `B` overwrote `A`'s internal features. Under raise-only `GAA` (`∂ℓ/∂z_v = P_θ(v) - 1_{v=y}`, `Σ_v ∂ℓ/∂z_v = 0`), **there is no demolition crew** (`if unused: remove(x)` does not exist). Phase `B` raises global readout tolls against `A` tokens without demolishing `A`'s relative neighborhood walls—so inspecting `A`'s sub-simplex at `Δθ = 0` finds the walls still standing, and brief re-exposure revives `A` an order of magnitude faster than cold initialization.
2. **Post-training "alignment" as capability acquisition:** Continuing to train a carved model on a narrow subset of already-valid outputs (`V_narrow ⊂ V_live`) introduces zero new rule constraints, yet breaks flat-survivor cancellation across `V_live \ V_narrow`. Unchosen valid siblings take positive `+P_θ(v) > 0` cost raises every step, driving **`Elim_live > 0` (finite-coverage over-elimination)** and locking generation into **`H → 0` chutes** while internal coordinate rank `d_eff` stays intact.

---

## 2. Part A — Stream Order (`A → B ≠ B → A`) & Preserved Walls (`d = 20, L = 2, H = 2`)

We partition the `12 × 3` Color Ring (`|V_nom| = 36, T = 6`, `allow_repeat=False`) into **Sector A** (Warm hues `0..5`, tokens `0..17`) and **Sector B** (Cool hues `6..11`, tokens `18..35`). All three schedules see the **exact same total step budget (`1,600` steps)**:

| Schedule (`1,600` Steps Total) | Free Start `A` % | Free Start `B` % | Cond-`A` Fine / Coarse % | Cond-`B` Fine / Coarse % | Global Mass Hijacked by `B` on `A` | Within-`A` Coarse Leak (`Δθ = 0`) |
|---|---:|---:|---:|---:|---:|---:|
| Untrained (`Step 0`) | `~50%` | `~50%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.5033` | `0.5420` |
| **`Interleaved (A + B)`** | `44.4%` | `55.6%` | **`86.4% / 98.0%`** | **`80.8% / 96.0%`** | `0.0021` | **`0.0047`** |
| **`Blocked (A → B)`** | **`0.4%`** | **`99.6%`** | `0.4% / 1.2%` | `72.4% / 93.6%` | **`0.9445`** | **`0.2417`** *(vs `0.5420` init)* |
| **`Blocked (B → A)`** | **`100.0%`** | **`0.0%`** | `66.4% / 96.8%` | `3.2% / 5.6%` | `0.0019` | **`0.0059`** |

### Repricing vs. Erasure (`Revival` vs. `Cold Start` on Sector `A`)

| Re-Exposure Steps on `A` | `A → B` Revival Coarse % | Cold Init Coarse % | `A → B` Revival Fine % | Cold Init Fine % |
|---:|---:|---:|---:|---:|
| `0` (`Δθ = 0`) | `1.2%` | `0.0%` | `0.4%` | `0.0%` |
| **`20` steps** | **`65.2%`** *(54× cold)* | `1.2%` | **`13.2%`** | `0.0%` |
| **`40` steps** | **`80.0%`** *(9× cold)* | `8.8%` | **`26.8%`** | `0.0%` |
| **`80` steps** | **`90.4%`** | `52.4%` | **`56.4%`** *(5.6× cold)* | `10.0%` |

---

## 3. Part B — Narrow Subset Warping (`V_narrow ⊂ V_live` → `H → 0` Chutes)

After `1,600` broad steps across all legal walks (`H(P_rule) = 1.8915 nats`), we run `400` post-training steps strictly on legal **single-shade clockwise ribbons** (`dh = +1 mod 12, ds = 0`, `100%` legal under `P_rule`):

![Repricing, Revival, and Narrow Chutes](receipts/repricing_and_chutes.svg)

| Step | Phase | `Freedom F` (`nats`) | `Elim_live` (`nats`) | Broad Prefix `IM` | `d_eff` (`h_L`) | Free Rollout Legal % | Monotone Chute Lock % | 3-Inv Check |
|---:|---|---:|---:|---:|---:|---:|---:|:---:|
| `0` | Init | `3.5796` | `-1.6881` | `0.7179` | `17.23` | `0.0%` | `0.0%` | `PASS` |
| **`1600`** | **End Broad Carve** | **`2.0038`** | **`-0.1123`** | **`0.0392`** | **`12.62`** | **`85.2%`** | **`0.0%`** | `PASS` |
| `1700` | `+100` Narrow Steps | `0.9780` | `+0.9135` | `0.1400` | `12.74` | `96.0%` | `93.6%` | `PASS` |
| **`2000`** | **`+400` Narrow Steps** | **`0.7941`** | **`+1.0974`** | **`0.1566`** | **`12.22`** | **`99.2%`** | **`98.8%`** | `PASS` |

![Color Strips: Stream Order and Narrow Chutes](receipts/color_strips_repricing_and_chutes.svg)

---

## 4. What the Numbers Show

1. **Non-Commutative History (`A → B ≠ B → A`):** Identical step counts on `A` and `B` land on `99.6%` Cool (`A → B`), `100.0%` Warm (`B → A`), or `44.4% / 55.6%` full-ring competence (`Interleaved`). `θ` records an ordered correlated error history, not a set union.
2. **No Demolition Crew (`Δθ = 0` Sub-Simplex & `54×` Revival):** After `800` steps of `B`, `B` hijacks `94.45%` of global simplex mass on `A` prefixes. Yet restricting readout to `A`'s sub-simplex at `Δθ = 0` reveals `Within-A` coarse leakage is still `2.2×` cleaner than untrained init (`0.2417` vs. `0.5420`; contrast `B → A` after Phase 1 `B` only, where `Within-A` sits untouched at `0.5418`). Just `20` steps of `A` lower the uniform readout cliff and restore `65.2%` coarse legality vs. `1.2%` from cold init.
3. **Broken Survivor Cancellation Carves `H → 0` Chutes Without Collapsing `d_eff`:** Just `100` narrow steps collapse `F` from `2.0038 → 0.9780 nats` (`0.7941` at `Step 2000`, where nearly all remaining entropy sits at unconditioned `t = 0`), spike `Elim_live` to **`+1.0974 nats`**, and lock **`98.8%`** of free rollouts into identical single-shade staircases—while internal `d_eff` stays flat (`12.62 → 12.22`) and broad-prefix teacher-forced `IM` *worsens* (`0.0392 → 0.1566`) as the over-deepened local `N-1` chute overrides earlier prefix no-repeat exclusions (`15 / 15` 3-invariant checks pass).

---

## 5. Run It Yourself

```bash
python3 experiments/foundation/04_stream_order_and_repricing/run.py
```
