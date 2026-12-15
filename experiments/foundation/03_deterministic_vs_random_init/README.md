# Foundation 03 — Six-Rung Deterministic vs. Random Initialization Ladder
> Proving `θ(0)` supplies deterministic actuator coordinate variety rather than "random lottery" magic—and carving to full legality with **zero RNG** end-to-end
>
> Created: 2026-12-15 · Track: `experiments/foundation/` · License: CC0-1.0 · References: [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Standard ML folklore attributes successful weight initialization to stochastic luck (*"random feature diversity," "lottery tickets"*).

In cybernetic terms, backward `GAA` (`θ(k + 1) = θ(k) - α ∇_θ L`) is a closed-loop actuator acting through non-linear folding lenses (`LayerNorm`, `softmax(QK^T / √d_k) V`, `GELU`). By **Ashby's Law of Requisite Variety**, Gaussian randomness contributes zero statistical capability of its own—it is merely a convenient way to satisfy **three purely deterministic linear-algebra conditions** at `Step 0`:

1. **Escape `LayerNorm`'s mean-subtraction null space (`x_i ≠ x_j`):** Constant tensors (`zeros`, `ones`) map to `0` after `x - mean(x)`, starving downstream Jacobians even when Euclidean weight norms `‖W‖_2` are large.
2. **Full intra-matrix rank (`rank(W) = d`):** Reshaping a `1D` linear ramp (`linspace`) into a `2D` matrix restricts `Step 0` projections to a `2`-dimensional plane (`W_{i,j} = a + b(iC + j)` has rank `2`), whereas a deterministic quadratic-phase chirp `sin(k² · φ)` (`φ = (1 + √5) / 2`) restores full matrix rank `d`.
3. **Cross-layer linear independence (`cos(Block_0, Block_1) ≈ 0`):** Resetting `k = 1 .. n` per tensor (`sin_wave`) clones identical-shape blocks (`Block 0 == Block 1`), whereas advancing `k` continuously across the parameter list (`sin_global`) orthogonalizes every projection with **zero random number generation**.

---

## 2. The Six-Rung Initialization Ladder (`d = 20, L = 2, H = 2, RoPE`, Sequential Batch Feeder)

All six runs share identical architecture (`8,180` parameters), identical `12,000` training walks (`12 × 3` Color Ring, Mode B `allow_repeat=False`, `|V_nom| = 36, T = 6`), identical `800` disjoint held-out walks, and a **deterministic cyclic sequential batch feeder (`--feeder sequential`)**—so Rungs `1..5` execute with **`0` RNG in both initialization and training**:

| Rung | `init_mode` | End-to-End `0`-RNG? | Step-0 Post-`LN` `‖h‖_2` (`√20 ≈ 4.47`) | Step-0 `rank(W_U)` | Step-0 `cos(Blk_0, Blk_1)` | Algebraic Condition Unlocked |
|-----:|-------------|:-------------------:|----------------------------------------:|-------------------:|---------------------------:|------------------------------|
| `1` | `zeros` | **Yes** | `0.0000` | `0` | `0.0000` | Stationary `0 × 0 = 0` saddle |
| `2` | `ones` | **Yes** | **`0.0000`** *(null space)* | `1` | `+1.0000` | Non-zero `‖W‖_2`, wiped to `0` by `LayerNorm` |
| `3` | `ramp` | **Yes** | `4.4224` | **`2`** | `+1.0000` | Escapes `LayerNorm`; confined to `2D` plane |
| `4` | `sin_wave` | **Yes** | `4.3924` | **`20`** *(full)* | **`+1.0000`** *(cloned)* | Full intra-matrix rank; blocks cloned |
| `5` | **`sin_global`** | **Yes** | `4.3924` | **`20`** *(full)* | **`+0.0109`** *(distinct)* | **Full rank + distinct blocks (`0` RNG)** |
| `6` | `normal` | No (Gaussian RNG) | `4.4291` | `20` *(full)* | `+0.0115` *(distinct)* | Standard i.i.d. `N(0, σ²)` baseline |

---

## 3. Bench Results (`2,000` Steps, Disjoint Held-Out Evaluation)

![Six-Rung Initialization Ladder](receipts/six_rung_ladder.svg)

| Rung | `init_mode` | Final `d_eff` (`h_L`) | Held-Out `ℓ` (`nats`) | `InvalidMass` | `Elim_live` (`nats`) | Rollout Fine Legal % | Rollout Coarse Hue % | Fine-Only Shed % | 3-Inv Check |
|-----:|-------------|----------------------:|----------------------:|--------------:|---------------------:|---------------------:|---------------------:|-----------------:|:-----------:|
| `1` | `zeros` (`0`-RNG) | `1.00` | `3.5835` | `0.7160` | `-1.6775` | `0.0%` | `0.0%` | `0.0%` | `PASS` |
| `2` | `ones` (`0`-RNG) | `1.00` | `3.5639` | `0.7134` | `-1.6612` | `0.0%` | `0.3%` | `0.3%` | `PASS` |
| `3` | `ramp` (`0`-RNG) | `13.19` | `1.9970` | `0.0553` | `-0.1386` | `70.3%` | `96.0%` | `25.7%` | `PASS` |
| `4` | `sin_wave` (`0`-RNG) | `13.04` | `1.9632` | `0.0314` | `-0.0986` | `81.0%` | `96.3%` | `15.3%` | `PASS` |
| `5` | **`sin_global` (`0`-RNG)** | **`14.07`** | **`1.9582`** | **`0.0242`** | **`-0.0864`** | **`86.7%`** | **`96.7%`** | **`10.0%`** | `PASS` |
| `6` | `normal` (Gaussian RNG) | `13.40` | `1.9641` | `0.0275` | `-0.0905` | `79.7%` | `94.3%` | `14.7%` | `PASS` |

![Color Strips Across Init Rungs](receipts/color_strips_init_rungs.svg)

---

## 4. What the Numbers Show

1. **The `LayerNorm` Floor-3 Euclidean Null-Space Trap (`ones` vs. `ramp`):**
   - Initializing every weight to `1.0` (`ones`) gives large Floor-3 Euclidean parameter norms `‖W‖_2`, yet `LayerNorm` mean-subtraction projects `[1, …, 1]` onto **`0.0000`**, leaving the model as dead as `zeros` (`InvalidMass = 0.7134`, `0.0%` legal).
   - Tilting weights into a deterministic `1D` `ramp` breaks mean-subtraction symmetry (`‖LN(anchor)‖_2 = 4.4224`) and immediately carves coarse hue walls to `96.0%`, but its rank-`2` `Step 0` bottleneck leaves `25.7%` fine-repeat shedding (`InvalidMass = 0.0553`).
2. **Intra-Matrix Rank vs. Cross-Layer Independence (`ramp → sin_wave → sin_global`):**
   - Restoring full `20 / 20` matrix rank via the deterministic quadratic chirp (`sin_wave`) cuts `InvalidMass` nearly in half (`0.0553 → 0.0314`, `81.0%` legal).
   - Advancing the chirp offset continuously across blocks (`sin_global`, breaking `cos(Blk_0, Blk_1)` from `+1.0000` down to `+0.0109`) drops `InvalidMass` again to **`0.0242`** (`86.7%` legal, `d_eff = 14.07`).
3. **Zero-RNG Parity with Gaussian Randomness (`sin_global` vs. `normal`):**
   - Executing with **zero random numbers anywhere in `θ(0)` or batch delivery**, `sin_global` matches (and slightly edges out) seeded Gaussian `normal` (`InvalidMass = 0.0242` vs. `0.0275`, `ℓ = 1.9582` vs. `1.9641`). Stochasticity is not the mechanism; accessible coordinate variety is (`36 / 36` checkpoint 3-invariant checks pass).

---

## 5. Run It Yourself

```bash
# Run all 6 rungs with deterministic sequential batch delivery (default)
python3 experiments/foundation/03_deterministic_vs_random_init/run.py

# Or run selected rungs / random batch sampling
python3 experiments/foundation/03_deterministic_vs_random_init/run.py --rungs ones,ramp,sin_global,normal
```
