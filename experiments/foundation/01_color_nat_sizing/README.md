# Foundation 01 — Predictive Nat & Nozzle Sizing on Cyclic Color Walks
> Predicting active subspace rank (`d_eff`), exclusion-wall closure, and two-stage failure shedding from a task's `nat` rule structure *before Step 1*
>
> Created: 2026-12-15 · Track: `experiments/foundation/` · License: CC0-1.0 · References: [`conventions.md`](../../../reference/conventions.md) · [`geometry-levels.md`](../../../reference/geometry-levels.md) · [`equations.md`](../../../reference/equations.md)

---

## 1. Question & Mechanism Claim

Standard scaling heuristics (`Tokens / |θ|`) treat parameter count as one fungible fluid and discover required width `d` only by running grid sweeps.

Under progressive elimination (`RIGHT(x) ≈ ¬WRONG(x, C)`), `θ` stores **exclusion walls in `nats`** projected onto a conserved `1.0` readout simplex (`Σ_{v ∈ V_nom} P_θ(v | X_<t) = 1.0`). Given an explicit sequence rule *before Step 1*, counting its survivor cones `Σ_t |C_t|`, coarse-vs-fine required exclusion (`HardElim = HardElim_coarse + HardElim_fine`), and Boltzmann logit-shell rank (`d_nozzle`) predicts:

1. **Where exclusion walls close (`d ≥ rec_d`):** `InvalidMass → 0` and `(Elim_live, InvalidMass)` approaches `(0.0, 0.0)`.
2. **Two-stage failure shedding when undersized (`d < d_nozzle`):** Fine multi-lag history exclusions shed first (valid-neighborhood repeats rise while coarse neighborhood walls hold near `90%–95%`); coarse walls buckle only under severe throat starvation.
3. **Subspace saturation when oversized (`d ≫ rec_d`):** Post-carve `SVD` effective rank `d_eff = exp(H(p_σ))` saturates at the task's intrinsic constraint complexity; excess width turns straight into un-fenced orthogonal null-space slack (`d - d_eff`).

---

## 2. The Color-Ring Rig (`12` Hues × `3` Shades, `|V_nom| = 36`, `T = 6`)

Every token `H<hue>L<shade>` (`0 .. 35`) represents a displayable HSL color swatch on a `12`-hue cyclic ring (`S¹`) crossed with `3` lightness levels. Sequences have `0`-based positions `t ∈ {0, ..., 5}` (`t = 0` is a uniform opener across all `36` colors):

- **Coarse rule (`V_coarse`):** Cyclic hue step `min(|Δhue|, 12 - |Δhue|) ≤ 1` (`3` legal hues × `3` shades = `9` tokens for `t ≥ 1`).
- **Mode A — Markov-1 Local Step (`allow_repeat = True`):** Coarse hue step **and** linear shade step `|Δshade| ≤ 1`. Depends strictly on frontier slot `x_{t-1}` (`N - 1`).
- **Mode B — Full-Lag Non-Replacement (`allow_repeat = False`):** Same local `(hue, shade)` step **plus** `x_t ∉ {x_0, ..., x_{t-1}}` across all prior lags.

### Pre-Flight Predictions (Computed Before Step 1)

| Mode | `H(P_rule)` (`nats`) | `HardElim_coarse` (`nats`) | `HardElim_fine` (`nats`) | Distinct Cones `Σ_t \|C_t\|` | Binary Bound `d_min` | Predicted `d_nozzle` | Recommended `rec_d` |
|------|---------------------:|---------------------------:|-------------------------:|-----------------------------:|---------------------:|---------------------:|--------------------:|
| **Mode A (`allow_repeat=True`)** | `2.2321` | `1.1552` | `0.1962` | `181` | `8` | **`8`** | **`8`** |
| **Mode B (`allow_repeat=False`)** | `1.8950` | `1.1552` | **`0.5333`** | **`2,299`** | `12` | **`16`** | **`20`** |

---

## 3. Bench Results (`d ∈ {4, 8, 12, 20, 32}`, `L = 2, H = 2, RoPE`, `2,000` Steps)

Evaluated on `800` sequences strictly disjoint from the `12,000`-sequence training pool (`model_seed=42, dataset_seed=1042, stream_seed=2042`, `400` open-loop rollouts per checkpoint):

![Predictive Sizing and Closure](receipts/sizing_and_closure.svg)

### Mode A — Markov-1 Local Walk (`Predicted rec_d = 8`)

| Width `d` | `\|θ\|` Params | `d_eff` (`h_L`) | Un-Fenced Slack `d - d_eff` | `InvalidMass` | `Elim_live` (`nats`) | `Wall_Leak` / `Surv_Tilt` | Rollout Fine Legal % | Rollout Coarse Hue % | 3-Inv Self-Test |
|----------:|---------------:|----------------:|----------------------------:|--------------:|---------------------:|--------------------------:|---------------------:|---------------------:|:---------------:|
| `4` *(under)* | `612` | `3.53` | `0.47` | `0.1418` | `-0.2812` | `0.1622` / `0.0842` | `40.8%` | `72.0%` | `PASS` |
| **`8` (`rec_d`)** | **`1,736`** | **`6.87`** | **`1.13`** | **`0.0119`** | **`-0.0602`** | **`0.0121` / `0.0252`** | **`94.0%`** | **`96.0%`** | `PASS` |
| `12` | `3,372` | `9.35` | `2.65` | `0.0076` | `-0.0421` | `0.0077` / `0.0148` | `95.2%` | `97.0%` | `PASS` |
| `20` | `8,180` | `11.37` | `8.63` | `0.0071` | `-0.0382` | `0.0072` / `0.0138` | `95.2%` | `96.8%` | `PASS` |
| `32` *(over)* | `19,232` | **`11.89`** | **`20.11`** | `0.0059` | `-0.0306` | `0.0060` / `0.0124` | `96.5%` | `97.8%` | `PASS` |

![Mode A Color Strips](receipts/color_strips_mode_A.svg)

### Mode B — Full-Lag Non-Replacement Walk (`Predicted d_nozzle = 16, rec_d = 20`)

| Width `d` | `\|θ\|` Params | `d_eff` (`h_L`) | Un-Fenced Slack `d - d_eff` | `InvalidMass` | `Elim_live` (`nats`) | `Wall_Leak` / `Surv_Tilt` | Rollout Fine Legal % | Rollout Coarse Hue % | Fine-Only Shed % | 3-Inv Self-Test |
|----------:|---------------:|----------------:|----------------------------:|--------------:|---------------------:|--------------------------:|---------------------:|---------------------:|-----------------:|:---------------:|
| `4` *(under)* | `612` | `3.49` | `0.51` | `0.3415` | `-0.6028` | `0.4535` / `0.1592` | `7.8%` | `71.5%` | `63.8%` | `PASS` |
| `8` *(sheds fine)* | `1,736` | `6.38` | `1.62` | `0.1344` | `-0.2852` | `0.1508` / `0.0956` | **`41.2%`** | **`90.0%`** | **`48.8%`** | `PASS` |
| `12` *(throat)* | `3,372` | `9.57` | `2.43` | `0.0574` | `-0.1446` | `0.0604` / `0.0545` | `68.5%` | `94.8%` | `26.2%` | `PASS` |
| **`20` (`rec_d`)** | **`8,180`** | **`13.78`** | **`6.22`** | **`0.0309`** | **`-0.0957`** | **`0.0318` / `0.0439`** | **`84.0%`** | **`94.8%`** | **`10.8%`** | `PASS` |
| `32` *(over)* | `19,232` | **`17.76`** | **`14.24`** | `0.0246` | `-0.0738` | `0.0252` / `0.0419` | `87.0%` | `96.2%` | `9.2%` | `PASS` |

![Mode B Color Strips](receipts/color_strips_mode_B.svg)

---

## 4. What the Numbers Show

1. **Exact predictive split at `d = 8` (`1,736` parameters):**
   - Pre-flight sizing predicted `rec_d = 8` for Mode A and `rec_d = 20` (`d_nozzle = 16`) for Mode B.
   - At `d = 8`, Mode A immediately closes its walls (`InvalidMass = 0.0119`, **`94.0%` full-rollout legality**).
   - Given the *exact same* `d = 8` architecture on Mode B, coarse hue walls still hold at **`90.0%`**, while **`48.8%` of rollouts fail exclusively by repeating an earlier swatch** (`R` tags in the `d = 8` strip above)—direct visual confirmation of **two-stage failure shedding** (`HardElim_fine` sheds before `HardElim_coarse`).
2. **Active rank `d_eff` is set by constraint complexity, not parameter bloat:**
   - Scaling Mode A `11×` in parameter count (`d = 8 → 32`, `1,736 → 19,232` floats) bends `d_eff` onto a flat plateau (`11.37 → 11.89`), stranding **`20.11` un-fenced slack dimensions** (`62.8%` of residual width idle).
   - Adding all-lag non-replacement in Mode B lifts active rank at `d = 32` from `11.89` to `17.76` to separate the `2,299` history-conditioned survivor cones.
3. **Exact `nat` ledger closure:** All `10 / 10` runs pass the Three-Invariant Gauge Self-Test (`F ≤ ln|V_nom|`, exact `(ℓ_0 - ℓ_t) = (F_0 - F_t) + (g_t - g_0)` identity closure, and `ℓ_t ≥ H(P_rule)` Gibbs floor).

---

## 5. Run It Yourself

From the repository root (`pip install -e .`):

```bash
# Run both Mode A (Markov-1) and Mode B (No-Repeat) sequentially (default)
python3 experiments/foundation/01_color_nat_sizing/run.py --mode both

# Or trigger Mode A or Mode B individually with custom widths
python3 experiments/foundation/01_color_nat_sizing/run.py --mode A --widths 4,8,16,32
python3 experiments/foundation/01_color_nat_sizing/run.py --mode B --widths 4,8,12,20,32
```

Generated datasets and `.pt` checkpoints cache into `data_dir` (default `./data/foundation/01_color_nat_sizing/`, configurable via root [`config.example.yml`](../../../config.example.yml) → `config.yml`). Outputs write to [`receipts/`](receipts/) by default (or to your configured external `output_dir`; pass `--publish-receipts` to refresh committed [`receipts/`](receipts/) directly).
