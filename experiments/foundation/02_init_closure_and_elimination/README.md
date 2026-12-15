# Foundation 02 — Init-Closure & Sequential Raise-Only Elimination
> Proving the function space is complete at `Step 0`, why spiky initializations re-widen upward under `Σ ∂ℓ/∂z_v = 0`, and how sequential carving leaves valid survivors flat
>
> Created: 2026-12-15 · Track: `experiments/foundation/` · License: CC0-1.0 · References: [`conventions.md`](../../../reference/conventions.md) · [`equations.md`](../../../reference/equations.md) · [`glossary.md`](../../../reference/glossary.md)

---

## 1. Question & Mechanism Claim

Standard descriptions say a neural model starts empty and *"learns patterns"* or *"pushes the right token up."*

In matrix mechanics, two exact invariants govern every step from initialization (`step = 0`) onward:

1. **Initialization Closure (Pricing Gap, Never Capability Gap):** At `step = 0`, before a single gradient update fires, the architecture (`token_emb`, `L` attention/FFN blocks, `ln_f`, `W_unembed`) already maps every causal prefix onto a normalized `1.0` readout simplex (`Σ_{v ∈ V_nom} P_{θ(0)}(v | X_<t) = 1.0`). Every valid continuation is already reachable at `step = 0`.
2. **Noether Raise-Only Elimination (`Σ_{v ∈ V_nom} ∂ℓ/∂z_v = 0`):** Because `softmax(z + c · 1) = softmax(z)`, every step gradient satisfies `∂ℓ/∂z_v = P_θ(v | X_<t) - 1_{v=y}`. Non-target tokens receive positive cost-raising pressure `+P_θ(v) > 0`:
   - **Accidental wrong spikes re-widen `F` upward:** If weights are initialized with large variance (`s²_0 ≫ 1`) so output freedom `F_0 = H(P_θ)` starts *below* the task floor `H(P_rule)` concentrated on random wrong tokens, raise-only `GAA` prices down those wrong spikes first—driving output entropy `F` **upward** before narrowing onto `H(P_rule)`.
   - **Sequential two-stage wall rise & flat survivor cancellation:** Across sequential batches, coarse off-neighborhood continuations are priced out first, fine multi-lag repeats are priced out second, and un-eliminated legal continuations `v ∈ V_live` cancel mutually into a **flat survivor plateau** (`Elim_live → 0.0`) rather than concentrating onto a single favored winner.

---

## 2. Protocol (`d = 20, L = 2, H = 2, RoPE` on `12 × 3` Color Ring, Mode B No-Repeat)

Both runs share identical architecture (`8,180` parameters, sized at `rec_d = 20` from [`01_color_nat_sizing`](../01_color_nat_sizing/)), identical `12,000` training sequences, identical `800` disjoint held-out evaluation sequences, and identical batch delivery order (`stream_seed = 2042`), differing strictly in `W_unembed` initialization scale at `step = 0`:

- **Flat Initialization (`--condition flat`):** `unembed_init_std = 0.02` (`s²_0 = 0.0075 nats²`, `F_0 = 3.5796 ≈ ln(36) = 3.5835 nats`).
- **Spiky Initialization (`--condition spiky`):** `unembed_init_std = 1.40` (`s²_0 = 36.8492 nats²`, `F_0 = 0.1078 nats < H(P_rule) = 1.9060 nats`).

---

## 3. Sequential Trajectory & Simplex Time-Lapse Receipts

![Carving Trajectories](receipts/carving_trajectories.svg)

| Step | **Flat Init:** `F` / `ℓ` / `g` (`nats`) | **Flat:** `CoarseIM` / `FineIM` | **Spiky Init:** `F` / `ℓ` / `g` (`nats`) | **Spiky:** `CoarseIM` / `FineIM` | Flat / Spiky Legal % | 3-Inv Check |
|-----:|----------------------------------------:|--------------------------------:|-----------------------------------------:|---------------------------------:|---------------------:|:-----------:|
| `0` | `3.5796` / `3.5878` / `-0.0082` | `0.6249` / `0.0913` | **`0.1078`** / `16.6109` / `-16.5031` | `0.6371` / `0.0934` | `0.0%` / `0.0%` | `PASS` |
| `10` | `3.5549` / `3.4240` / `+0.1309` | `0.5824` / `0.1068` | **`2.5360`** / `5.6554` / `-3.1194` | `0.5459` / `0.1078` | `0.0%` / `0.0%` | `PASS` |
| `20` | `3.4528` / `3.1406` / `+0.3122` | `0.4753` / `0.1519` | **`2.7492`** / `4.3378` / `-1.5886` | `0.4525` / `0.1135` | `0.0%` / `0.0%` | `PASS` |
| `40` | `3.1294` / `2.7147` / `+0.4146` | `0.2764` / **`0.2203`** | `2.7173` / `3.3120` / `-0.5948` | `0.3379` / `0.1256` | `2.0%` / `1.2%` | `PASS` |
| `80` | `2.7180` / `2.4265` / `+0.2914` | **`0.1162`** / **`0.2258`** | `2.4916` / `2.4853` / `+0.0063` | `0.1650` / `0.1348` | `6.4%` / `8.4%` | `PASS` |
| `320` | `2.1867` / `2.1033` / `+0.0835` | `0.0201` / `0.0970` | `2.1400` / `2.1399` / `+0.0001` | `0.0389` / `0.0722` | `43.6%` / `52.8%` | `PASS` |
| `2000` | **`1.9972`** / **`1.9659`** / `+0.0313` | **`0.0060`** / **`0.0239`** | **`1.9877`** / **`1.9688`** / `+0.0189` | **`0.0071`** / **`0.0202`** | **`84.0%` / `83.2%`** | `PASS` |

### Readout-Simplex Time-Lapse at `t = 4` (`Prefix = ['H11L0', 'H10L1', 'H9L1', 'H8L1']`)

At `t = 4` after prefix `['H11L0', 'H10L1', 'H9L1', 'H8L1']` (token IDs `[33, 31, 28, 25]`), coarse hues `H7, H8, H9` span columns `21 .. 29`, **except** columns `25` (`H8L1`) and `28` (`H9L1`), which are forbidden history repeats—leaving `|V_live| = 7` valid continuations (`[21, 22, 23, 24, 26, 27, 29]`, cyan boxes):

![Simplex Time-Lapse](receipts/simplex_time_lapse.svg)

---

## 4. What the Numbers & Time-Lapse Show

1. **Spiky-Init Re-Widening (`F: 0.1078 → 2.7492 → 1.9877 nats`):**
   - On the Spiky Init panel at `Step 0`, almost the entire `1.0` simplex sits on illegal column `v = 5` (`F_0 = 0.1078 nats`, `g_0 = -16.5031 nats`). *(Note: `Elim_live = +1.7982 > 0` despite `InvalidMass = 0.7304`, illustrating why [`glossary.md`](../../../reference/glossary.md) §3 requires reading `(Elim_live, InvalidMass)` jointly.)*
   - Over `Steps 0 → 20`, raise-only updates (`+P_θ(v)`) crush the wrong spike on `v = 5`, causing output entropy `F` to **climb `+2.6414 nats` upward** (`0.1078 → 2.7492`) before carving down onto `1.9877 nats` (`83.2%` rollout legality, matching Flat Init's `1.9972 nats` / `84.0%`). Positive "certainty acquisition" cannot explain entropy rising `+2.64 nats` under gradient training; raise-only pricing of fired contradictions predicts it directly.
2. **Sequential Two-Stage Wall Rise Visible Column-by-Column (`Columns 25 & 28`):**
   - On Flat Init, `CoarseInvalidMass` drops `5.4×` by `Step 80` (`0.6249 → 0.1162`) while `FineIM` temporarily *rises* (`0.0913 → 0.2258`) as probability evicted from distant hues (`0 .. 20`, `30 .. 35`) pools across the entire `21 .. 29` neighborhood—lighting up forbidden repeat columns **`25` and `28`** at `Step 40` and `Step 160`.
   - Between `Step 160` and `Step 2000`, multi-lag attention carves dark `0.000` trenches directly through repeat columns **`25` and `28`**, while the `7` un-excluded cyan columns settle onto a flat plateau matching `Rule P_rule` (`Surv_Tilt = 0.029 nats`).

---

## 5. Run It Yourself

```bash
# Run both Flat and Spiky initializations sequentially (default)
python3 experiments/foundation/02_init_closure_and_elimination/run.py --condition both

# Run a single condition
python3 experiments/foundation/02_init_closure_and_elimination/run.py --condition spiky
```
