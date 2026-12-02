"""EUCLID vs GEODESIC gauge — miniature sthiti post-mortem on the orrery rig.

Question: does an activation push (sthiti-style "lesson") calibrated in one
context transfer to others if you dosed it in raw Euclidean space?

Rig: poc_s2r4c4_holdout checkpoint (8-card vocab S/H x ranks 2-5, 2 blocks,
d_model=16). Contexts: 2-card in-suit prefixes; two legal continuations.
"Lesson": promote the currently lesser-picked legal card (the alt), i.e.
reduce margin = logit(top) - logit(alt). Mirror of sthiti flipping B->C.

Pre-registered predictions (kernel/attention/derivations docs):
  P1 Dosage non-portability: the Euclidean dose eps* needed for a fixed
     margin change (-1 nat) varies wildly across contexts even for ONE fixed
     direction (spread >> 2x at early sites).
  P2 Transfer error dominates: foreign dose misses target badly; near-zero
     harm-rate IN-HOME (check gate passes at home, as in sthiti).
  P3 Angles lie: static cosine between per-context lever and population
     lever poorly predicts functional gain (weak/nonsignificant rank corr).
  P4 Site dependence: early site (post-embedding, through 2 nonlinear
     blocks) shows far stronger distortion than the penthouse site
     (pre-final-norm, quasi-linear map) — explaining sthiti picking layer 46.
"""
import itertools
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/data/workspace/labs/lab-orrery/src")
from orrery.models.causal_transformer import CausalTransformer, CausalTransformerConfig

torch.manual_seed(7)
np.random.seed(7)

RUN = "/data/wsstate/labs/orrery/runs/poc_s2r4c4_holdout/20261120T203539415"

vocab = json.load(open(f"{RUN}/dataset/vocab.json"))
tok = {t: i for i, t in enumerate(vocab)}
ckpt = torch.load(f"{RUN}/checkpoints/ckpt_0a76fd02d5215fca.pt",
                  map_location="cpu", weights_only=False)
sd = ckpt["model"]
seq_len = int(sd["pos_emb.weight"].shape[0])
cfg = CausalTransformerConfig(v_nom=len(vocab), seq_len=seq_len,
                              d_model=int(sd["token_emb.weight"].shape[1]),
                              n_layers=sum(1 for k in sd if k.startswith("blocks.")
                                           and k.endswith(".attn.weight")),
                              n_heads=2, d_mlp=int(sd["blocks.0.mlp.0.weight"].shape[0]),
                              pe_scheme="learned", seed=42)
model = CausalTransformer(cfg)
model.load_state_dict(sd)
model.eval()

SITE_IDX = {"emb": 0, "blk0": 1, "blk1": 2}  # states BEFORE block i


def _apply_site_push(x, site, eps, dvec):
    if SITE_IDX[site] == len(model.blocks):  # after last block (pre-final-norm)
        x = x.clone()
        x[-1] = x[-1] + eps * dvec
    return x


def forward_site(ids, site, eps=None, dvec=None, pos=-1):
    """Manual forward, optional push eps*dvec at 'site'.
    emb=before block0, blk0=between blocks, blk1=after last block (pre-ln_f).
    Returns last-position logits [V]."""
    x = torch.empty(len(ids), cfg.d_model)
    x[0] = model.anchor
    if len(ids) > 1:
        x[1:] = model.token_emb(torch.tensor([tok[t] for t in ids[:-1]]))
    x = x + model.pos_emb(torch.arange(len(ids)))
    for bi, blk in enumerate(model.blocks):
        if SITE_IDX[site] == bi and eps is not None:
            x = x.clone()
            x[pos] = x[pos] + eps * dvec
        x, _ = blk(x)
    x = _apply_site_push(x, site, eps, dvec) if eps is not None else x
    return model.unembed(model.ln_f(x))[-1]


# ---- contexts -------------------------------------------------------------
CTX = []
for suit in ("S", "H"):
    ranks = ("2", "3", "4", "5")
    for a, b in itertools.permutations(ranks, 2):
        CTX.append((suit + a, suit + b))

TARGET_DELTA = -1.0  # nat, promote alt by 1 nat over top


def top_alt_of(lg, legal):
    li = [tok[t] for t in legal]
    vals = [(float(lg[i]), t) for i, t in zip(li, legal)]
    vals.sort(reverse=True)
    return vals[0][1], vals[1][1]  # top token, alt token


def margin_fn(ctx_ids, top, alt):
    ti, ai = tok[top], tok[alt]

    def f(eps=None, dvec=None):
        lg = forward_site(ctx_ids, ARGS.site, eps, dvec)
        return lg[ti] - lg[ai]
    return f


# ---- main sweep -----------------------------------------------------------
ARGS = type("A", (), {})()
results = {}

for site in ("blk1", "emb"):
    ARGS.site = site
    recs = []

    # per-context naive levers (autograd wrt pushed state) ------------------
    lever_per_ctx = {}
    state_norms = {}
    for ctx in CTX:
        ctx_ids = list(ctx) + [vocab[0]]

        # need top/alt first (no push)
        lg0 = forward_site(ctx_ids, site)
        legal = [f"{ctx[0][0]}{r}" for r in ("2", "3", "4", "5")
                 if f"{ctx[0][0]}{r}" not in ctx]
        top, alt = top_alt_of(lg0, legal)
        marg = margin_fn(ctx_ids, top, alt)

        # gradient wrt the pushed state: autograd on hv directly
        x_cache = {}

        def fwd_with_h(hv):
            x = torch.empty(len(ctx_ids), cfg.d_model)
            x[0] = model.anchor
            x[1:] = model.token_emb(torch.tensor([tok[t] for t in ctx_ids[:-1]]))
            x = x + model.pos_emb(torch.arange(len(ctx_ids)))
            for bi, blk in enumerate(model.blocks):
                if SITE_IDX[site] == bi:
                    x = x.clone()
                    x[-1] = x[-1] + hv
                x, _ = blk(x)
            x = _apply_site_push(x, site, torch.tensor(1.0), hv)
            return model.unembed(model.ln_f(x))[-1]

        hv = torch.zeros(cfg.d_model, requires_grad=True)
        lg = fwd_with_h(hv)
        (lg[tok[alt]] - lg[tok[top]]).backward()
        lever_per_ctx[ctx] = hv.grad.detach().clone()
        with torch.no_grad():
            # pushed-state norm at the site for dose scaling
            xn = torch.empty(len(ctx_ids), cfg.d_model)
            xn[0] = model.anchor
            xn[1:] = model.token_emb(torch.tensor([tok[t] for t in ctx_ids[:-1]]))
            xn = xn + model.pos_emb(torch.arange(len(ctx_ids)))
            for bi, blk in enumerate(model.blocks):
                if SITE_IDX[site] == bi:
                    break
                xn, _ = blk(xn)
            state_norms[ctx] = float(xn[-1].norm())

    # population lever (one stored "lesson", sthiti-style) -------------------
    L = torch.stack([lever_per_ctx[c] / lever_per_ctx[c].norm()
                     for c in CTX]).mean(0)
    d_bar = (L / L.norm())

    rand = torch.randn(cfg.d_model)
    d_rand = rand / rand.norm()

    def run_direction(dhat, label):
        rows = []
        for ctx in CTX:
            ctx_ids = list(ctx) + [vocab[0]]
            lg0 = forward_site(ctx_ids, site)
            suit = ctx[0][0]
            legal = [f"{suit}{r}" for r in ("2", "3", "4", "5") if f"{suit}{r}" not in ctx]
            top, alt = top_alt_of(lg0, legal)
            marg = margin_fn(ctx_ids, top, alt)

            eps = torch.tensor(0.0, requires_grad=True)
            m0 = float(marg(eps=eps * 0 + 0.0, dvec=dhat))  # unperturbed margin
            # gain d(margin)/d(eps) at 0 through the whole net
            eps_g = torch.tensor(0.0, requires_grad=True)
            mm = marg(eps=eps_g, dvec=dhat)
            mm.backward()
            gain = float(eps_g.grad)

            cos_c = float(torch.nn.functional.cosine_similarity(
                lever_per_ctx[ctx], d_bar, dim=0))

            # bisect eps* s.t. margin drops by 1 nat (promote alt)
            def m_at(e):
                with torch.no_grad():
                    return float(marg(eps=float(e), dvec=dhat))
            lo, hi = 0.0, None
            e_probe = 0.05
            for _ in range(60):
                if m_at(e_probe) - m0 <= TARGET_DELTA:
                    hi = e_probe
                    break
                e_probe *= 1.6
                if e_probe > 500 * max(state_norms[ctx], 1e-6):
                    break
            if hi is None:
                rows.append(dict(ctx="+".join(ctx), gain=gain, cos=cos_c,
                                 eps_star=None, note="unreachable"))
                continue
            lo = hi / 1.6
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if m_at(mid) - m0 > TARGET_DELTA:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-4 * max(1.0, hi):
                    break
            eps_star = 0.5 * (lo + hi)
            achieved_home = m_at(eps_star) - m0
            rows.append(dict(ctx="+".join(ctx), gain=gain, cos=cos_c,
                             eps_star=eps_star, hnorm=state_norms[ctx],
                             home_delta=achieved_home))
        return rows

    rows_lev = run_direction(d_bar, "lever")
    rows_rnd = run_direction(d_rand, "random")

    # transfer matrix: dose from ctx A applied at ctx B (same direction d_bar)
    ok = [r for r in rows_lev if r.get("eps_star")]
    transfer = []
    rng = np.random.default_rng(3)
    pairs = [(a, b) for a in ok for b in ok if a["ctx"] != b["ctx"]]
    idx = rng.choice(len(pairs), size=min(300, len(pairs)), replace=False)
    for k in idx:
        a, b = pairs[int(k)]
        b_row = b
        # recompute achieved delta at B with foreign dose
        ctx_b = tuple(b["ctx"].split("+"))
        ctx_ids = list(ctx_b) + [vocab[0]]
        suit = ctx_b[0][0]
        legal = [f"{suit}{r}" for r in ("2", "3", "4", "5") if f"{suit}{r}" not in ctx_b]
        lg0 = forward_site(ctx_ids, site)
        top, alt = top_alt_of(lg0, legal)
        marg = margin_fn(ctx_ids, top, alt)
        m0 = float(marg())
        with torch.no_grad():
            mb = float(marg(eps=a["eps_star"], dvec=d_bar))
        transfer.append(dict(delta=mb - m0, target=TARGET_DELTA,
                             ctx_from=a["ctx"], ctx_to=b["ctx"]))

    # gauge summary ----------------------------------------------------------
    eps_ok = [r["eps_star"] for r in rows_lev if r.get("eps_star")]
    eps_rnd = [r["eps_star"] for r in rows_rnd if r.get("eps_star")]
    dlt = np.array([t["delta"] for t in transfer])
    summ = dict(
        site=site,
        n_ctx=len(CTX),
        lever=dict(
            eps_med=float(np.median(eps_ok)),
            eps_spread=float(np.max(eps_ok) / max(np.min(eps_ok), 1e-12)),
            n_unreachable=sum(1 for r in rows_lev if not r.get("eps_star")),
            gain_sign_consistent=bool(np.all([r["gain"] < 0 for r in rows_lev])),
        ),
        random_ctrl=dict(
            eps_spread=(float(np.max(eps_rnd) / max(np.min(eps_rnd), 1e-12))
                        if eps_rnd else None),
            n_unreachable=sum(1 for r in rows_rnd if not r.get("eps_star")),
            frac_negative_gain=float(np.mean([r["gain"] < 0 for r in rows_rnd])),
        ),
        angles_vs_gain=dict(
            spearman_cos_gain=float(__import__("scipy.stats", fromlist=["spearmanr"])
                                    .spearmanr([r["cos"] for r in rows_lev],
                                               [-r["gain"] for r in rows_lev])[0])
            if len(rows_lev) > 2 else None,
        ),
        transfer=dict(
            n=len(dlt),
            med_abs_err=float(np.median(np.abs(dlt - TARGET_DELTA))),
            frac_sign_flip=float(np.mean(np.sign(dlt) != np.sign(TARGET_DELTA))),
            frac_overshoot_gt2x=float(np.mean(np.abs(dlt) > 2.0)),
        ),
    )
    results[site] = dict(summary=summ, rows_lever=rows_lev,
                         rows_random=rows_rnd, transfer_sample=transfer[:40])

print(json.dumps({s: results[s]["summary"] for s in results}, indent=2))
json.dump(results, open("/tmp/opencode/euclid_hammer/results.json", "w"), indent=1)
