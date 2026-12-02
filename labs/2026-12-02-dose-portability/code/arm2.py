"""Arm 2: geodesic ruler vs Euclid hammer (v2, sign-consistent).

Margin convention identical to gauge.py throughout:
    margin = logit(top) - logit(alt)   (>0: model prefers top)
TARGET_DELTA = -1.0 nat  (raise alt to least-raised survivor: drop margin by 1)
Population lever d_bar points in the +promote-alt direction (as fit in arm 1).

Two dosing policies at each DESTINATION context:
  EUCLID   : eps* bisected at the foreign HOME context (zero on-site info),
             then applied as-is at the destination.
  GEODESIC : eps = TARGET / gain_dest, gain_dest = d(margin)/d(eps) at eps=0
             under d_bar, from ONE autograd backward AT THE DESTINATION.
             Signed: handles wrong-signed local gain honestly (in that case
             the linear prescription is a negative push along d_bar).
"""
import itertools, json, sys
import numpy as np
import torch

sys.path.insert(0, "/data/workspace/labs/lab-orrery/src")
sys.argv = ["x"]

_exec_src = open("/data/workspace/public/mllabs/labs/2026-12-02-dose-portability/"
                 "code/gauge.py").read().split("# ---- main sweep")[0]
exec(_exec_src)
ARGS = type("A", (), {})()


def ctx_setup(ctx):
    ctx_ids = list(ctx) + [vocab[0]]
    suit = ctx[0][0]
    legal = [f"{suit}{r}" for r in ("2", "3", "4", "5")
             if f"{suit}{r}" not in ctx]
    lg0 = forward_site(ctx_ids, ARGS.site)
    top, alt = top_alt_of(lg0, legal)
    ti, ai = tok[top], tok[alt]

    def margin(eps=0.0):
        with torch.no_grad():
            lg = forward_site(ctx_ids, ARGS.site, eps, d_bar)
            return float(lg[ti] - lg[ai])

    def gain():
        e = torch.tensor(0.0, requires_grad=True)
        lg = forward_site(ctx_ids, ARGS.site, e, d_bar)
        (lg[ti] - lg[ai]).backward()
        return float(e.grad)

    return margin, gain


def solve_eps_home(margin):
    """Doubling + bisection for eps* with margin drop >= TARGET at home.
    Cap mirrors gauge.py: 500 * state norm scale."""
    m0 = margin(eps=0.0)
    lo, hi = 0.0, 0.05
    solved = False
    for _ in range(60):
        if margin(eps=hi) - m0 <= TARGET_DELTA:
            solved = True
            break
        lo = hi
        hi *= 1.6
        if hi > 700.0:
            break
    if not solved:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if margin(eps=mid) - m0 > TARGET_DELTA:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-4 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


for site in ("blk1", "emb"):
    ARGS.site = site
    # population lever, identical recipe to arm 1
    lever_per_ctx = {}
    for ctx in CTX:
        ctx_ids = list(ctx) + [vocab[0]]
        def fwd_with_h(hv, _ids=ctx_ids):
            x = torch.empty(len(_ids), cfg.d_model)
            x[0] = model.anchor
            x[1:] = model.token_emb(torch.tensor([tok[t] for t in _ids[:-1]]))
            x = x + model.pos_emb(torch.arange(len(_ids)))
            for bi, blk in enumerate(model.blocks):
                if SITE_IDX[site] == bi:
                    x = x.clone(); x[-1] = x[-1] + hv
                x, _ = blk(x)
            x = _apply_site_push(x, site, torch.tensor(1.0), hv)
            return model.unembed(model.ln_f(x))[-1]
        lg0 = forward_site(ctx_ids, site)
        suit = ctx[0][0]
        legal = [f"{suit}{r}" for r in ("2", "3", "4", "5")
                 if f"{suit}{r}" not in ctx]
        top, alt = top_alt_of(lg0, legal)
        hv = torch.zeros(cfg.d_model, requires_grad=True)
        lg = fwd_with_h(hv)
        (lg[tok[alt]] - lg[tok[top]]).backward()
        lever_per_ctx[ctx] = hv.grad.detach().clone()
    L = torch.stack([lever_per_ctx[c] / lever_per_ctx[c].norm() for c in CTX]).mean(0)
    d_bar = L / L.norm()

    infos = {c: ctx_setup(c) for c in CTX}

    rows = []
    rng = np.random.default_rng(3)
    pairs = [(a, b) for a in CTX for b in CTX if a != b]
    for k in rng.choice(len(pairs), size=min(300, len(pairs)), replace=False):
        a, b = pairs[int(k)]
        ma, ga = infos[a]
        mb, gb = infos[b]

        eps_euclid = solve_eps_home(ma)  # home calibration, foreign application
        gain_b = gb()                    # ONE destination backward

        m0b = mb(eps=0.0)
        row = dict(home=a[0] + "+" + a[1], dest=b[0] + "+" + b[1],
                   gain_dest=round(gain_b, 6))
        if eps_euclid is None:
            row["euclid"] = None
        else:
            row["euclid"] = round(mb(eps=eps_euclid) - m0b, 6)
        if gain_b == 0.0:
            row["geo"] = None
        else:
            eps_geo = TARGET_DELTA / gain_b
            row["geo"] = round(mb(eps=eps_geo) - m0b, 6)
        rows.append(row)

    for key in ("euclid", "geo"):
        d = np.array([r[key] for r in rows if r[key] is not None])
        n_total = len(rows)
        print(site, key,
              "solved=%d/%d" % (len(d), n_total),
              "med_abs_err=%.3f" % np.median(np.abs(d - TARGET_DELTA)),
              "signflip=%.3f" % np.mean(np.sign(d) != np.sign(TARGET_DELTA)),
              "overshoot2x=%.3f" % np.mean(np.abs(d) > 2.0))
    with open(f"/tmp/opencode/euclid_hammer/arm2_v2_{site}.json", "w") as f:
        json.dump(rows, f, indent=1)
