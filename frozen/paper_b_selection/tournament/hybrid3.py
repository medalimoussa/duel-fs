#!/usr/bin/env python3
"""Decision 3 of memo 20 (the user's go, 2026-11-16): let the classifier choose among DUEL's candidates.

The classifier is the cross-validated L1 1-NN on TRAIN (group folds; the queries of DUEL's pair check: all TRAIN rows
up to 2,500, else the fixed 2,500). It gets more or less freedom (every list traced to 120 features, then the size
rule B1 on its own cross-validated curve, exactly as for DUEL in memo 20):
  duel     m = 1: DUEL itself (out/<cfg>/r<rep>/duel120.npz, not recomputed)
  h3/h5/h10  at every single-feature step, DUEL's 3 / 5 / 10 best candidates are scored by the classifier and the most
           accurate is taken (ties: DUEL's order). Pair starts unchanged.
  h5z      as h5, but DUEL's own pick is replaced only when the classifier prefers another one by a paired z > 2.
  h5f10    as h5 during the first 10 steps, DUEL afterwards.
  wpool    the user's proposal: a forward wrapper (the same classifier) restricted to DUEL's 120-feature list.
  wpoolB1  the same wrapper restricted to the subset DUEL keeps (its B1 size).

Rule declared before the run (2026-11-16): a variant replaces DUEL if, with rule B1, it gains at least +0.5 on the
board (part A, mean over the 9 datasets, the 3 descriptors of an image dataset averaged first) and loses no more than
1.5 points on any dataset. Otherwise DUEL stays a filter (cheaper, simpler). The accuracy at 5 features is reported
too (the cases that motivated the idea), but it does not decide.
Output: out/<cfg>/r<rep>/hyb_<name>.npz (order, accA, cv, nq, starts, secs).
Usage: hybrid3.py [--only h3,h5,...] [cfg ...]        hybrid3.py --table"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

import pairstart as PS
import stopping as S
import tourney as T

D = T.DATA
DEV, F64 = T.DEV, T.F64
KTR = 120
SPEC = {"h3": dict(m=3), "h5": dict(m=5), "h10": dict(m=10), "h5z": dict(m=5, z=2.0), "h5f10": dict(m=5, first=10)}
POOL = ("wpool", "wpoolB1")
ALL = list(SPEC) + list(POOL)
LAB = {"duel": "DUEL (m = 1)", "h3": "top 3 each step", "h5": "top 5 each step", "h10": "top 10 each step",
       "h5z": "top 5, override only if z > 2", "h5f10": "top 5, first 10 steps", "wpool": "wrapper in DUEL's 120 list",
       "wpoolB1": "wrapper in DUEL's B1 subset"}


def acc_many(cv, cols, max_bytes=1.2e9):
    """Per-query correctness (len(cols), nq) of the cross-validated L1 1-NN after adding each column to cv's set."""
    nq, ng = cv.Dist.shape
    ch = max(1, int(max_bytes // (nq * ng * 4 * 3)))
    out = []
    for a in range(0, len(cols), ch):
        c = torch.as_tensor(np.asarray(cols[a:a + ch], np.int64), device=DEV)
        Dm = cv.Dist[None] + (cv.xq[:, c].T[:, :, None] - cv.xg[:, c].T[:, None, :]).abs()
        Dm.masked_fill_(cv.bad[None], float("inf"))
        out.append((cv.yg[Dm.argmin(2)] == cv.yq[None]).double())
        del Dm
    return torch.cat(out)


def acc_many_fast(cv, cols, L=128, max_bytes=4e8):
    """acc_many() from the L nearest valid gallery rows of each query under the current distances (exact).
    Adding a feature only increases L1 distances, so a query's new nearest row lies among its L current nearest
    whenever the new minimum there is below the (L+1)-th current distance; the other queries are computed in full.
    Ties go to the lowest gallery index, as torch.argmin does in acc_many()."""
    nq, ng = cv.Dist.shape
    if ng <= 2 * L:
        return acc_many(cv, cols)
    Dm = cv.Dist.masked_fill(cv.bad, float("inf"))
    vals, idx = torch.topk(Dm, L + 1, dim=1, largest=False)
    t, vals, idx = vals[:, L], vals[:, :L].contiguous(), idx[:, :L].contiguous()
    ch = max(1, int(max_bytes // (nq * L * 4 * 4)))
    out = []
    for a in range(0, len(cols), ch):
        c = torch.as_tensor(np.asarray(cols[a:a + ch], np.int64), device=DEV)
        Dn = vals[None] + (cv.xq[:, c].T[:, :, None] - cv.xg[:, c].T[:, idx]).abs()      # (k, nq, L)
        m = Dn.min(2).values
        best = torch.where(Dn == m[..., None], idx[None].expand_as(Dn), ng).min(2).values
        cor = (cv.yg[best.clamp(max=ng - 1)] == cv.yq[None]).double()
        bad = ~(m < t[None])
        for k in torch.nonzero(bad.any(1)).flatten().tolist():
            qs = torch.nonzero(bad[k]).flatten()
            j = int(c[k])
            E = Dm[qs] + (cv.xq[qs, j][:, None] - cv.xg[None, :, j]).abs()
            cor[k, qs] = (cv.yg[E.argmin(1)] == cv.yq[qs]).double()
        out.append(cor)
        del Dn
    return torch.cat(out)


def pick_fn(cv, m, z=None, first=None):
    """The classifier's choice among DUEL's m best single candidates (DUEL's order breaks ties)."""
    def pick(s, cand, j, t):
        if m <= 1 or (first is not None and t >= first):
            return j
        top = cand[np.lexsort((cand, -s[cand]))[:m]]             # DUEL's order; top[0] == j
        cor = acc_many_fast(cv, top)
        b = int(np.argmax(cor.mean(1).cpu().numpy()))           # first maximum: ties go to DUEL's order
        if z is not None and b != 0:
            dlt = cor[b] - cor[0]
            se = float(dlt.std()) / np.sqrt(len(dlt))
            if not float(dlt.mean()) > z * max(se, 1e-12):
                b = 0
        return int(top[b])
    return pick


def wrapper_pool(cv, pool):
    """Forward wrapper on the classifier's accuracy, restricted to pool (given in DUEL's order, which breaks ties)."""
    rest, order = [int(v) for v in pool], []
    while rest:
        b = int(np.argmax(acc_many_fast(cv, rest).mean(1).cpu().numpy()))
        j = rest.pop(b)
        order.append(j)
        cv.add(j)
    return order


def b1_size(z, nq):
    cv = z["cv"]
    best = float(cv.max())
    se = np.sqrt(best * (1 - best) / nq)
    return int(np.flatnonzero(cv >= best - se)[-1]) + 1


def run(cfg, rep, names):
    ctx = T.Ctx(cfg, rep)
    todo = [n for n in names if not (ctx.dir / f"hyb_{n}.npz").exists()]
    if not todo:
        return
    R = ctx.R
    sp = T.V["v2c_fast"]
    q = np.arange(len(R.yt)) if len(R.yt) <= 2500 else R.q                 # the queries of DUEL's pair check
    fold = np.asarray(R.fold_g)
    valid = fold[q][:, None] != fold[None, :]
    x, y = np.asarray(R.xt, np.float64), np.asarray(R.yt)
    q2 = np.arange(len(y)) if len(y) <= 3000 else R.q                       # the queries of the size rule
    valid2 = fold[q2][:, None] != fold[None, :]
    K = min(KTR, R.d)
    duel = np.load(ctx.dir / "duel120.npz")
    screened = None
    for name in todo:
        t0 = time.time()
        cv = PS.CVCheck(R.xt[q], R.yt[q], R.xt, R.yt, valid)
        starts = []
        if name in SPEC:
            sc = T.Pair(ctx.stats(sp["ridge"]), sp)
            if screened is None:
                screened = PS.screened_pairs(sc, sp)
            o = PS.forward_ps(sc, K, sp, cv=cv, pick=pick_fn(cv, **SPEC[name]), screened=screened)
            starts = list(getattr(sc, "pair_starts", []))
            del sc
        else:
            pool = [int(v) for v in duel["order"]]
            if name == "wpoolB1":
                pool = pool[:b1_size(duel, int(duel["nq"]))]
            o = wrapper_pool(cv, pool)
        secs = time.time() - t0
        out = dict(order=np.array(o), accA=S.nn_curve(R.xa, R.ya, R.xt, R.yt, o),
                   cv=S.nn_curve(x[q2], y[q2], x, y, o, valid=valid2), nq=np.array(len(q2)),
                   starts=np.array(starts, np.int64), secs=np.array(secs))
        np.savez(ctx.dir / f"hyb_{name}.npz", **out)
        k = b1_size(out, len(q2))
        a = out["accA"] * 100
        same = sum(int(u == v) for u, v in zip(o, duel["order"]))
        print(f"[{time.strftime('%H:%M:%S')}] {cfg} r{rep} {name}: {len(o)} features, A at 5/20/end "
              f"{a[min(4, len(a) - 1)]:.1f}/{a[min(19, len(a) - 1)]:.1f}/{a[-1]:.1f}, B1 {k} -> {a[k - 1]:.1f} "
              f"(DUEL B1 {b1_size(duel, int(duel['nq']))} -> {duel['accA'][b1_size(duel, int(duel['nq'])) - 1] * 100:.1f}); "
              f"same position as DUEL {same}/{len(o)} ({secs:.0f} s)", flush=True)
        del cv
        T.E.free()
    del ctx
    T.E.free()


def table(names=("duel",) + tuple(ALL)):
    need = {}
    for cfg in D.ALL_CONFIGS:
        need[cfg.split(":")[0]] = need.get(cfg.split(":")[0], 0) + 1
    per = {}                                       # name -> rule -> dataset -> list of per-configuration values
    secs = {}
    for nm in names:
        for cfg in D.ALL_CONFIGS:
            ds = cfg.split(":")[0]
            cur = {}
            for rep in range(D.N_REPS[ds]):
                f = T.OUT / cfg.replace(":", "_") / f"r{rep}" / ("duel120.npz" if nm == "duel" else f"hyb_{nm}.npz")
                if not f.exists():
                    continue
                z = np.load(f)
                a, k = z["accA"] * 100, b1_size(z, int(z["nq"]))
                cur.setdefault("B1", []).append(a[k - 1])
                cur.setdefault("k", []).append(k)
                cur.setdefault("opt", []).append(z["cv"][k - 1] * 100 - a[k - 1])     # CV on TRAIN minus part A
                for n in (5, 10, 20, 60):
                    cur.setdefault(f"@{n}", []).append(a[min(n, len(a)) - 1])
                if "secs" in z.files:
                    secs.setdefault(nm, []).append(float(z["secs"]))
            if cur and len(cur["B1"]) == D.N_REPS[ds]:
                for r, v in cur.items():
                    per.setdefault(nm, {}).setdefault(r, {}).setdefault(ds, []).append(float(np.mean(v)))
    ds_all = [d for d in need if all(len(per.get(nm, {}).get("B1", {}).get(d, [])) == need[d] for nm in names if nm in per)]
    names = [nm for nm in names if nm in per and all(len(per[nm]["B1"].get(d, [])) == need[d] for d in ds_all)]
    val = {nm: {r: {d: float(np.mean(per[nm][r][d])) for d in ds_all} for r in per[nm]} for nm in names}
    L = [f"Decision 3 of memo 20: the classifier chooses among DUEL's candidates. Part A, L1 1-NN accuracy (%), board "
         f"over {len(ds_all)} datasets (complete only). B1 = size rule of DUEL on each list's own CV curve; k = features kept.\n"]
    L.append(f"{'variant':34s} {'B1':>6s} {'k':>4s} {'@5':>6s} {'@10':>6s} {'@20':>6s} {'@60':>6s} {'optim':>6s} | B1 by dataset")
    L.append(f"{'':34s} {'':6s} {'':4s} {'':6s} {'':6s} {'':6s} {'':6s} {'':6s} | " + " ".join(f"{d[:6]:>6s}" for d in ds_all))
    for nm in names:
        v = val[nm]
        L.append(f"{LAB.get(nm, nm):34s} {np.mean(list(v['B1'].values())):6.2f} {np.mean(list(v['k'].values())):4.0f} "
                 + " ".join(f"{np.mean(list(v[f'@{n}'].values())):6.2f}" for n in (5, 10, 20, 60))
                 + f" {np.mean(list(v['opt'].values())):+6.2f} | " + " ".join(f"{v['B1'][d]:6.1f}" for d in ds_all))
    if "duel" in val:
        L.append("\nAgainst DUEL (rule declared before the run: B1 board >= +0.5 and no dataset below -1.5):")
        for nm in names:
            if nm == "duel":
                continue
            dd = np.array([val[nm]["B1"][d] - val["duel"]["B1"][d] for d in ds_all])
            d5 = np.array([val[nm]["@5"][d] - val["duel"]["@5"][d] for d in ds_all])
            w = ds_all[int(np.argmin(dd))]
            ok = dd.mean() >= 0.5 and dd.min() >= -1.5
            from scipy.stats import wilcoxon
            pv = wilcoxon(dd).pvalue if len(dd) >= 5 and np.any(dd != 0) else float("nan")
            L.append(f"  {LAB.get(nm, nm):34s} B1 {dd.mean():+5.2f} (up/down {int((dd > 0.05).sum())}/{int((dd < -0.05).sum())}, "
                     f"worst {dd.min():+5.2f} {w}, p {pv:.2f}); at 5 features {d5.mean():+5.2f} -> {'REPLACES DUEL' if ok else 'not adopted'}")
    L.append("\noptim = cross-validated accuracy on TRAIN minus part A accuracy, at the size kept by B1 (mean over datasets): "
             "how much the list's own CV curve flatters it. More freedom for the classifier should raise it.")
    if secs:
        L.append("Seconds per replicate (GPU for the first runs, CPU after 17:57, so indicative only): "
                 + ", ".join(f"{LAB.get(n, n)} {np.mean(v):.0f}" for n, v in secs.items()))
    txt = "\n".join(L)
    print(txt)
    (T.OUT / "hybrid3_table.txt").write_text(txt + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--table"]:
        table(("duel",) + tuple(args[1].split(",")) if args[1:] else ("duel",) + tuple(ALL))
        sys.exit()
    names = ALL
    if args[:1] == ["--only"]:
        names, args = args[1].split(","), args[2:]
    for cfg in args or D.ALL_CONFIGS:
        for rep in range(D.N_REPS[cfg.split(":")[0]]):
            run(cfg, rep, names)
