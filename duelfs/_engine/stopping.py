#!/usr/bin/env python3
"""Stopping study for v1 (memo 17): when should the list stop? Development data, TRAIN and part A only.

For every replicate the v1 path is followed up to KMAX features with DECOYS among the candidates: copies of the TRAIN
features whose rows are shuffled (one shuffle for the whole block, so the decoys keep their mutual correlations and lose
every link with the classes and with the selected features). A decoy is scored exactly like a real candidate and is never
taken. At every step the trace keeps the score of the feature taken, the best decoy score and some quantiles, the
in-sample pair error, the L1 1-NN accuracy on part A (to judge the rules; no rule reads it) and the accuracy of the
L1 1-NN in cross-validation on the group folds of TRAIN (for the classifier-based rules).

Usage: stopping.py trace [--cfg CFG ...] [--nested]     writes out/<cfg>/r<rep>/stop_v1.npz
       stopping.py table                                 the rules compared on part A"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

from . import tourney as T

KMAX = 120          # length of the path that is traced (or all the features when there are fewer)
NDEC = 3000         # number of decoys: all the features up to this size, a random subset beyond
DEV = T.DEV
SP = {**T.DEFAULT, **T.V1}


def nn_curve(xq, yq, xg, yg, order, valid=None):
    """Accuracy of the L1 1-NN after 1, 2, ... features of order (the L1 distance is a sum over the features).
    valid (nq, ng): which gallery rows a query may use (cross-validation on folds)."""
    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)          # noqa: E731
    xq, xg = f32(xq), f32(xg)
    yq, yg = torch.as_tensor(np.asarray(yq), device=DEV), torch.as_tensor(np.asarray(yg), device=DEV)
    bad = None if valid is None else ~torch.as_tensor(valid, device=DEV)
    D = torch.zeros(xq.shape[0], xg.shape[0], device=DEV)
    acc = []
    for j in order:
        D += (xq[:, j, None] - xg[None, :, j]).abs()
        Dm = D if bad is None else D.masked_fill(bad, float("inf"))
        acc.append(float((yg[Dm.argmin(1)] == yq).float().mean()))
    return np.array(acc)


def path(x, y, fold, grouped, K, decoys=None):
    """The v1 path on (x, y). decoys (n, m) or None. Returns the order and the trace of the scores."""
    d = x.shape[1]
    xx = x if decoys is None else np.concatenate([x, decoys], 1)
    sc = T.Pair(T.Stats(xx, y, fold=fold, grouped=grouped, ridge=SP["ridge"]), SP)
    tr = {k: [] for k in ("best", "second", "dmax", "dq999", "dq99", "dq95", "dmed", "nabove", "nabove99", "J", "Jh1", "Jh5", "open1")}
    gain = lambda j: torch.cat([sc.gains(pp, torch.tensor([int(j)], device=DEV))[:, 0] for pp in sc._chunks(sc.all, 1)])     # noqa: E731
    Dh1 = torch.zeros(sc.st.P, dtype=T.F64, device=DEV)            # honest accounts: the gain of the feature taken minus the
    Dh5 = torch.zeros(sc.st.P, dtype=T.F64, device=DEV)            # gain of the best decoy (or of the 5 best) on the same pair
    for _ in range(K):
        s = sc.scores()
        sr = s[:d]
        cand = np.flatnonzero(np.isfinite(sr))
        if cand.size == 0:
            break
        j = T._argmax_low(sr[cand], cand)
        tr["best"].append(sr[j])
        tr["second"].append(np.partition(sr[cand], -2)[-2] if cand.size > 1 else np.nan)
        tr["J"].append(float(T.psi(sc.D, SP["sat"], True).mean()))
        if decoys is not None:
            sd = s[d:]
            sd = sd[np.isfinite(sd)]
            q = np.quantile(sd, [0.999, 0.99, 0.95, 0.5])
            tr["dmax"].append(sd.max()); tr["dq999"].append(q[0]); tr["dq99"].append(q[1]); tr["dq95"].append(q[2]); tr["dmed"].append(q[3])
            tr["nabove"].append(int((sr[cand] > sd.max()).sum())); tr["nabove99"].append(int((sr[cand] > q[1]).sum()))
            top = d + np.argsort(-np.where(np.isfinite(s[d:]), s[d:], -np.inf))[:5]
            gd = torch.stack([gain(t) for t in top])
            gr = gain(j)
            Dh1 += gr - gd[0]
            Dh5 += gr - gd.mean(0)
            e1 = T.psi(Dh1.clamp_min(0), SP["sat"], True)
            tr["Jh1"].append(float(e1.mean())); tr["Jh5"].append(float(T.psi(Dh5.clamp_min(0), SP["sat"], True).mean()))
            tr["open1"].append(int((e1 > 0.01).sum()))
        sc.add(j)
    order = [int(j) for j in sc.order]
    del sc
    T.E.free()
    return order, {k: np.array(v) for k, v in tr.items() if v}


def trace(cfg, rep, nested=False):
    ctx = T.Ctx(cfg, rep)
    R = ctx.R
    f = ctx.dir / "stop2_v1.npz"
    if f.exists() and not (nested and "nest" not in np.load(f).files):
        return
    t0 = time.time()
    x, y = np.asarray(R.xt, np.float64), np.asarray(R.yt)
    n, d = x.shape
    K = min(KMAX, d)
    rng = np.random.default_rng(1000 + rep)
    cols = np.arange(d) if d <= NDEC else np.sort(rng.choice(d, NDEC, replace=False))
    order, tr = path(x, y, R.fold_g, R.grouped, K, decoys=x[rng.permutation(n)][:, cols])
    out = dict(order=np.array(order), ndec=np.array(len(cols)), **tr)
    out["accA"] = nn_curve(R.xa, R.ya, R.xt, R.yt, order)
    out["fullA"] = np.array(T.l1_acc(*(torch.as_tensor(np.asarray(a), dtype=torch.float32 if a.ndim == 2 else None, device=DEV)
                                       for a in (R.xa, R.ya, R.xt, R.yt))))
    q = np.arange(n) if n <= 3000 else R.q                         # queries of the cross-validation on TRAIN
    fold = np.asarray(R.fold_g)
    out["cv"] = nn_curve(x[q], y[q], x, y, order, valid=fold[q][:, None] != fold[None, :])
    if nested:                                                     # honest version: the selection is redone without each fold
        cur, w = [], []
        for k in np.unique(fold):
            tr_k, te_k = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            if len(np.unique(y[tr_k])) < len(np.unique(y)):
                continue
            o_k, _ = path(x[tr_k], y[tr_k], fold[tr_k], R.grouped, K)
            c = nn_curve(x[te_k], y[te_k], x[tr_k], y[tr_k], o_k)
            cur.append(np.pad(c, (0, K - len(c)), constant_values=c[-1]))
            w.append(len(te_k))
        if cur:
            out["nest"] = np.average(np.array(cur), axis=0, weights=w)
            out["nest_folds"] = np.array(cur)
    np.savez(f, **out)
    same = ""
    g = ctx.dir / "v1.npz"
    if g.exists():
        st = [int(v) for v in np.load(g)["sets"][4] if v >= 0]
        same = f"; first {min(len(st), K)} = stored v1: {order[:len(st)] == st[:K]}"
    k0 = next((i for i in range(len(order)) if tr["dmax"][i] >= tr["best"][i]), len(order))
    print(f"[{time.strftime('%H:%M:%S')}] {cfg} r{rep}: K {len(order)}, decoys {len(cols)}, first decoy win at {k0}, A at 20/60/end "
          f"{out['accA'][min(19, K - 1)] * 100:.1f}/{out['accA'][min(59, K - 1)] * 100:.1f}/{out['accA'][-1] * 100:.1f}, all features "
          f"{float(out['fullA']) * 100:.1f}{same}  ({time.time() - t0:.0f} s)", flush=True)
    del ctx
    T.E.free()


DIM = {"lung": 3312, "tox171": 5748, "KTH:classical": 13011, "KATHER:classical": 13011, "USP:classical": 13011}   # where d > NDEC


# ----------------------------------------------------------------------------- the rules
def first(cond, default):
    i = np.flatnonzero(cond)
    return int(i[0]) if i.size else default


def rules(z, d=None):
    """{rule: number of features kept}. A rule reads TRAIN quantities only."""
    K = len(z["order"])
    best, dmax, J, cv = z["best"], z["dmax"], z["J"], z["cv"]
    r = {}
    r["decoy: first win"] = max(1, first(dmax >= best, K))
    r["decoy: 2 wins in a row"] = max(1, first((dmax >= best)[:-1] & (dmax >= best)[1:], K))
    r["decoy: 3rd win"] = max(1, first(np.cumsum(dmax >= best) >= 3, K))
    r["decoy: below the 99.9 % decoy"] = max(1, first(z["dq999"] >= best, K))
    r["decoy: fewer than 5 real above the best decoy"] = max(1, first(z["nabove"] < 5, K))
    if "Jh1" in z:
        r["honest accounts: lowest honest pair error (best decoy)"] = int(np.argmin(z["Jh1"])) + 1
        r["honest accounts: lowest honest pair error (5 best decoys)"] = int(np.argmin(z["Jh5"])) + 1
        r["honest accounts: first step that does not lower it"] = max(1, first(np.diff(z["Jh5"]) >= 0, K - 1) + 1)
    if "nabove99" in z and d is not None:                       # how many real candidates sit above the 99 % decoy level,
        left = d - np.arange(K)                                    # against the 1 % that chance alone would put there
        for m in (1.5, 2.0, 3.0):
            r[f"decoy zone: real above the 99 % decoy < {m:g} x chance"] = max(1, first(z["nabove99"] < m * 0.01 * left, K))
    r["pairs: in-sample pair error below 1e-6"] = max(1, first(J < 1e-6, K))
    r["pairs: in-sample pair error below 1e-9"] = max(1, first(J < 1e-9, K))
    for tau in (0.01, 0.001):
        r[f"elbow: score below {tau:g} x the first score"] = max(1, first(best < tau * best[0], K))
    r["CV on TRAIN: best accuracy"] = int(np.argmax(cv)) + 1
    r["CV on TRAIN: smallest within 1 point of the best"] = first(cv >= cv.max() - 0.01, K - 1) + 1
    if "nest" in z:
        r["nested CV: best accuracy"] = int(np.argmax(z["nest"])) + 1
        r["nested CV: smallest within 1 point of the best"] = first(z["nest"] >= z["nest"].max() - 0.01, K - 1) + 1
    for k in (20, 40, 60):
        r[f"fixed: {k} features"] = min(k, K)
    r["fixed: the whole path (120)"] = K
    r["oracle: best size on part A"] = int(np.argmax(z["accA"])) + 1
    return r


def table():
    D = T.DATA
    per = {}                                                       # rule -> dataset -> [ (acc, k) per configuration ]
    full = {}
    for cfg in D.ALL_CONFIGS:
        ds = cfg.split(":")[0]
        rows = {}
        fu = []
        for rep in range(D.N_REPS[ds]):
            f = T.OUT / cfg.replace(":", "_") / f"r{rep}" / "stop2_v1.npz"
            if not f.exists():
                continue
            z = np.load(f)
            fu.append(float(z["fullA"]))
            for name, k in rules(z, DIM.get(cfg, int(z["ndec"]))).items():
                rows.setdefault(name, []).append((z["accA"][k - 1], k))
        if not rows:
            continue
        full.setdefault(ds, []).append(np.mean(fu))
        for name, v in rows.items():
            per.setdefault(name, {}).setdefault(ds, []).append(np.mean(v, 0))
    ds_all = list(full)
    print(f"Stopping rules for v1 on part A ({len(ds_all)} datasets). Accuracy of the L1 1-NN with the number of features the rule keeps;")
    print("mean over the replicates, the descriptors, then the datasets. 'k' = mean number of features kept.\n")
    print(f"{'rule':50s} {'acc':>6s} {'k':>6s} | " + " ".join(f"{d[:7]:>11s}" for d in ds_all))
    for name, v in per.items():
        a = {d: np.mean(v[d], 0) for d in ds_all if d in v}
        print(f"{name:50s} {np.mean([a[d][0] for d in a]) * 100:6.2f} {np.mean([a[d][1] for d in a]):6.1f} | "
              + " ".join(f"{a[d][0] * 100:5.1f} ({a[d][1]:3.0f})" if d in a else " " * 11 for d in ds_all))
    print(f"{'all features':50s} {np.mean([np.mean(full[d]) for d in ds_all]) * 100:6.2f} {'':6s} | "
          + " ".join(f"{np.mean(full[d]) * 100:5.1f}      " for d in ds_all))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "trace":
        nested = "--nested" in a
        cfgs = a[a.index("--cfg") + 1:] if "--cfg" in a else list(T.DATA.ALL_CONFIGS)
        cfgs = [c for c in cfgs if not c.startswith("--")]
        for cfg in cfgs:
            for rep in range(T.DATA.N_REPS[cfg.split(":")[0]]):
                trace(cfg, rep, nested)
    elif a and a[0] == "table":
        table()
    else:
        print(__doc__)
