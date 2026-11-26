#!/usr/bin/env python3
"""Analyses on the saved rankings of the held-back run (PLAN.md, part A). Exploratory; no selector is run.

  readouts.py BUNDLE        writes results/readouts/<bundle>/r<r>.npz for every replicate of the bundle:
    allfeat                 TEST accuracy of the L1 1-NN with all the features (A1)
    rand_order, rand_accT, rand_cv (20, K), rand_nq      the 20 random rankings, by the frozen curve functions (A2)
    names                   the rankings evaluated: registered filters, added selectors, rand0..rand4
    length (n,)             the length of each list
    acc (n, 4, 6)           TEST accuracy; classifiers CLASSIFIERS x sizes SIZES (a shorter list is used whole) (A3)
    check (n,)              True where the L1 1-NN recomputed here equals the saved curve at every size
The splits, the z-score, the folds and the queries are those of competitors/run_heldback.py (frozen, read-only)."""
from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import added as A                         # sets the paths of the frozen modules and the GPU cap
import harness as H                       # noqa: E402  (frozen)
import duel                               # noqa: E402  (frozen)
import tourney as T                       # noqa: E402  (frozen)
import torch                              # noqa: E402

HERE = Path(__file__).resolve().parent
HB = Path(os.environ.get("PB_HB", HERE.parent / "heldback"))      # PLAN.md part C: PB_HB=thesis_hb, PB_TAG=thesis
TAG = os.environ.get("PB_TAG", "heldback")
RES = HERE / "results"
OUT = RES / ("readouts" if TAG == "heldback" else f"readouts_{TAG}")
DEV = A.DEV
SIZES = (5, 10, 20, 40, 60, 120)
CLASSIFIERS = ("L1 1-NN", "L2 1-NN", "L1 5-NN", "LDA")
KNN = 5
N_RANDOM, N_RANDOM_READ = 20, 5
FILTERS = [n for n, (_, kind) in A.Z.SELECTORS.items() if kind == "rank"]            # the 19 registered filters


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def f32(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=DEV)


def all_features(Xtr, ytr, Xte, yte, block=512, rows=2000):
    """L1 1-NN with every feature: distances summed block by block in 32-bit floats; nearest = first minimum."""
    yt = torch.as_tensor(ytr, device=DEV)
    pred = []
    for a in range(0, len(yte), rows):
        D = torch.zeros(min(rows, len(yte) - a), len(ytr), device=DEV)
        for b in range(0, Xtr.shape[1], block):
            D += torch.cdist(f32(Xte[a:a + rows, b:b + block]), f32(Xtr[:, b:b + block]), p=1)
        pred.append(yt[D.argmin(1)].cpu().numpy())
    return float((np.concatenate(pred) == yte).mean())


def lda(xtr, ytr, xte, yte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(xtr, ytr)
        return float((m.predict(xte) == yte).mean())


def readouts(order, Xtr, ytr, Xte, yte):
    """acc (4, 6): the four classifiers after min(size, len(order)) features of `order`."""
    order = [int(j) for j in order]
    L = len(order)
    xq, xg = f32(Xte[:, order]), f32(Xtr[:, order])
    yq, yg = torch.as_tensor(yte, device=DEV), torch.as_tensor(ytr, device=DEV)
    D1 = torch.zeros(xq.shape[0], xg.shape[0], device=DEV)
    D2 = torch.zeros_like(D1)
    diff = torch.empty_like(D1)
    acc = np.full((len(CLASSIFIERS), len(SIZES)), np.nan)
    hit = lambda pred: float((pred == yq).float().mean())                   # noqa: E731
    j = 0
    for i, k in enumerate(SIZES):
        stop = min(k, L)
        while j < stop:                                 # one feature at a time, as the frozen stopping.nn_curve does
            torch.sub(xq[:, j, None], xg[None, :, j], out=diff)
            D2.addcmul_(diff, diff)
            diff.abs_()
            D1 += diff
            j += 1
        acc[0, i] = hit(yg[D1.argmin(1)])
        acc[1, i] = hit(yg[D2.argmin(1)])
        nb = yg[D1.topk(min(KNN, xg.shape[0]), largest=False).indices]       # labels of the nearest rows, nearest first
        cnt = (nb[:, :, None] == nb[:, None, :]).sum(2)
        first = (cnt == cnt.max(1, keepdim=True).values).float().argmax(1)   # top count; ties: the nearest neighbour's class
        acc[2, i] = hit(nb.gather(1, first[:, None])[:, 0])
        acc[3, i] = lda(Xtr[:, order[:stop]], ytr, Xte[:, order[:stop]], yte)
    del D1, D2, diff, xq, xg
    return acc


def curves_cols(order, Xtr, ytr, Xte, yte, folds, q, seed):
    """harness.curves on the columns of `order` only (the same numbers; keeps the GPU memory small on wide banks)."""
    order = [int(j) for j in order]
    return H.curves(list(range(len(order))), Xtr[:, order], ytr, Xte[:, order], yte, folds, q=q, seed=seed)


def run(bundle):
    z = np.load(HB / "data" / f"{bundle}.npz")
    X, y = z["X"], z["y"].astype(np.int64)
    d = X.shape[1]
    K = min(120, d)
    for r in range(int(z["n_reps"])):
        out = OUT / bundle / f"r{r}.npz"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        tr, te = z[f"tr_{r}"], z[f"te_{r}"]
        ms = duel.zfit(X[tr])
        Xtr, Xte = duel.zapply(X[tr], ms), duel.zapply(X[te], ms)
        ytr, yte = y[tr], y[te]
        groups = z["groups"][tr] if "groups" in z.files else None
        folds = duel.cv_folds(ytr, groups, seed=r)
        q = duel.queries(len(ytr), r) if len(ytr) > 2500 else None
        res = {"allfeat": np.array(all_features(Xtr, ytr, Xte, yte))}
        ro, ra, rc = [], [], []
        for draw in range(N_RANDOM):
            order = np.random.default_rng(100000 + 1000 * r + draw).permutation(d)[:K]
            accT, cv, nq = curves_cols(order, Xtr, ytr, Xte, yte, folds, q, r)
            ro.append(order); ra.append(accT); rc.append(cv)
        res.update(rand_order=np.array(ro), rand_accT=np.array(ra), rand_cv=np.array(rc), rand_nq=np.array(nq))
        T.E.free()
        lists, saved = {}, {}
        for name in FILTERS:
            f = HB / "results" / bundle / f"r{r}" / f"{name}.npz"
            if f.exists():
                with np.load(f) as s:
                    lists[name], saved[name] = s["order"], s["accT"]
        for name in A.SELECTORS:
            f = RES / TAG / bundle / f"r{r}" / f"{name}.npz"
            if f.exists():
                with np.load(f) as s:
                    lists[name], saved[name] = s["order"], s["accT"]
        for draw in range(N_RANDOM_READ):
            lists[f"rand{draw}"], saved[f"rand{draw}"] = ro[draw], ra[draw]
        names = list(lists)
        acc = np.stack([readouts(lists[n], Xtr, ytr, Xte, yte) for n in names])
        check = np.array([all(acc[i, 0, s] == saved[n][min(k, len(lists[n])) - 1] for s, k in enumerate(SIZES))
                          for i, n in enumerate(names)])
        res.update(names=np.array(names), length=np.array([len(lists[n]) for n in names]), acc=acc, check=check)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **res)
        os.replace(tmp, out)
        T.E.free()
        log(f"{bundle} r{r}: all features {res['allfeat'] * 100:.2f}; {len(names)} rankings; L1 1-NN check "
            f"{int(check.sum())}/{len(check)}{'' if check.all() else '  MISMATCH: ' + ','.join(n for n, c in zip(names, check) if not c)}"
            f" ({time.time() - t0:.0f} s, {DEV})")


if __name__ == "__main__":
    head = (HB / "PROTOCOL.md").read_text().splitlines()
    assert any(line.startswith("**STATUS: FINAL") for line in head[:5]), "the held-back protocol is not FINAL"
    assert "STATUS: FIXED" in (HERE / "PLAN.md").read_text()[:400], "exploratory/PLAN.md is not fixed"
    run(sys.argv[1])
