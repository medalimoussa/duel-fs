#!/usr/bin/env python3
"""Classifier study of 2026-11-27 (exploratory; PLAN.md, Record entry of that day, D1-D2 and D5): the three closed-form
classifiers of clf.py along the SAVED rankings. No selector is run.

  run_clf.py heldback BUNDLE      -> results/heldback/<bundle>/r<r>.npz, every replicate
  run_clf.py dev [CFG ...]        -> results/dev/<cfg>/r<rep>.npz (part A as test), every replicate

One file per run:
  names (R,), length (R,)        the rankings evaluated and the length of each list
  acc (R, 3, K)                  TEST accuracy of ncm, gnb, lda after 1..K features (nan beyond the length of a list)
  cv  (R, 3, K), nq              cross-validated accuracy of the classifier itself with the registered folds and query
                                 rows: a fold model is fitted on the TRAIN rows of the other folds (nan for the
                                 development variants, which are read in the filter view only)
The splits, the z-score, the folds and the queries are those of the frozen modules (read-only). A finished file is
never recomputed. One thread; the run waits while the processor is hot (guard.py)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(EX))
sys.path.insert(0, str(PB / "paper_ind" / "figures" / "src"))
import added as A                         # noqa: E402  (sets the paths of the frozen modules)
import duel                               # noqa: E402  (frozen)
import tourney as T                       # noqa: E402  (frozen)
import torch                              # noqa: E402
import hb                                 # noqa: E402  (names of the registered selectors)

sys.path.insert(0, str(HERE))
import clf                                # noqa: E402
import guard                              # noqa: E402

torch.set_num_threads(1)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = HERE / "results"
HB = PB / "heldback"
KEEP = json.loads((EX / "results" / "stg_choice.json").read_text())["choice"]        # the STG candidate kept on development data
ADDED = {"ols": "ols", "lassonet": "lassonet", "stg": KEEP}
N_RANDOM = 5
VARIANTS = ["b", "b_g0", "b_g25", "b_g75", "b_glw", "b_nosat", "b_jm", "b_cls", "b_nu0"]   # tournament/tourney.py, family "b"


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def t64(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=DEV)


def curves(order, Xtr, ytr, Xte, yte, folds, q2, C, K, with_cv=True):
    """acc (3, K), cv (3, K): accuracy of ncm, gnb, lda after 1..len(order) features (nan beyond)."""
    o = [int(j) for j in order][:K]
    L = len(o)
    xg, xq = t64(Xtr[:, o]), t64(Xte[:, o])
    yg, yq = torch.as_tensor(ytr, device=DEV), torch.as_tensor(yte, device=DEV)
    acc = np.full((len(clf.NAMES), K), np.nan)
    cv = np.full((len(clf.NAMES), K), np.nan)
    P = clf.predict_all(xg, yg, xq, C)
    for i, n in enumerate(clf.NAMES):
        acc[i, :L] = (P[n] == yq[:, None]).double().mean(0).cpu().numpy()
    if with_cv:
        hits = torch.zeros(len(clf.NAMES), L, dtype=torch.float64, device=DEV)
        fq = folds[q2]
        for f in np.unique(folds):
            qq = q2[fq == f]
            if len(qq) == 0:
                continue
            tr = torch.as_tensor(np.flatnonzero(folds != f), device=DEV)
            qi = torch.as_tensor(qq, device=DEV)
            P = clf.predict_all(xg[tr], yg[tr], xg[qi], C)
            for i, n in enumerate(clf.NAMES):
                hits[i] += (P[n] == yg[qi][:, None]).double().sum(0)
        cv[:, :L] = (hits / len(q2)).cpu().numpy()
    return acc, cv


def evaluate(out, tag, lists, filter_only, Xtr, ytr, Xte, yte, folds, q, K):
    n = len(ytr)
    q2 = np.arange(n) if n <= 3000 else np.asarray(q)                        # as competitors/harness.py, curves()
    C = int(max(ytr.max(), yte.max())) + 1
    t0 = time.time()
    names = list(lists)
    acc, cv = [], []
    for name in names:
        guard.cool(log)
        a, c = curves(lists[name], Xtr, ytr, Xte, yte, folds, q2, C, K, with_cv=name not in filter_only)
        acc.append(a); cv.append(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, names=np.array(names), length=np.array([min(len(lists[x]), K) for x in names]), acc=np.stack(acc),
                 cv=np.stack(cv), nq=np.array(len(q2)), K=np.array(K), classifiers=np.array(clf.NAMES),
                 secs=np.array(time.time() - t0), device=np.array(str(DEV)))
    os.replace(tmp, out)
    i = names.index("duel_f")
    at = lambda k: " / ".join(f"{acc[i][j][min(k, K) - 1] * 100:.1f}" for j in range(3))       # noqa: E731
    log(f"{tag}: {len(names)} rankings; DUEL-F ncm / gnb / lda at 20: {at(20)}, at 60: {at(60)} ({time.time() - t0:.0f} s, {DEV})")


def heldback(bundle):
    head = (HB / "PROTOCOL.md").read_text().splitlines()
    assert any(line.startswith("**STATUS: FINAL") for line in head[:5]), "the held-back protocol is not FINAL"
    assert "2026-11-27 15:55 CET: other classifiers" in (EX / "PLAN.md").read_text(), "the plan of this study is not recorded"
    z = np.load(HB / "data" / f"{bundle}.npz")
    X, y = z["X"], z["y"].astype(np.int64)
    K = min(120, X.shape[1])
    for r in range(int(z["n_reps"])):
        out = OUT / "heldback" / bundle / f"r{r}.npz"
        if out.exists():
            continue
        tr, te = z[f"tr_{r}"], z[f"te_{r}"]                                # exactly as competitors/run_heldback.py
        ms = duel.zfit(X[tr])
        Xtr, Xte = duel.zapply(X[tr], ms), duel.zapply(X[te], ms)
        ytr, yte = y[tr], y[te]
        groups = z["groups"][tr] if "groups" in z.files else None
        folds = duel.cv_folds(ytr, groups, seed=r)
        q = duel.queries(len(ytr), r) if len(ytr) > 2500 else None
        lists = {}
        for name in hb.HYB:                                                # the 19 filters, FCBF, FAST, the wrapper, DUEL-H
            f = HB / "results" / bundle / f"r{r}" / f"{name}.npz"
            if f.exists():
                with np.load(f) as s:
                    lists[name] = s["order"]
        for name, fname in ADDED.items():
            with np.load(EX / "results" / "heldback" / bundle / f"r{r}" / f"{fname}.npz") as s:
                lists[name] = s["order"]
        with np.load(EX / "results" / "readouts" / bundle / f"r{r}.npz") as s:
            for i in range(N_RANDOM):
                lists[f"rand{i}"] = s["rand_order"][i]                       # the random rankings of part A2
        evaluate(out, f"{bundle} r{r}", lists, set(), Xtr, ytr, Xte, yte, folds, q, K)


def dev(cfgs):
    D = T.DATA
    for cfg in cfgs or D.ALL_CONFIGS:
        for rep in range(D.N_REPS[cfg.split(":")[0]]):
            out = OUT / "dev" / cfg.replace(":", "_") / f"r{rep}.npz"
            if out.exists():
                continue
            R = T.RR.Rep(cfg, rep)
            src = PB / "tournament" / "out" / cfg.replace(":", "_") / f"r{rep}"
            K = min(120, R.d)
            lists, filter_only = {}, set()
            for name in hb.HYB:
                f = src / f"comp_{name}.npz"
                if f.exists():
                    with np.load(f) as s:
                        lists[name] = s["order"]
            for name, fname in ADDED.items():
                with np.load(EX / "results" / "dev" / cfg.replace(":", "_") / f"r{rep}" / f"{fname}.npz") as s:
                    lists[name] = s["order"]
            for i in range(N_RANDOM):
                lists[f"rand{i}"] = np.random.default_rng(100000 + 1000 * rep + i).permutation(R.d)[:K]
            for v in VARIANTS:                                              # saved DUEL variants: 60 features, filter view only
                with np.load(src / f"{v}.npz") as s:
                    lists[f"var_{v}"] = s["sets"][-1]
                assert (lists[f"var_{v}"] >= 0).all()
                filter_only.add(f"var_{v}")
            evaluate(out, f"dev {cfg} r{rep}", lists, filter_only, R.xt, R.yt, R.xa, R.ya, np.asarray(R.fold_g), R.q, K)


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "heldback":
        heldback(rest[0])
    elif mode == "dev":
        dev(rest)
    else:
        raise SystemExit(__doc__)
