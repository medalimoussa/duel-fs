#!/usr/bin/env python3
"""Memo 19, item B: size rule of DUEL, on the stored v1 traces (out/<cfg>/r<rep>/stop2_v1.npz; lists to 120 features).

Rules declared in memo 19 before this script was run (nothing else is tried):
  current : the size with the best cross-validated L1 1-NN accuracy on TRAIN (group folds; memo 18)
  B1      : the LARGEST size whose cross-validated accuracy is within one binomial standard error of the best,
            SE = sqrt(a (1 - a) / n_q), a = best cross-validated accuracy, n_q = number of cross-validation queries
            (all TRAIN rows when there are at most 3,000, else 2,500: stopping.trace)
  B2      : the largest size within 0.5 point of the best
Decision (memo 19): a rule replaces 'current' if it gains on the board without madelon and loses no more than 1.5
points on any dataset. Part A judges. Board = mean over datasets (the 3 descriptors of an image dataset averaged first).
Usage: size_rule.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rethink"))
import data as DATA  # noqa: E402

OUT = HERE / "out"


def nq_of(cfg, rep):
    D = DATA.load(cfg)
    n = len(D["reps"][rep][0])
    return n if n <= 3000 else 2500


def rules(z, nq):
    a, cv = z["accA"] * 100, z["cv"]
    K = len(a)
    best = float(cv.max())
    se = np.sqrt(best * (1 - best) / nq)
    k = {"fixed 60": min(60, K) - 1,
         "current: CV best": int(np.argmax(cv)),
         "B1: largest within 1 SE": int(np.flatnonzero(cv >= best - se)[-1]),
         "B2: largest within 0.5 point": int(np.flatnonzero(cv >= best - 0.005)[-1]),
         "oracle (best size on part A)": int(np.argmax(a))}
    return {r: (a[i], i + 1) for r, i in k.items()} | {"all features": (float(z["fullA"]) * 100, 0)}


def main():
    per = {}                                          # rule -> dataset -> list of per-configuration (acc, k)
    for cfg in DATA.ALL_CONFIGS:
        ds = cfg.split(":")[0]
        cur = {}
        for rep in range(DATA.N_REPS[ds]):
            f = OUT / cfg.replace(":", "_") / f"r{rep}" / "stop2_v1.npz"
            if not f.exists():
                continue
            for r, v in rules(np.load(f), nq_of(cfg, rep)).items():
                cur.setdefault(r, []).append(v)
        for r, v in cur.items():
            per.setdefault(r, {}).setdefault(ds, []).append((np.mean([x[0] for x in v]), np.mean([x[1] for x in v])))
            per.setdefault(r + " [cfg]", {})[cfg] = (np.mean([x[0] for x in v]), np.mean([x[1] for x in v]))
    ds_all = list(per["fixed 60"])
    acc = {r: {d: np.mean([x[0] for x in per[r][d]]) for d in ds_all} for r in per if not r.endswith("[cfg]")}
    kk = {r: {d: np.mean([x[1] for x in per[r][d]]) for d in ds_all} for r in per if not r.endswith("[cfg]")}
    print("Item B: size rules on the stored v1 traces, part A, L1 1-NN accuracy (%); k = features kept\n")
    print(f"{'rule':30s} {'board':>6s} {'no mad':>6s} {'k':>4s} | " + " ".join(f"{d[:6]:>11s}" for d in ds_all))
    for r in acc:
        m = np.mean(list(acc[r].values()))
        m2 = np.mean([acc[r][d] for d in ds_all if d != "madelon"])
        k = np.mean([kk[r][d] for d in ds_all])
        print(f"{r:30s} {m:6.2f} {m2:6.2f} {k:4.0f} | " + " ".join(f"{acc[r][d]:5.1f}/{kk[r][d]:4.0f} " for d in ds_all))
    print("\nAgainst the current rule (decision of memo 19: gain without madelon, no dataset below -1.5):")
    for r in ("B1: largest within 1 SE", "B2: largest within 0.5 point", "fixed 60"):
        dd = np.array([acc[r][d] - acc["current: CV best"][d] for d in ds_all])
        dd2 = np.array([acc[r][d] - acc["current: CV best"][d] for d in ds_all if d != "madelon"])
        worst = ds_all[int(np.argmin(dd))]
        ok = dd2.mean() > 0 and dd.min() >= -1.5
        print(f"  {r:30s} board {dd.mean():+5.2f}, without madelon {dd2.mean():+5.2f}, up/down {int((dd > 0.05).sum())}/{int((dd < -0.05).sum())}, "
              f"worst {dd.min():+5.2f} ({worst}) -> {'KEPT' if ok else 'not kept'}")
    print("\nBy configuration (accuracy / features kept):")
    cfgs = DATA.ALL_CONFIGS
    print(f"{'rule':30s} " + " ".join(f"{c.replace(':', '_')[:10]:>10s}" for c in cfgs))
    for r in ("fixed 60", "current: CV best", "B1: largest within 1 SE", "B2: largest within 0.5 point", "oracle (best size on part A)"):
        v = per[r + " [cfg]"]
        print(f"{r:30s} " + " ".join(f"{v[c][0]:5.1f}/{v[c][1]:4.0f}" for c in cfgs))


if __name__ == "__main__":
    main()
