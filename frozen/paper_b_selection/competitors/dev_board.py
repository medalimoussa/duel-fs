#!/usr/bin/env python3
"""Development check of the competitors (memo 22): every selector of harness.ALL_NAMES on the development test bed,
under the protocol of the held-back run (lists to 120, fixed sizes for filters, size rule B1 for hybrids). Test part =
part A of the development split (where choices were made; nothing here can change DUEL, which is frozen).

Output: tournament/out/<cfg>/r<rep>/comp_<name>.npz (order, secs, accA, cv, nq). DUEL-H reuses duel120.npz.
Usage: dev_board.py [--reps 0] [--only a,b] [cfg ...]       dev_board.py --board"""
from __future__ import annotations

import sys
import time

import numpy as np

import harness as H
import tourney as T

D = T.DATA


def run(cfg, rep, names):
    d = T.OUT / cfg.replace(":", "_") / f"r{rep}"
    todo = [n for n in names if not (d / f"comp_{n}.npz").exists()]
    if not todo:
        return
    R = T.RR.Rep(cfg, rep)
    K = min(120, R.d)
    fold = np.asarray(R.fold_g)
    for name in todo:
        f = d / f"comp_{name}.npz"
        if name == "duel_h":
            z = np.load(d / "duel120.npz")
            np.savez(f, order=z["order"], secs=np.array(np.nan), accA=z["accA"], cv=z["cv"], nq=z["nq"])
            continue
        if name == "jm_class" and not H.jm_class_fits(R.C, R.d):
            print(f"[{time.strftime('%H:%M:%S')}] {cfg} r{rep} {name}: skipped (P x 120 x d does not fit)", flush=True)
            continue
        try:
            order, secs = H.select(name, R.xt, R.yt, fold, K, q=R.q, seed=rep)
        except Exception as ex:                                                  # report and go on
            print(f"[{time.strftime('%H:%M:%S')}] FAILED {cfg} r{rep} {name}: {ex!r}", flush=True)
            T.E.free()
            continue
        accA, cv, nq = H.curves(order, R.xt, R.yt, R.xa, R.ya, fold, q=R.q, seed=rep)
        np.savez(f, order=np.array(order), secs=np.array(secs), accA=accA, cv=cv, nq=np.array(nq))
        b1, amax = H.sizes(cv, nq)
        print(f"[{time.strftime('%H:%M:%S')}] {cfg} r{rep} {name}: {len(order)} features, A at 5/20/{len(order)} "
              f"{accA[min(4, len(accA) - 1)] * 100:.1f}/{accA[min(19, len(accA) - 1)] * 100:.1f}/{accA[-1] * 100:.1f}, "
              f"B1 {b1} -> {accA[b1 - 1] * 100:.1f} ({secs:.0f} s)", flush=True)
        T.E.free()


def board(reps=None):
    """Tables over the 9 development datasets (an image dataset = mean of its banks; a selector is shown on the
    datasets where it ran on every bank and replicate)."""
    from scipy.stats import wilcoxon
    names = H.ALL_NAMES
    per = {}
    for cfg in D.ALL_CONFIGS:
        ds = cfg.split(":")[0]
        rr = range(D.N_REPS[ds]) if reps is None else reps
        for nm in names:
            vals = []
            for rep in rr:
                f = T.OUT / cfg.replace(":", "_") / f"r{rep}" / f"comp_{nm}.npz"
                if not f.exists():
                    break
                z = np.load(f)
                a, cv, nq = z["accA"] * 100, z["cv"], int(z["nq"])
                b1, amax = H.sizes(cv, nq)
                row = {f"@{k}": a[k - 1] if len(a) >= k else np.nan for k in H.FIXED}
                row.update({"fixed": np.mean([a[k - 1] for k in (5, 10, 20, 40, 60) if len(a) >= k]), "B1": a[b1 - 1],
                            "kB1": b1, "max": a[amax - 1], "own": a[-1], "kown": len(a)})
                vals.append(row)
            else:
                if vals:
                    per.setdefault(nm, {}).setdefault(ds, []).append({k: np.mean([v[k] for v in vals]) for k in vals[0]})
    need = {}
    for cfg in D.ALL_CONFIGS:
        need[cfg.split(":")[0]] = need.get(cfg.split(":")[0], 0) + 1
    val = {nm: {ds: {k: np.mean([c[k] for c in v]) for k in v[0]} for ds, v in dd.items() if len(v) == need[ds]}
           for nm, dd in per.items()}
    ds_all = [ds for ds in need if "duel_h" in val and ds in val["duel_h"] and "duel_f" in val and ds in val["duel_f"]]
    L = [f"Development check of the competitors (part A; datasets with every bank and replicate: {', '.join(ds_all)})\n"]
    for title, key, ref in (("FILTERS: mean accuracy at 5, 10, 20, 40, 60 features", "fixed", "duel_f"),
                            ("HYBRIDS: accuracy at the size of rule B1 (same CV for all)", "B1", "duel_h")):
        L.append(title)
        L.append(f"{'selector':12s} {'mean':>6s} {'vs ref':>7s} {'up/dn':>6s} {'p':>5s} {'k':>4s} | " + " ".join(f"{d[:6]:>6s}" for d in ds_all))
        rows = []
        for nm in names:
            if nm not in val or not all(d in val[nm] for d in ds_all):
                continue
            a = np.array([val[nm][d][key] for d in ds_all])
            r0 = np.array([val[ref][d][key] for d in ds_all])
            dd = a - r0
            p = wilcoxon(dd).pvalue if nm != ref and np.any(dd != 0) else float("nan")
            k = np.mean([val[nm][d]["kB1"] for d in ds_all]) if key == "B1" else np.nan
            rows.append((a.mean(), f"{nm:12s} {a.mean():6.2f} {dd.mean():+7.2f} {int((dd > 0.05).sum()):3d}/{int((dd < -0.05).sum()):<2d} "
                                   f"{p:5.2f} {k:4.0f} | " + " ".join(f"{v:6.1f}" for v in a)))
        L += [r for _, r in sorted(rows, key=lambda t: -t[0])]
        L.append("")
    txt = "\n".join(L)
    print(txt)
    (T.OUT / "competitors_dev_board.txt").write_text(txt + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--board"]:
        board()
        sys.exit()
    reps, names = None, H.ALL_NAMES
    while args and args[0].startswith("--"):
        if args[0] == "--reps":
            reps, args = [int(v) for v in args[1].split(",")], args[2:]
        elif args[0] == "--only":
            names, args = args[1].split(","), args[2:]
    for cfg in args or D.ALL_CONFIGS:
        for rep in (reps if reps is not None else range(D.N_REPS[cfg.split(":")[0]])):
            run(cfg, rep, names)
