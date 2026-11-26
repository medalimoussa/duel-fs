#!/usr/bin/env python3
"""Post-hoc reading (PLAN.md, record of 2026-11-26): is the early closing of DUEL-F's accounts specific to the thesis
bank? The same replay as accounts_replay.py on the registered run: every held-back bundle, replicate 0, the stored
DUEL-F list. No selector is run; nothing is written into heldback/.

Reported per bundle: the number of features after which no class pair has a modelled error above 1 %, and the test
accuracy of the L1 1-NN after 40 and after the whole list (stored curve), for DUEL-F and for Soft-CSFS.
Writes exploratory/HELDBACK_ACCOUNTS.txt and exploratory/values_heldback_accounts.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
X = HERE.parent
PB = X.parent
sys.path.insert(0, str(PB / "tournament"))
sys.path.insert(0, str(HERE))
import duel  # noqa: E402  (frozen; zfit and zapply only)
from accounts_replay import OPEN, replay  # noqa: E402

NUMERICAL = ["gisette", "Prostate_GE", "SMK_CAN_187", "CLL_SUB_111", "GLA-BRA-180", "warpPIE10P", "Carcinom", "Yale", "COIL20", "ORL"]
TEXTURE = [f"{ds}_{b}" for ds in ("TC13", "NB", "STEX", "ALOT") for b in ("classical", "lbp", "resnet")]


def main():
    V, L = {}, ["POST-HOC READING (exploratory; PLAN.md, record of 2026-11-26): the accounts of DUEL-F on the registered run, replicate 0.",
                f"closed = features after which no class pair has a modelled error above {100 * OPEN:g} % ('-' = some pair still open at the end);",
                "test accuracy of the L1 1-NN (%) after 40 features and after the whole list, DUEL-F and Soft-CSFS (stored curves).", "",
                f"{'bundle':16s} {'classes':>7s} {'pairs':>7s} {'list':>4s} {'closed':>6s} | {'DUEL-F 40':>9s} {'end':>6s} {'change':>6s} | {'Soft 40':>7s} {'end':>6s} {'change':>6s}"]
    for b in NUMERICAL + TEXTURE:
        z = np.load(PB / "heldback" / "data" / f"{b}.npz")
        r = np.load(PB / "heldback" / "results" / b / "r0" / "duel_f.npz")
        s = np.load(PB / "heldback" / "results" / b / "r0" / "soft.npz")
        order = [int(v) for v in r["order"]]
        tr = z["tr_0"]
        xa = z["X"][:, order]
        ytr = z["y"].astype(np.int64)[tr]
        xtr = np.asarray(duel.zapply(xa[tr], duel.zfit(xa[tr])), np.float64)
        Dk = replay(xtr, ytr)
        n_open = (norm.cdf(-0.5 * np.sqrt(Dk)) > OPEN).sum(1)
        closed = int(np.argmax(n_open == 0)) + 1 if (n_open == 0).any() else None
        C = int(ytr.max()) + 1
        a, c = 100 * r["accT"].astype(float), 100 * s["accT"].astype(float)
        k40, ks = min(40, len(a)), min(40, len(c))
        V[b] = dict(classes=C, pairs=C * (C - 1) // 2, n_train=int(len(ytr)), length=len(order), closed=closed, open_at_end=int(n_open[-1]),
                    duel_f_40=float(a[k40 - 1]), duel_f_end=float(a[-1]), soft_40=float(c[ks - 1]), soft_end=float(c[-1]), soft_length=len(c))
        L.append(f"{b:16s} {C:7d} {C * (C - 1) // 2:7d} {len(order):4d} {str(closed) if closed else '-':>6s} | {a[k40 - 1]:9.2f} {a[-1]:6.2f} {a[-1] - a[k40 - 1]:+6.2f} | "
                 f"{c[ks - 1]:7.2f} {c[-1]:6.2f} {c[-1] - c[ks - 1]:+6.2f}")
        print(L[-1], flush=True)
    done = [v["closed"] for v in V.values() if v["closed"]]
    L += ["", f"closed before the end of the list on {len(done)} of {len(V)} bundles (after {min(done)} to {max(done)} features); "
              f"mean change of DUEL-F's test accuracy from 40 features to the end: {np.mean([v['duel_f_end'] - v['duel_f_40'] for v in V.values()]):+.2f} points "
              f"(Soft-CSFS {np.mean([v['soft_end'] - v['soft_40'] for v in V.values()]):+.2f})"]
    print(L[-1])
    (X / "values_heldback_accounts.json").write_text(json.dumps(V, indent=1))
    (X / "HELDBACK_ACCOUNTS.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
