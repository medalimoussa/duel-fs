#!/usr/bin/env python3
"""The thesis bank for the paper (PLAN.md, record of 2026-11-20 22:10): the registered treatment and "protocol T".

Reads the rankings saved on the six thesis bundles (thesis_hb/results/<bundle>/r0/<selector>.npz; DUEL-F, DUEL-H,
trace-SFS, CSFS, Soft-CSFS). No selector is run.

Registered treatment (from the saved curves): TEST accuracy of the L1 1-NN after 5, 10, 20, 40, 60, 120 features, their
mean over 5 to 60 (filter view), and at the size of rule B1 (hybrid view).
Protocol T (the thesis, section 3.5.4 and chapter 4): for i = 1 .. min(100, length), accuracy of the L2 1-NN in a
stratified 3-fold cross-validation of TRAIN repeated 10 times (whole source images kept together where the bundle has
them); size = first maximum of the mean over the 30 folds; TEST with the L1 1-NN at that size (saved curve) and with the
L2 1-NN (computed here). Features standardised with the TRAIN statistics; nearest neighbour = first minimum.

Writes exploratory/values_thesis_paper.json and exploratory/THESIS_BANK_PAPER.txt."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0, str(X.parent / "tournament"))
import duel  # noqa: E402  (frozen; zfit and zapply only)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BUNDLES = [("TC13_thesis", "Outex-TC13"), ("NB_thesis", "NewBarkTex"), ("NB2_thesis", "NewBarkTex2"), ("USP_thesis", "USPtex"),
           ("STEX_thesis", "STex"), ("PARQUET_thesis", "Parquet")]
SELECTORS = [("duel_f", "DUEL-F"), ("duel_h", "DUEL-H"), ("trace", "trace-SFS"), ("csfs", "CSFS"), ("soft", "Soft-CSFS")]
SIZES = (5, 10, 20, 40, 60, 120)
D_MAX, FOLDS, REPEATS = 100, 3, 10


def t64(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=DEV)


def l2_curve(xg, yg, xq, yq, order):
    """Accuracy of the L2 1-NN (gallery xg, queries xq) after 1, 2, ... features of `order`; first minimum on ties."""
    g, q = t64(xg[:, order]), t64(xq[:, order])
    yg_t, yq_t = torch.as_tensor(yg, device=DEV), torch.as_tensor(yq, device=DEV)
    D = torch.zeros(q.shape[0], g.shape[0], dtype=torch.float64, device=DEV)
    acc = np.empty(len(order))
    for j in range(len(order)):
        d = q[:, j, None] - g[None, :, j]
        D.addcmul_(d, d)
        acc[j] = float((yg_t[D.argmin(1)] == yq_t).double().mean())
    return acc


def folds(y, groups, rep):
    if groups is None:
        return [te for _, te in StratifiedKFold(FOLDS, shuffle=True, random_state=rep).split(np.zeros(len(y)), y)]
    return [te for _, te in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=rep).split(np.zeros(len(y)), y, groups)]


def main():
    V, out = {}, []
    out.append("THE THESIS BANK FOR THE PAPER (exploratory; PLAN.md, record of 2026-11-20 22:10). 19,695 features.\n"
               "Registered treatment: L1 1-NN on TEST; 5-60 = mean over 5, 10, 20, 40, 60 features; B1 = size rule B1 on 5 folds.\n"
               f"Protocol T: size = first maximum of the L2 1-NN accuracy in a {FOLDS}-fold cross-validation of TRAIN repeated {REPEATS} times,\n"
               f"at most {D_MAX} features; TEST with the L1 1-NN (and the L2 1-NN) at that size.\n")
    for b, title in BUNDLES:
        t0 = time.time()
        z = np.load(X / "thesis_hb" / "data" / f"{b}.npz")
        Xa, y = z["X"], z["y"].astype(np.int64)
        tr, te = z["tr_0"], z["te_0"]
        ms = duel.zfit(Xa[tr])
        xtr, xte = duel.zapply(Xa[tr], ms), duel.zapply(Xa[te], ms)
        ytr, yte = y[tr], y[te]
        groups = z["groups"][tr] if "groups" in z.files else None
        split = [folds(ytr, groups, rep) for rep in range(REPEATS)]
        rows = {}
        for s, _ in SELECTORS:
            r = np.load(X / "thesis_hb" / "results" / b / "r0" / f"{s}.npz")
            order = [int(j) for j in r["order"]]
            acc = r["accT"].astype(np.float64) * 100
            cv, nq = r["cv"].astype(np.float64), int(r["nq"])
            best = cv.max()
            kb1 = int(np.nonzero(cv >= best - math.sqrt(best * (1 - best) / nq))[0].max()) + 1
            at = lambda k: float(acc[min(k, len(acc)) - 1])                                  # noqa: E731
            K = min(D_MAX, len(order))
            val = np.zeros(K)
            for rep in range(REPEATS):
                for q in split[rep]:
                    g = np.setdiff1d(np.arange(len(ytr)), q)
                    val += l2_curve(xtr[g], ytr[g], xtr[q], ytr[q], order[:K])
            val = val / (REPEATS * FOLDS) * 100
            kt = int(np.argmax(val)) + 1                                                     # first maximum
            l2 = l2_curve(xtr, ytr, xte, yte, order[:K]) * 100
            rows[s] = dict(at={str(k): at(k) for k in SIZES}, fixed=float(np.mean([at(k) for k in SIZES[:5]])), b1=at(kb1), kb1=kb1,
                           t_size=kt, t_val=float(val[kt - 1]), t_test_l1=at(kt), t_test_l2=float(l2[kt - 1]), length=len(order),
                           t_val_curve=[float(v) for v in val], l2_test_curve=[float(v) for v in l2])
        V[b] = dict(title=title, n_train=int(len(tr)), n_test=int(len(te)), classes=int(len(np.unique(y))), grouped=groups is not None, rows=rows)
        L = [f"=== {title}: {len(tr)} training / {len(te)} test images, {len(np.unique(y))} classes" + (" (folds of whole source images)" if groups is not None else ""),
             f"   {'selector':10s} " + " ".join(f"{k:>6d}" for k in SIZES) + f" | {'5-60':>6s} | {'B1':>6s} {'size':>4s} | T: {'size':>4s} {'val L2':>6s} {'L1':>6s} {'L2':>6s}"]
        for s, nm in SELECTORS:
            r = rows[s]
            L.append(f"   {nm:10s} " + " ".join(f"{r['at'][str(k)]:6.2f}" for k in SIZES) + f" | {r['fixed']:6.2f} | {r['b1']:6.2f} {r['kb1']:4d} | "
                     f"   {r['t_size']:4d} {r['t_val']:6.2f} {r['t_test_l1']:6.2f} {r['t_test_l2']:6.2f}")
        out.append("\n".join(L) + f"\n   ({time.time() - t0:.0f} s, {DEV})\n")
        print(out[-1], flush=True)
    # summary over the six datasets
    S = {}
    L = ["SUMMARY over the six datasets (descriptive; W/T/L = datasets won / tied within 0.1 point / lost by DUEL against the row)",
         f"   {'selector':10s} {'5-60':>6s} {'W/T/L':>7s} | {'B1':>6s} {'W/T/L':>7s} | {'T, L1':>6s} {'W/T/L':>7s} | {'T, L2':>6s} {'W/T/L':>7s} | mean size B1 / T"]
    def wtl(ref, s, key):
        d = np.array([V[b]["rows"][ref][key] - V[b]["rows"][s][key] for b, _ in BUNDLES])
        return f"{int((d > 0.1).sum())}/{int((np.abs(d) <= 0.1).sum())}/{int((d < -0.1).sum())}"
    for s, nm in SELECTORS:
        m = {k: float(np.mean([V[b]["rows"][s][k] for b, _ in BUNDLES])) for k in ("fixed", "b1", "t_test_l1", "t_test_l2", "kb1", "t_size")}
        S[s] = dict(mean=m, wtl=dict(fixed=wtl("duel_f", s, "fixed"), b1=wtl("duel_h", s, "b1"), t_test_l1=wtl("duel_h", s, "t_test_l1"),
                                     t_test_l2=wtl("duel_h", s, "t_test_l2")))
        L.append(f"   {nm:10s} {m['fixed']:6.2f} {S[s]['wtl']['fixed'] if s not in ('duel_f',) else '-':>7s} | {m['b1']:6.2f} "
                 f"{S[s]['wtl']['b1'] if s != 'duel_h' else '-':>7s} | {m['t_test_l1']:6.2f} {S[s]['wtl']['t_test_l1'] if s != 'duel_h' else '-':>7s} | "
                 f"{m['t_test_l2']:6.2f} {S[s]['wtl']['t_test_l2'] if s != 'duel_h' else '-':>7s} | {m['kb1']:.0f} / {m['t_size']:.0f}")
    out.append("\n".join(L) + "\n")
    print(out[-1])
    V["summary"] = S
    (X / "values_thesis_paper.json").write_text(json.dumps(V, indent=1))
    (X / "THESIS_BANK_PAPER.txt").write_text("\n".join(out))


if __name__ == "__main__":
    main()
