#!/usr/bin/env python3
"""Post-hoc reading of the thesis-bank comparison (PLAN.md, record of 2026-11-26). No selector is run.

1. Thesis bank: on the test images of each of the six bundles, DUEL-H against trace-SFS, CSFS and Soft-CSFS, each
   list at its own B1 size (the hybrid view of the registered treatment). Paired: images that only one of the two
   classifies correctly, and the exact McNemar test (two-sided binomial test on these discordant images). The
   accuracies are recomputed here from the features and must equal the stored curves.
2. Registered run: the same four selectors on the fourteen held-back datasets, from the stored results only (value
   of a dataset = mean over replicates; a texture dataset = mean over its three banks; ties within 0.1 point, as in
   heldback/results/BOARD.txt).

Writes exploratory/THESIS_BANK_PAIRED.txt and exploratory/values_thesis_paired.json."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
X = HERE.parent
PB = X.parent
sys.path.insert(0, str(PB / "tournament"))
import duel  # noqa: E402  (frozen; zfit, zapply, size_b1)

BUNDLES = [("TC13_thesis", "Outex-TC13"), ("NB_thesis", "NewBarkTex"), ("NB2_thesis", "NewBarkTex2"), ("USP_thesis", "USPtex"),
           ("STEX_thesis", "STex"), ("PARQUET_thesis", "Parquet")]
NAMES = {"duel_h": "DUEL-H", "trace": "trace-SFS", "csfs": "CSFS", "soft": "Soft-CSFS"}
OTHERS = ("soft", "csfs", "trace")
NUMERICAL = ["gisette", "Prostate_GE", "SMK_CAN_187", "CLL_SUB_111", "GLA-BRA-180", "warpPIE10P", "Carcinom", "Yale", "COIL20", "ORL"]
TEXTURE = ["TC13", "NB", "STEX", "ALOT"]
TIE = 0.1


def l1_correct(xtr, ytr, xte, yte, order):
    """Which test rows the L1 1-NN classifies correctly with the features of `order` (first minimum on ties)."""
    D = np.zeros((len(xte), len(xtr)), np.float32)
    for j in order:
        D += np.abs(xte[:, j, None] - xtr[None, :, j])
    return ytr[D.argmin(1)] == yte


def b1(r):
    return min(duel.size_b1(r["cv"].astype(np.float64), int(r["nq"])), len(r["accT"]))


def main():
    V, L = {"thesis": {}, "registered": {}}, [
        "POST-HOC READING OF THE THESIS-BANK COMPARISON (exploratory; PLAN.md, record of 2026-11-26). No selector is run.", "",
        "1. THESIS BANK: DUEL-H against each selector on the TEST images, each list at its B1 size (L1 1-NN).",
        "   only DUEL-H / only other = images that one classifies correctly and the other not; p = exact McNemar test, two-sided, uncorrected.", ""]
    for b, title in BUNDLES:
        z = np.load(X / "thesis_hb" / "data" / f"{b}.npz")
        R = {s: np.load(X / "thesis_hb" / "results" / b / "r0" / f"{s}.npz") for s in NAMES}
        cols = sorted({int(v) for s in NAMES for v in R[s]["order"]})
        pos = {c: i for i, c in enumerate(cols)}
        xa, y = z["X"][:, cols], z["y"].astype(np.int64)
        tr, te = z["tr_0"], z["te_0"]
        ms = duel.zfit(xa[tr])
        xtr, xte = duel.zapply(xa[tr], ms).astype(np.float32), duel.zapply(xa[te], ms).astype(np.float32)
        k = {s: b1(R[s]) for s in NAMES}
        ok = {s: l1_correct(xtr, y[tr], xte, y[te], [pos[int(v)] for v in R[s]["order"]][:k[s]]) for s in NAMES}
        for s in NAMES:                                          # the recomputed accuracy is the stored one
            assert abs(100 * ok[s].mean() - 100 * float(R[s]["accT"][k[s] - 1])) < 1e-3, (b, s)
        row = dict(title=title, n_test=int(len(te)), duel_h=dict(k=k["duel_h"], acc=float(100 * ok["duel_h"].mean())))
        L.append(f"   {title:12s} {len(te):5d} test images | DUEL-H {100 * ok['duel_h'].mean():6.2f} % with {k['duel_h']:3d} features")
        for s in OTHERS:
            n10, n01 = int((ok["duel_h"] & ~ok[s]).sum()), int((~ok["duel_h"] & ok[s]).sum())
            p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
            row[s] = dict(k=k[s], acc=float(100 * ok[s].mean()), only_duel=n10, only_other=n01, p=p)
            L.append(f"        against {NAMES[s]:10s} {100 * ok[s].mean():6.2f} % with {k[s]:3d} features | only DUEL-H {n10:3d}, only {NAMES[s]} {n01:3d} | p = {p:.2g}")
        V["thesis"][b] = row
        print("\n".join(L[-4:]), flush=True)
    n_tests = len(BUNDLES) * len(OTHERS)
    L += ["", f"   {n_tests} tests, uncorrected; Bonferroni level for 0.05: {0.05 / n_tests:.4f}.", "",
          "2. REGISTERED RUN (stored results): test accuracy at the B1 size, DUEL-H against the same three selectors, per dataset.", ""]
    res = PB / "heldback" / "results"

    def value(ds, s):
        bundles = [ds] if ds in NUMERICAL else [f"{ds}_{bank}" for bank in ("classical", "lbp", "resnet")]
        per_bundle = []
        for bundle in bundles:
            vals = []
            for f in sorted((res / bundle).glob(f"r*/{s}.npz")):
                r = np.load(f)
                vals.append(100 * float(r["accT"][b1(r) - 1]))
            per_bundle.append(float(np.mean(vals)))
        return float(np.mean(per_bundle)), per_bundle

    L.append(f"   {'dataset':12s} {'DUEL-H':>7s} " + " ".join(f"{NAMES[s]:>10s}" for s in OTHERS))
    for ds in NUMERICAL + TEXTURE:
        v = {s: value(ds, s) for s in NAMES}
        V["registered"][ds] = {s: dict(mean=v[s][0], bundles=v[s][1]) for s in NAMES}
        L.append(f"   {ds:12s} {v['duel_h'][0]:7.2f} " + " ".join(f"{v[s][0]:10.2f}" for s in OTHERS))
    for s in OTHERS:
        d = {ds: V["registered"][ds]["duel_h"]["mean"] - V["registered"][ds][s]["mean"] for ds in NUMERICAL + TEXTURE}
        won, lost = [ds for ds, x in d.items() if x > TIE], [ds for ds, x in d.items() if x < -TIE]
        V["registered"][f"wtl_{s}"] = dict(won=len(won), tied=len(d) - len(won) - len(lost), lost=lost)
        L.append(f"   DUEL-H against {NAMES[s]}: won {len(won)}, tied {len(d) - len(won) - len(lost)}, lost {len(lost)} ({', '.join(lost)}); "
                 f"means {np.mean([V['registered'][ds]['duel_h']['mean'] for ds in d]):.2f} against {np.mean([V['registered'][ds][s]['mean'] for ds in d]):.2f}")
    L += ["", "   Bank by bank on the three datasets that both comparisons share (DUEL-H / Soft-CSFS / CSFS / trace-SFS; classical, LBP, ResNet-50):"]
    for ds in ("TC13", "NB", "STEX"):
        L.append(f"   {ds:5s} " + " | ".join("  ".join(f"{V['registered'][ds][s]['bundles'][i]:.2f}" for s in ("duel_h", "soft", "csfs", "trace")) for i in range(3)))
    (X / "values_thesis_paired.json").write_text(json.dumps(V, indent=1))
    (X / "THESIS_BANK_PAIRED.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[-(len(NUMERICAL + TEXTURE) + 12):]), flush=True)
    assert math.isfinite(sum(V["registered"][ds]["duel_h"]["mean"] for ds in NUMERICAL + TEXTURE))


if __name__ == "__main__":
    main()
