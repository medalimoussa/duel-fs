#!/usr/bin/env python3
"""Part I of the classifier study (2026-11-27): a closer reading of the readouts ALREADY SAVED on 2026-11-20
(exploratory/results/readouts/, PLAN.md part A3): L1 1-NN, L2 1-NN, L1 5-NN and LDA on the saved rankings, at 5, 10,
20, 40, 60 and 120 features. Nothing is computed on the data here: the saved accuracies are only aggregated.
Aggregation as registered: one value per dataset = mean over replicates, then banks. Writes PART1_SAVED.txt."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(PB / "paper_ind" / "figures" / "src"))
import hb  # noqa: E402

CLF = ("L1 1-NN", "L2 1-NN", "L1 5-NN", "LDA")
SIZES6 = (5, 10, 20, 40, 60, 120)
RO = {(f.parent.name, int(f.stem[1:])): np.load(f) for f in sorted((EX / "results" / "readouts").glob("*/r*.npz"))}
assert len(RO) == 62
import json  # noqa: E402
KEEP = json.loads((EX / "results" / "stg_choice.json").read_text())["choice"]
LAB = {KEEP: "stg"}
NAME = {**hb.NAME, "ols": "OLS (FastCan)", "lassonet": "LassoNet", "stg": "STG", "random": "Random"}
SELS = list(hb.FILT) + ["ols", "lassonet", "stg"]
JM = {"jm_pool", "jm_class"}


def value(sel, ci, sizes):
    """Per-dataset array (14): mean accuracy (%) of selector `sel` under classifier ci over the sizes (indices)."""
    out = []
    for ds in hb.DS:
        banks = []
        for b in hb.BANKS[ds]:
            reps = []
            for rep in range(hb.REPS[ds]):
                z = RO[(b, rep)]
                names = [LAB.get(str(n), str(n)) for n in z["names"]]
                if sel not in names:
                    reps = None
                    break
                reps.append(float(z["acc"][names.index(sel), ci, list(sizes)].mean() * 100))
            banks.append(None if reps is None else float(np.mean(reps)))
        out.append(np.nan if any(v is None for v in banks) else float(np.mean(banks)))
    return np.array(out)


L = ["PART I. A closer reading of the classifier readouts saved on 2026-11-20 (no new computation).",
     "Held-back data, 14 datasets; rankings of the registered filters and of the three added selectors; TEST accuracy (%).", ""]
five = [0, 1, 2, 3, 4]
M = {c: {s: value(s, ci, five) for s in SELS} for ci, c in enumerate(CLF)}

# ---- 1. by size
L.append("1. Mean over the 14 datasets at each size: DUEL-F, JM-pooled, and the best selector outside the JM family")
for ci, c in enumerate(CLF):
    L.append(f"   {c}")
    L.append(f"   {'size':>5s} {'DUEL-F':>7s} {'JM-pool':>8s} {'best other':>11s} {'(which)':<14s} {'DUEL-F minus it':>16s} {'rank of DUEL-F':>15s}")
    for si, k in enumerate(SIZES6):
        v = {s: value(s, ci, [si]) for s in SELS}
        full = [s for s in SELS if not np.isnan(v[s]).any()]
        other = max((s for s in full if s not in JM and s != "duel_f"), key=lambda s: v[s].mean())
        rank = 1 + sum(v[s].mean() > v["duel_f"].mean() for s in full if s != "duel_f")
        L.append(f"   {k:5d} {v['duel_f'].mean():7.2f} {v['jm_pool'].mean():8.2f} {v[other].mean():11.2f} {NAME[other]:<14s} "
                 f"{v['duel_f'].mean() - v[other].mean():+16.2f} {rank:>12d}/{len(full)}")
    L.append("")

# ---- 2. per dataset
L.append("2. Per dataset, mean over 5 to 60 features: DUEL-F, and the best selector outside the JM family (its name), per classifier")
L.append(f"   {'dataset':12s} {'C':>4s} " + " ".join(f"{c:>26s}" for c in CLF))
best_count = {c: 0 for c in CLF}
within1 = {c: 0 for c in CLF}
for di, ds in enumerate(hb.DS):
    cells = []
    for c in CLF:
        full = [s for s in SELS if not np.isnan(M[c][s][di]) and s not in JM and s != "duel_f"]
        o = max(full, key=lambda s: M[c][s][di])
        dv, ov = M[c]["duel_f"][di], M[c][o][di]
        best_count[c] += dv >= ov
        within1[c] += dv >= ov - 1.0
        cells.append(f"{dv:6.1f} | {ov:6.1f} {NAME[o][:10]:<10s}")
    L.append(f"   {hb.DSNAME[ds][:12]:12s} {hb.CLASSES[ds]:4d} " + " ".join(f"{x:>26s}" for x in cells))
L.append("   DUEL-F at least as high as every selector outside the JM family: " + ", ".join(f"{c} {best_count[c]}/14" for c in CLF))
L.append("   DUEL-F within 1 point of the best of them:                        " + ", ".join(f"{c} {within1[c]}/14" for c in CLF))
L.append("")

# ---- 3. which classifier serves DUEL-F's features best
L.append("3. The four classifiers on DUEL-F's features (mean over the 14 datasets, and per dataset at 60 features)")
L.append(f"   {'size':>5s} " + " ".join(f"{c:>8s}" for c in CLF))
for si, k in enumerate(SIZES6):
    L.append(f"   {k:5d} " + " ".join(f"{value('duel_f', ci, [si]).mean():8.2f}" for ci in range(4)))
L.append(f"   {'at 60 features':17s} " + " ".join(f"{c:>8s}" for c in CLF) + "   best")
wins = {c: 0 for c in CLF}
for di, ds in enumerate(hb.DS):
    v = [value("duel_f", ci, [4])[di] for ci in range(4)]
    wins[CLF[int(np.argmax(v))]] += 1
    L.append(f"   {hb.DSNAME[ds][:12]:12s} {hb.CLASSES[ds]:4d} " + " ".join(f"{x:8.2f}" for x in v) + f"   {CLF[int(np.argmax(v))]}")
L.append("   best classifier at 60 features, number of datasets: " + ", ".join(f"{c} {wins[c]}" for c in CLF))
L.append("")

# ---- 4. does the order of the selectors depend on the classifier?
full = [s for s in SELS if all(not np.isnan(M[c][s]).any() for c in CLF)]
L.append(f"4. Order of the {len(full)} selectors (means over 5-60 features and 14 datasets): Spearman correlation between classifiers")
for a in range(4):
    for b in range(a + 1, 4):
        rho = spearmanr([M[CLF[a]][s].mean() for s in full], [M[CLF[b]][s].mean() for s in full])[0]
        L.append(f"   {CLF[a]} vs {CLF[b]}: {rho:.3f}")
L.append("")

# ---- 5. what a selector gains or loses when LDA replaces the L1 1-NN
L.append("5. LDA minus L1 1-NN, same features (mean over 5-60 features and the 14 datasets), per selector")
gain = sorted(((M["LDA"][s] - M["L1 1-NN"][s]).mean(), s) for s in full)
L.append("   " + "; ".join(f"{NAME[s]} {g:+.2f}" for g, s in gain))
L.append("")
(HERE / "PART1_SAVED.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
