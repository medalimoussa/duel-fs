#!/usr/bin/env python3
"""The LDA of clf.py against the LDA accuracies saved on 2026-11-20 by part A3 (scikit-learn), on the held-back data:
same rankings, same sizes. Where an accuracy differs, scikit-learn is fitted again on that cell (explain_lda.py): the
difference is accepted only if every differing prediction is a tie in scikit-learn's own scores (the two classes within
1e-9 of the size of the scores), which rounding breaks one way or the other. Exit code 1 for any other difference."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
KEEP = json.loads((EX / "results" / "stg_choice.json").read_text())["choice"]
SIZES = (5, 10, 20, 40, 60, 120)
n, cells = 0, []
files = sorted((HERE / "results" / "heldback").glob("*/r*.npz"))
for f in files:
    z, s = np.load(f), np.load(EX / "results" / "readouts" / f.parent.name / f.name)
    mine = [str(x) for x in z["names"]]
    for i, name in enumerate(str(x) for x in s["names"]):
        j = mine.index("stg" if name == KEEP else name)
        L = int(z["length"][j])
        for si, k in enumerate(SIZES):
            a, b = float(z["acc"][j, 2, min(k, L) - 1]), float(s["acc"][i, 3, si])
            n += 1
            if a != b:
                cells.append((f.parent.name, int(f.stem[1:]), name, min(k, L), 100 * (a - b)))
print(f"LDA of clf.py against the saved scikit-learn LDA (part A3): {len(files)} runs, {n} accuracies compared, {len(cells)} different")
bad = 0
if cells:
    import explain_lda as E
    for bundle, rep, name, k, dif in cells:
        src = PB / "heldback" / "results" / bundle / f"r{rep}" / f"{name}.npz"
        if not src.exists():
            src = EX / "results" / "heldback" / bundle / f"r{rep}" / f"{name}.npz"
        if name.startswith("rand"):
            order = np.load(EX / "results" / "readouts" / bundle / f"r{rep}.npz")["rand_order"][int(name[4:])]
        else:
            order = np.load(src)["order"]
        nd, gap, scale, distinct, m = E.explain(bundle, rep, order, k)
        tie = gap <= 1e-9 * max(1.0, scale)
        bad += not tie
        print(f"   {bundle} r{rep}, {name}, {k} features: {dif:+.3f} points; refitted now: {nd} predictions differ from scikit-learn, largest gap between "
              f"the two classes in its scores {gap:.1e} (scores up to {scale:.1e}); distinct TEST rows on these columns {distinct} of {m}: "
              + ("ties broken by rounding" if tie else "NOT a tie"))
sys.exit(1 if bad else 0)
