#!/usr/bin/env python3
"""Development results of the added selectors (PLAN.md, part B, "Tables": go in the supplement, labelled as
development). Filter-view mean (TEST of part A at 5, 10, 20, 40, 60 features, L1 1-NN) with two units: the 15
development configurations (as the registered development table, tables/tab_s_dev_filters.tex, where DUEL-F has
76.88) and the 9 development datasets (as the STG choice, results/stg_choice.json). Writes DEV_ADDED.txt."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import added as A  # noqa: E402,F401  (sets the paths of the frozen modules)
import numpy as np  # noqa: E402
import tourney as T  # noqa: E402

D = T.DATA
R = HERE / "results" / "dev"
out = ["Development results of the added selectors (part A as test, L1 1-NN, mean over 5-60 features, %)",
       f"{'selector':10s} {'15 configurations':>18s} {'9 datasets':>11s}"]
for n in ["ols", "lassonet"] + list(A.STG_NAMES):
    cfgv, per = [], {}
    for cfg in D.ALL_CONFIGS:
        vals = []
        for rep in range(D.N_REPS[cfg.split(":")[0]]):
            a = np.load(R / cfg.replace(":", "_") / f"r{rep}" / f"{n}.npz")["accA"] * 100
            vals.append(np.mean([a[min(k, len(a)) - 1] for k in (5, 10, 20, 40, 60)]))
        cfgv.append(float(np.mean(vals)))
        per.setdefault(cfg.split(":")[0], []).append(float(np.mean(vals)))
    out.append(f"{n:10s} {np.mean(cfgv):18.2f} {np.mean([np.mean(v) for v in per.values()]):11.2f}")
out.append("Reference (registered development table, 15 configurations): DUEL-F 76.88")
(HERE / "DEV_ADDED.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
