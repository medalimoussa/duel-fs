#!/usr/bin/env python3
"""The one setting chosen on development data (PLAN.md, part B): STG's penalty weight lambda.

Rule fixed in the plan: the value with the highest development filter-view mean (accuracy at 5, 10, 20, 40, 60 features on
part A; a dataset = mean over its replicates and banks; mean over the nine development datasets); a tie goes to the value
nearest 0.5. Amendment of 2026-11-19 (PLAN.md, Record): six candidates, the three planned values and the same three per
feature; a tie goes to a planned value before a per-feature one, then to the value nearest 0.5.
Writes results/stg_choice.json and prints the table. Reads development results only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os  # noqa: E402
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import added as A  # noqa: E402
import tourney as T  # noqa: E402

D = T.DATA


def dev_values(name):
    """{dataset: filter-view mean in %} for one selector, or None where a run is missing."""
    per = {}
    for cfg in D.ALL_CONFIGS:
        ds = cfg.split(":")[0]
        vals = []
        for rep in range(D.N_REPS[ds]):
            f = HERE / "results" / "dev" / cfg.replace(":", "_") / f"r{rep}" / f"{name}.npz"
            if not f.exists():
                return None
            a = np.load(f)["accA"] * 100
            vals.append(np.mean([a[min(k, len(a)) - 1] for k in (5, 10, 20, 40, 60)]))
        per.setdefault(ds, []).append(float(np.mean(vals)))
    return {ds: float(np.mean(v)) for ds, v in per.items()}


if __name__ == "__main__":
    value = {**A.STG_LAMBDAS, **A.STG_PER_FEATURE}
    table = {name: dev_values(name) for name in A.STG_NAMES}
    assert all(v is not None for v in table.values()), "the development check of STG is not complete"
    means = {name: float(np.mean(list(v.values()))) for name, v in table.items()}
    best = max(means.values())
    tied = [n for n, m in means.items() if abs(m - best) < 1e-9]
    choice = min(tied, key=lambda n: (n in A.STG_PER_FEATURE, abs(value[n] - 0.5)))
    out = {"choice": choice, "value": value[choice], "per_feature": choice in A.STG_PER_FEATURE, "means": means,
           "per_dataset": table}
    (HERE / "results" / "stg_choice.json").write_text(json.dumps(out, indent=1))
    for name in A.STG_NAMES:
        kind = "x d/20" if name in A.STG_PER_FEATURE else "      "
        print(f"{name:9s} lam {value[name]:<5g}{kind} development filter-view mean {means[name]:6.2f}  | "
              + " ".join(f"{ds[:6]}:{v:5.1f}" for ds, v in table[name].items()))
    print("kept for the held-back run:", choice)
