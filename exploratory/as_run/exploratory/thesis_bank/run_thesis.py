#!/usr/bin/env python3
"""The registered selectors on the thesis bank (PLAN.md, part C), with the frozen runner, unmodified:
competitors/run_heldback.parent(hb = exploratory/thesis_hb). Same treatment, device rule, time limit and failure rules
as the registered run. Results: exploratory/thesis_hb/results/<bundle>/r0/<selector>.npz.
Usage: run_thesis.py [--only name,name] [BUNDLE ...]"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PB = HERE.parents[1]
sys.path.insert(0, str(PB / "competitors"))
BUNDLES = ["PARQUET_thesis", "NB2_thesis", "TC13_thesis", "NB_thesis", "USP_thesis", "STEX_thesis"]

if __name__ == "__main__":
    env = dict(os.environ)                       # the children get the GPU setting of the caller ...
    os.environ["CUDA_VISIBLE_DEVICES"] = ""      # ... the watcher itself never touches the GPU (as the frozen main does)
    import run_heldback as RH
    import harness as H
    first = ["duel_f", "duel_h", "jm_pool", "csfs", "soft", "trace"]
    names = first + [n for n in H.ALL_NAMES if n not in first]
    args = sys.argv[1:]
    if args[:1] == ["--only"]:                   # 2026-11-19, the user: "let's run just the duel with its version"
        names, args = args[1].split(","), args[2:]
        assert all(n in H.ALL_NAMES for n in names), names
    RH.parent(HERE.parent / "thesis_hb", args or BUNDLES, names, env=env)
