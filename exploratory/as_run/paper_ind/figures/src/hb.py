#!/usr/bin/env python3
"""Held-back results of Paper B, read from the result files (read-only), for the figures and tables of this version.

Aggregation as in heldback/PROTOCOL.md, section 6: one value per dataset = the mean over its replicates and, for a
texture dataset, over its three banks; a list shorter than k is evaluated with the whole list at size k; a selector
counts on a dataset only if it ran on every bundle of that dataset. Size rule B1 = the largest size whose
cross-validated accuracy is within one binomial standard error of the best; kmax = the first size of the best
cross-validated accuracy. check() compares the means with heldback/results/BOARD.txt."""
import math
from pathlib import Path

import numpy as np

HB = Path(__file__).resolve().parents[3] / "heldback"
NUM = ["gisette", "Prostate_GE", "SMK_CAN_187", "CLL_SUB_111", "GLA-BRA-180", "warpPIE10P", "Carcinom", "Yale", "COIL20", "ORL"]
TEX = ["TC13", "NB", "STEX", "ALOT"]
DS = NUM + TEX
REPS = {d: 5 for d in NUM} | {d: 1 for d in TEX}
BANKS = {d: [d] for d in NUM} | {d: [f"{d}_{b}" for b in ("classical", "lbp", "resnet")] for d in TEX}
CLASSES = {"gisette": 2, "Prostate_GE": 2, "SMK_CAN_187": 2, "CLL_SUB_111": 3, "GLA-BRA-180": 4, "warpPIE10P": 10,
           "Carcinom": 11, "Yale": 15, "COIL20": 20, "ORL": 40, "TC13": 68, "NB": 6, "STEX": 476, "ALOT": 250}
FILT = ["duel_f", "jm_pool", "jm_class", "jmi", "mrmr", "cmim", "ncfs", "csfs", "trace", "soft", "hsic", "rf", "uwdfs",
        "wdfs", "multisurf", "relieff", "fisher", "cat", "l1lr"]
HYB = FILT + ["fcbf", "fast", "wrapper", "duel_h"]
SIZES = (5, 10, 20, 40, 60)
NAME = {"duel_f": "DUEL-F", "duel_h": "DUEL-H", "jm_pool": "JM-pooled", "jm_class": "JM-class", "jmi": "JMI",
        "mrmr": "mRMR", "cmim": "CMIM", "ncfs": "NCFS", "csfs": "CSFS", "trace": "trace-SFS", "soft": "Soft-CSFS",
        "hsic": "HSIC Lasso", "rf": "RF importance", "uwdfs": "UWDFS", "wdfs": "WDFS", "multisurf": "MultiSURF",
        "relieff": "ReliefF", "fisher": "Fisher score", "cat": "CAT score", "l1lr": "L1 logistic", "fcbf": "FCBF",
        "fast": "FAST", "wrapper": "Wrapper (L1 1-NN)"}
DSNAME = {"gisette": "GISETTE", "Prostate_GE": "Prostate-GE", "SMK_CAN_187": "SMK-CAN-187", "CLL_SUB_111": "CLL-SUB-111",
          "GLA-BRA-180": "GLA-BRA-180", "warpPIE10P": "warpPIE10P", "Carcinom": "Carcinom", "Yale": "Yale",
          "COIL20": "COIL20", "ORL": "ORL", "TC13": "Outex-TC13", "NB": "NewBarkTex", "STEX": "STex", "ALOT": "ALOT"}

_runs = None


def runs():
    """(bundle, replicate) -> selector -> dict(order, acc (% after 1..len features), cv, nq, d, device, secs, kb1, kmax)."""
    global _runs
    if _runs is None:
        _runs = {}
        for f in sorted((HB / "results").glob("*/r*/*.npz")):
            z = np.load(f)
            cv, nq = z["cv"].astype(np.float64), int(z["nq"])
            best = cv.max()
            r = dict(order=z["order"], acc=z["accT"].astype(np.float64) * 100, cv=cv * 100, nq=nq, d=int(z["d"]),
                     device=str(z["device"]), secs=float(z["secs"]),
                     kb1=int(np.nonzero(cv >= best - math.sqrt(best * (1 - best) / nq))[0].max()) + 1,
                     kmax=int(np.nonzero(cv == best)[0].min()) + 1)
            _runs.setdefault((f.parent.parent.name, int(f.parent.name[1:])), {})[f.stem] = r
    return _runs


def at(r, k):
    """TEST accuracy with the first k features (the whole list when it is shorter)."""
    return r["acc"][min(k, len(r["acc"])) - 1]


def per_dataset(sel, fn):
    """fn(run) averaged over replicates, then banks: array over DS (nan where the selector did not run everywhere)."""
    R, out = runs(), []
    for ds in DS:
        vals = []
        for b in BANKS[ds]:
            v = [fn(R[(b, rep)][sel]) for rep in range(REPS[ds]) if sel in R.get((b, rep), {})]
            vals.append(np.mean(v, axis=0) if len(v) == REPS[ds] else None)
        out.append(np.mean(vals, axis=0) if all(v is not None for v in vals) else np.nan)
    return out


def fixed(sel):
    """Mean TEST accuracy over 5, 10, 20, 40, 60 features, per dataset."""
    return np.array(per_dataset(sel, lambda r: np.mean([at(r, k) for k in SIZES])), float)


def at_b1(sel):
    return np.array(per_dataset(sel, lambda r: at(r, r["kb1"])), float)


def at_max(sel):
    return np.array(per_dataset(sel, lambda r: at(r, r["kmax"])), float)


def check():
    exp = {"duel_f": 79.67, "jm_pool": 79.72, "jmi": 77.94, "l1lr": 63.97}
    for s, v in exp.items():
        m = np.nanmean(fixed(s))
        assert abs(m - v) < 0.006, (s, m, v)
    exp = {"duel_h": 84.92, "duel_f": 84.81, "ncfs": 84.74, "jm_pool": 84.70, "wrapper": 82.20}
    for s, v in exp.items():
        m = np.nanmean(at_b1(s))
        assert abs(m - v) < 0.006, (s, m, v)
    exp = {"duel_h": 84.09, "wrapper": 79.74}
    for s, v in exp.items():
        m = np.nanmean(at_max(s))
        assert abs(m - v) < 0.006, (s, m, v)
    assert int(np.sum(~np.isnan(fixed("jm_class")))) == 11
    return "hb.check: means equal to BOARD.txt (filters 5-60, hybrids at B1, best-CV size); jm_class on 11 datasets"


if __name__ == "__main__":
    print(len(runs()), "bundle replicates,", sum(len(v) for v in runs().values()), "runs")
    print(check())


def board(section):
    """Rows of one table of heldback/results/BOARD.txt, as printed (strings): section = '1.', '1.5.', ..., '2.', '3.', '4.'.
    Returns (rows, friedman) with rows[selector] = dict(n, mean, duel, diff, median, rank, worst, wtl, p, k)."""
    lines = (HB / "results" / "BOARD.txt").read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if l.startswith(section + " "))
    fried = next(l for l in lines[i:i + 5] if l.startswith("Friedman"))
    j = next(j for j in range(i, len(lines)) if lines[j].startswith("selector"))
    rows = {}
    for l in lines[j + 1:]:
        if l.startswith("("):
            break
        t = l.split()
        r = dict(n=t[1], mean=t[2], duel=t[3], diff=t[4], median=t[5], rank=t[6], worst=t[7])
        rest = t[8:]
        if rest and "/" in rest[0]:
            r["wtl"], rest = rest[0], rest[1:]
        else:
            r["wtl"] = ""
        r["p"] = rest[0] if rest else ""
        r["k"] = rest[1] if len(rest) > 1 else ""
        rows[t[0]] = r
    return rows, fried
