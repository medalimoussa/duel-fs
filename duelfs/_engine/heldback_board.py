#!/usr/bin/env python3
"""Tables and statistics of the held-back run, exactly as fixed in heldback/PROTOCOL.md (section 6). First written on
2026-11-16 and completed on 2026-11-17, both before any held-back result existed. The 2026-11-17 version makes sure a
competitor that fails somewhere never removes a dataset (section 6, item 7).

One value per dataset and selector: the mean over replicates; a texture dataset is the mean over its 3 banks, and
every bank and replicate is in VALUES.csv. Tables:
  1. filters: TEST accuracy at 5..60 features (mean) and at each fixed size (120 = all features when d < 120);
  2. hybrids at the B1 size (every filter's list + B1, DUEL-H, the wrapper, FCBF / FAST inside their subset), with the
     number of features kept;
  3. sensitivity: the same at the size of the highest CV accuracy;
  4. FCBF / FAST at their own size.
Statistics over the datasets: a Friedman test and mean ranks over the selectors that ran on every dataset; DUEL against
each selector by a Wilcoxon signed-rank test on the datasets where both ran, Holm-corrected within the table; median;
wins / ties / losses of DUEL (ties within 0.1 point; a dataset where DUEL failed and the other ran counts as a loss);
the largest shortfall from the best selector of the table. Prediction: Spearman correlation between the number of
classes and DUEL-H's lead over the median of the other hybrids, one-sided. Also the run times and every failure.
Usage: heldback_board.py   (writes heldback/results/BOARD.txt and heldback/results/VALUES.csv)"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # tables only: never touch the GPU

import numpy as np                                # noqa: E402
from scipy.stats import friedmanchisquare, rankdata, spearmanr, wilcoxon  # noqa: E402

from . import harness as H                               # noqa: E402
from . import zoo as Z                                   # noqa: E402

HB = Path(os.environ.get("DUELFS_HELDBACK", Path(__file__).resolve().parent.parent.parent / "heldback"))
NUMERICAL = ["gisette", "Prostate_GE", "SMK_CAN_187", "CLL_SUB_111", "GLA-BRA-180", "warpPIE10P", "Carcinom", "Yale",
             "COIL20", "ORL"]
TEXTURE = ("TC13", "NB", "STEX", "ALOT")
BANKS = ("classical", "lbp", "resnet")
DATASETS = {ds: [ds] for ds in NUMERICAL}
DATASETS.update({ds: [f"{ds}_{b}" for b in BANKS] for ds in TEXTURE})
FILTERS = [n for n, (_, kind) in Z.SELECTORS.items() if kind == "rank"]
SUBSETS = [n for n, (_, kind) in Z.SELECTORS.items() if kind == "subset"]
HYBRIDS = FILTERS + SUBSETS + ["wrapper", "duel_h"]
TIE = 0.1
SIZE_OF = {"B1": "kB1", "max": "kmax", "own": "kown"}
METRICS = [f"@{k}" for k in H.FIXED] + ["fixed", "B1", "kB1", "max", "kmax", "own", "kown", "secs"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def row_of(f):
    """The values of one result file (TEST accuracy in %, sizes, seconds)."""
    z = np.load(f)
    a, cv, nq = z["accT"] * 100, z["cv"], int(z["nq"])
    d = int(z["d"]) if "d" in z.files else None
    b1, amax = H.sizes(cv, nq)
    row = {}
    for k in H.FIXED:   # a list shorter than k (a bank with 114 features; CSFS / Soft-CSFS keep one feature per
        row[f"@{k}"] = a[min(k, len(a)) - 1]                 # cluster): its whole list (PROTOCOL.md, section 11)
    row.update(fixed=float(np.mean([row[f"@{k}"] for k in (5, 10, 20, 40, 60)])), B1=a[b1 - 1], kB1=b1,
               max=a[amax - 1], kmax=amax, own=a[-1], kown=len(a), secs=float(z["secs"]),
               short=d is not None and len(a) < min(120, d))
    return row


def rows_of(res, bundle, name, n_reps):
    """Per replicate: the values of selector `name` on `bundle`; None unless every replicate has a result."""
    rows = []
    for r in range(n_reps):
        f = res / bundle / f"r{r}" / f"{name}.npz"
        if not f.exists():
            return None
        rows.append(row_of(f))
    return rows


def dataset_value(res, man, ds, name, key):
    """Mean over replicates, then over banks; None if a bank or replicate is missing or the value is undefined."""
    vals = []
    for b in DATASETS[ds]:
        rows = rows_of(res, b, name, int(man[ds]["replicates"]))
        if rows is None:
            return None
        v = float(np.mean([r[key] for r in rows]))
        if not np.isfinite(v):
            return None
        vals.append(v)
    return float(np.mean(vals))


def table(res, man, names, key, ref, classes=None, show_k=False):
    """Lines of one table and its numbers. `key`: one metric for every selector, or {selector: metric}."""
    kf = (lambda nm: key[nm]) if isinstance(key, dict) else (lambda nm: key)
    dsets = [ds for ds in DATASETS if ds in man]
    per = {nm: {} for nm in names}
    ksz = {nm: {} for nm in names}
    for nm in names:
        for ds in dsets:
            v = dataset_value(res, man, ds, nm, kf(nm))
            if v is not None:
                per[nm][ds] = v
                if show_k:
                    ksz[nm][ds] = dataset_value(res, man, ds, nm, SIZE_OF[kf(nm)])
    ref_ds = [ds for ds in dsets if ds in per[ref]]
    lost = [ds for ds in dsets if ds not in per[ref]]
    if len(ref_ds) < 2:
        return ["(not enough results yet)"], None
    full = [nm for nm in names if all(ds in per[nm] for ds in ref_ds)]
    M = np.array([[per[nm][ds] for ds in ref_ds] for nm in full])              # (selectors, datasets)
    info = {"datasets": ref_ds, "lost": lost, "full": full, "per": per, "rows": {}}
    L = [f"datasets ({len(ref_ds)}): {', '.join(ref_ds)}"]
    if lost:
        L.append(f"DUEL has no result on: {', '.join(lost)} (a loss against every selector that ran there)")
    part = [nm for nm in names if nm not in full and per[nm]]
    none = [nm for nm in names if not per[nm]]
    if part:
        L.append("ran on some datasets only (left out of the Friedman test and the ranks): "
                 + ", ".join(f"{nm} ({len([d for d in ref_ds if d in per[nm]])})" for nm in part))
    if none:
        L.append(f"no complete dataset: {', '.join(none)}")
    if len(full) >= 3:
        st, pf = friedmanchisquare(*M)
        info["friedman"] = (float(st), float(pf))
        L.append(f"Friedman test over the {len(ref_ds)} datasets and {len(full)} selectors: chi2 = {st:.1f}, p = {pf:.2g}")
    ranks = np.mean([rankdata(-M[:, j]) for j in range(M.shape[1])], 0)
    short = (M.max(0)[None, :] - M).max(1)
    pv, rows = {}, {}
    for nm in names:
        ds_nm = [ds for ds in ref_ds if ds in per[nm]]
        if not ds_nm:
            continue
        a = np.array([per[nm][ds] for ds in ds_nm])
        r0 = np.array([per[ref][ds] for ds in ds_nm])
        dif = r0 - a                                                            # DUEL minus the selector
        extra = sum(1 for ds in lost if ds in per[nm])
        row = {"n": len(ds_nm) + extra, "mean": float(a.mean()), "ref_mean": float(r0.mean()), "median": float(np.median(a)),
               "W": int((dif > TIE).sum()), "T": int((np.abs(dif) <= TIE).sum()), "L": int((dif < -TIE).sum()) + extra,
               "rank": float(ranks[full.index(nm)]) if nm in full else np.nan,
               "short": float(short[full.index(nm)]) if nm in full else np.nan,
               "k": float(np.mean([ksz[nm][ds] for ds in ds_nm])) if show_k else np.nan}
        if nm != ref:
            pv[nm] = float(wilcoxon(dif).pvalue) if np.any(dif != 0) else 1.0
        rows[nm] = row
    hp = dict(zip(pv, holm(list(pv.values())))) if pv else {}
    for nm in rows:
        rows[nm]["p"] = pv.get(nm, np.nan)
        rows[nm]["p_holm"] = hp.get(nm, np.nan)
    info["rows"] = rows
    L.append(f"{'selector':10s} {'n':>3s} {'mean':>6s} {'DUEL':>6s} {'diff':>6s} {'median':>6s} {'rank':>5s} "
             f"{'worst':>6s} {'DUEL W/T/L':>10s} {'p Holm':>7s}" + (f" {'k':>5s}" if show_k else ""))
    for nm in sorted(rows, key=lambda n: (n not in full, -rows[n]["mean"])):
        w = rows[nm]
        wtl = "" if nm == ref else f"{w['W']}/{w['T']}/{w['L']}"
        L.append(f"{nm:10s} {w['n']:3d} {w['mean']:6.2f} {w['ref_mean']:6.2f} {w['mean'] - w['ref_mean']:+6.2f} "
                 f"{w['median']:6.2f} {w['rank']:5.1f} {w['short']:6.2f} {wtl:>10s} {w['p_holm']:7.3f}"
                 + (f" {w['k']:5.1f}" if show_k else ""))
    L.append("(n = datasets; mean, median = the selector on its datasets; DUEL = DUEL on the same datasets; diff = "
             "selector - DUEL; rank = mean rank, 1 = best; worst = largest shortfall from the best selector of the "
             "table; W/T/L = DUEL's wins / ties / losses)")
    if classes is not None:
        others = [i for i, nm in enumerate(full) if nm != ref]
        med = np.median(M[others], 0)
        lead = M[full.index(ref)] - med
        C = np.array([classes[ds] for ds in ref_ds])
        rho, p2 = spearmanr(C, lead)
        p1 = p2 / 2 if rho > 0 else 1 - p2 / 2
        info["prediction"] = (float(rho), float(p1))
        info["lead"] = dict(zip(ref_ds, lead.tolist()))
        L.append(f"prediction: Spearman(number of classes, DUEL's lead over the median of the other {len(others)} "
                 f"hybrids) = {rho:+.2f}, one-sided p = {p1:.3f}")
        L.append(f"{'dataset':12s} {'classes':>7s} {'DUEL':>6s} {'median':>6s} {'lead':>6s}  best other")
        for j, ds in enumerate(ref_ds):
            ib = max(others, key=lambda i: M[i, j])
            L.append(f"{ds:12s} {classes[ds]:7d} {M[full.index(ref), j]:6.2f} {med[j]:6.2f} {lead[j]:+6.2f}  "
                     f"{full[ib]} {M[ib, j]:.2f}")
    return L, info


def by_bank(res, man, names, key, ref):
    """Texture datasets, bank by bank: DUEL, the median and the best of the other selectors (one replicate)."""
    L = []
    for ds in TEXTURE:
        if ds not in man:
            continue
        for b in DATASETS[ds]:
            v = {}
            for nm in names:
                rows = rows_of(res, b, nm, int(man[ds]["replicates"]))
                if rows is not None and np.isfinite(rows[0][key]):
                    v[nm] = float(np.mean([r[key] for r in rows]))
            if ref not in v or len(v) < 2:
                L.append(f"{b:16s} (incomplete)")
                continue
            oth = {nm: x for nm, x in v.items() if nm != ref}
            best = max(oth, key=oth.get)
            L.append(f"{b:16s} DUEL {v[ref]:6.2f}  median of {len(oth)} others {np.median(list(oth.values())):6.2f}  "
                     f"best other {best} {oth[best]:.2f}")
    return L


def failures(res):
    L = []
    for f in sorted(res.glob("*/r*/*.failed.json")):
        rec = json.loads(f.read_text())
        L.append(f"{f.parent.parent.name} {f.parent.name} {f.name[:-12]}: {rec['kind']}: {rec['reason']}")
    return L or ["(none)"]


def short_lists(res):
    """Rankings shorter than K = min(120, d), evaluated with their whole list at the larger sizes."""
    L = []
    for f in sorted(res.glob("*/r*/*.npz")):
        if f.stem in SUBSETS:
            continue
        z = np.load(f)
        if "d" in z.files and len(z["order"]) < min(120, int(z["d"])):
            L.append(f"{f.parent.parent.name} {f.parent.name} {f.stem}: {len(z['order'])} of {min(120, int(z['d']))}")
    return L or ["(none)"]


def times(res, man, names):
    L = [f"{'selector':10s} {'median s':>9s} {'max s':>9s} {'total h':>8s}"]
    for nm in names:
        s = [float(np.load(f)["secs"]) for f in res.glob(f"*/r*/{nm}.npz")]
        s = [x for x in s if np.isfinite(x)]
        if s:
            L.append(f"{nm:10s} {np.median(s):9.1f} {np.max(s):9.1f} {np.sum(s) / 3600:8.2f}")
    return L


def write_values(res, man, names, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "bundle", "replicate", "selector"] + METRICS)
        for ds, bundles in DATASETS.items():
            if ds not in man:
                continue
            for b in bundles:
                for r in range(int(man[ds]["replicates"])):
                    for nm in names:
                        f = res / b / f"r{r}" / f"{nm}.npz"
                        if f.exists():
                            row = row_of(f)
                            w.writerow([ds, b, r, nm] + [f"{row[m]:.4f}" if isinstance(row[m], float) else row[m]
                                                         for m in METRICS])


def build(res, man):
    classes = {ds: int(man[ds]["classes"]) for ds in DATASETS if ds in man}
    out = ["Held-back run of Paper B (heldback/PROTOCOL.md): TEST accuracy of the L1 1-NN, %."]
    missing = [ds for ds in DATASETS if ds not in man]
    if missing:
        out.append(f"datasets without a bundle yet: {', '.join(missing)}")
    infos = {}
    out.append("\n1. FILTERS: mean accuracy at 5, 10, 20, 40, 60 features (reference DUEL-F)")
    L, infos["filters"] = table(res, man, FILTERS, "fixed", "duel_f")
    out += L
    for k in H.FIXED:
        out.append(f"\n1.{k}. FILTERS at {k} features" + (" (all features where d < 120)" if k == 120 else ""))
        out += table(res, man, FILTERS, f"@{k}", "duel_f")[0]
    out.append("\n2. HYBRIDS: accuracy at the size of rule B1 (reference DUEL-H; k = features kept)")
    L, infos["hybrids"] = table(res, man, HYBRIDS, "B1", "duel_h", classes=classes, show_k=True)
    out += L
    out.append("\n3. SENSITIVITY: accuracy at the size of the highest CV accuracy (reference DUEL-H)")
    L, infos["sensitivity"] = table(res, man, HYBRIDS, "max", "duel_h", show_k=True)
    out += L
    out.append("\n4. SUBSET FILTERS at their own size, next to DUEL-H at its B1 size")
    key = {nm: "own" for nm in SUBSETS}
    key["duel_h"] = "B1"
    L, infos["subsets"] = table(res, man, SUBSETS + ["duel_h"], key, "duel_h", show_k=True)
    out += L
    out.append("\n5. TEXTURE BANKS one by one: hybrids at the B1 size")
    out += by_bank(res, man, HYBRIDS, "B1", "duel_h")
    out.append("\n6. RUN TIMES (seconds per bundle and replicate; the hybrid step is not included)")
    out += times(res, man, H.ALL_NAMES)
    out.append("\n7. FAILURES AND SELECTORS NOT RUN")
    out += failures(res)
    out.append("\n8. RANKINGS SHORTER THAN K (evaluated with their whole list at the larger sizes)")
    out += short_lists(res)
    return "\n".join(out), infos


def main(res=HB / "results", manifest=HB / "data" / "MANIFEST.json"):
    man = json.loads(Path(manifest).read_text())
    txt, _ = build(res, man)
    print(txt)
    (res / "BOARD.txt").write_text(txt + "\n")
    write_values(res, man, H.ALL_NAMES, res / "VALUES.csv")


if __name__ == "__main__":
    main()
