#!/usr/bin/env python3
"""Tables of the exploratory additions (PLAN.md): the registered held-back tables extended with the added selectors,
the all-features and random rows, the other classifiers, stability and run times.

Reads heldback/results/ (registered, read-only), exploratory/results/ and the development results of the added
selectors. Writes exploratory/BOARD_X.txt (text) and exploratory/values_x.json (the numbers used by the paper).
The aggregation and the statistics are those of the registered board (competitors/heldback_board.py): one value per
dataset = mean over replicates, then banks; Friedman over the selectors that ran on every dataset; two-sided Wilcoxon
signed-rank test of DUEL against a selector on the datasets where both ran; Holm; ties within 0.1 point. main() first
recomputes the registered tables with this code and checks them against heldback/results/BOARD.txt."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

HERE = Path(__file__).resolve().parent
PB = HERE.parent
sys.path.insert(0, str(PB / "paper_ind" / "figures" / "src"))
import hb  # noqa: E402  (the paper's loader of the registered results)

RES = HERE / "results"
TIE = 0.1
SIZES6 = (5, 10, 20, 40, 60, 120)
ADDED = ["ols", "lassonet", "stg"]                    # "stg" = the candidate kept on development data
XNAME = {"ols": "OLS (FastCan)", "lassonet": "LassoNet", "stg": "STG", "random": "Random ranking", "all": "All features"}
NAME = {**hb.NAME, **XNAME}
CLASSIFIERS = ("L1 1-NN", "L2 1-NN", "L1 5-NN", "LDA")


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def wil(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


# ------------------------------------------------------------------------------------------------- loading
def stg_name():
    f = RES / "stg_choice.json"
    return json.loads(f.read_text())["choice"] if f.exists() else None


def added_runs():
    """(bundle, replicate) -> name -> run record (as hb.runs()), for the added selectors; 'stg' = the kept candidate."""
    import math
    out, keep = {}, stg_name()
    for f in sorted((RES / "heldback").glob("*/r*/*.npz")):
        name = "stg" if f.stem == keep else f.stem
        if name not in ADDED:
            continue
        z = np.load(f)
        cv, nq = z["cv"].astype(np.float64), int(z["nq"])
        best = cv.max()
        out.setdefault((f.parent.parent.name, int(f.parent.name[1:])), {})[name] = dict(
            order=z["order"], acc=z["accT"].astype(np.float64) * 100, cv=cv * 100, nq=nq, d=int(z["d"]),
            device=str(z["device"]), secs=float(z["secs"]),
            kb1=int(np.nonzero(cv >= best - math.sqrt(best * (1 - best) / nq))[0].max()) + 1,
            kmax=int(np.nonzero(cv == best)[0].min()) + 1)
    return out


def readout_files():
    return {(f.parent.name, int(f.stem[1:])): np.load(f, allow_pickle=False) for f in sorted((RES / "readouts").glob("*/r*.npz"))}


def per_dataset(get):
    """get(bundle, rep) -> value or None; mean over replicates then banks; nan where something is missing."""
    out = []
    for ds in hb.DS:
        vals = []
        for b in hb.BANKS[ds]:
            v = [get(b, rep) for rep in range(hb.REPS[ds])]
            vals.append(None if any(x is None for x in v) else float(np.mean(v)))
        out.append(np.nan if any(v is None for v in vals) else float(np.mean(vals)))
    return np.array(out)


# ---------------------------------------------------------------------------------------------- one table
def table(values, ref, family=None):
    """values: {selector: array over the 14 datasets (nan = did not run there)}. Returns rows and the Friedman test.
    Ranks and 'worst' use the selectors that ran on every dataset. family: the selectors whose p-values are
    Holm-corrected together (default: every selector but `ref`)."""
    names = list(values)
    full = [n for n in names if not np.any(np.isnan(values[n]))]
    M = np.array([values[n] for n in full])
    st, pf = friedmanchisquare(*M) if len(full) > 2 else (np.nan, np.nan)
    ranks = dict(zip(full, np.mean([rankdata(-M[:, j]) for j in range(M.shape[1])], 0)))
    best = M.max(0)
    rows, pv = {}, {}
    for n in names:
        v = values[n]
        ok = ~np.isnan(v) & ~np.isnan(values[ref])
        dif = values[ref][ok] - v[ok]                                   # DUEL minus the selector
        rows[n] = dict(n=int(ok.sum()), mean=float(np.nanmean(v)), duel=float(np.mean(values[ref][ok])),
                       diff=float(np.mean(v[ok] - values[ref][ok])), rank=float(ranks[n]) if n in ranks else None,
                       worst=float(np.max(best - v)) if n in ranks else None,
                       W=int((dif > TIE).sum()), T=int((np.abs(dif) <= TIE).sum()), L=int((dif < -TIE).sum()))
        if n != ref:
            pv[n] = wil(dif)
    fam = [n for n in (family or pv) if n in pv]
    for n, p in zip(fam, holm([pv[n] for n in fam])):
        rows[n]["p"] = float(p)
    for n in pv:
        rows[n]["p_raw"] = pv[n]
    return rows, dict(chi2=float(st), p=float(pf), k=len(full))


def show(title, rows, order, fried, extra=""):
    L = [title, f"Friedman over the {fried['k']} selectors that ran on every dataset: chi2 = {fried['chi2']:.1f}, p = {fried['p']:.2g}{extra}",
         f"{'selector':18s} {'n':>2s} {'mean':>6s} {'diff':>6s} {'rank':>5s} {'worst':>6s} {'W/T/L':>8s} {'p Holm':>7s} {'p raw':>7s}"]
    for n in order:
        r = rows[n]
        f = lambda x, w=6, d=2: (f"{x:{w}.{d}f}" if x is not None else " " * (w - 1) + "-")         # noqa: E731
        L.append(f"{NAME.get(n, n)[:18]:18s} {r['n']:2d} {r['mean']:6.2f} {r['diff']:+6.2f} {f(r['rank'], 5, 1)} {f(r['worst'])} "
                 f"{r['W']:>2d}/{r['T']}/{r['L']:<2d} " + (f"{r['p']:7.3f}" if "p" in r else "      -") + (f" {r['p_raw']:7.3f}" if "p_raw" in r else ""))
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------------- stability
def nogueira(sets, d):
    """Stability estimator of Nogueira, Sechidis & Brown (JMLR 2018) for M feature sets among d features."""
    M = len(sets)
    Z = np.zeros((M, d))
    for i, s in enumerate(sets):
        Z[i, list(s)] = 1
    p = Z.mean(0)
    kbar = Z.sum(1).mean()
    den = (kbar / d) * (1 - kbar / d)
    return float(1 - (M / (M - 1) * p * (1 - p)).mean() / den) if den > 0 else float("nan")


# -------------------------------------------------------------------------------------------------- main
def main():
    out, V = [], {}
    R = hb.runs()
    print(hb.check())
    # ---- 0. this code reproduces the registered tables
    filt_reg = {n: hb.fixed(n) for n in hb.FILT}
    hyb_reg = {n: hb.at_b1(n) for n in hb.HYB}
    for sec, vals, ref in (("1.", filt_reg, "duel_f"), ("2.", hyb_reg, "duel_h")):
        rows, fr = table(vals, ref)
        brd, _ = hb.board(sec)
        for n, r in rows.items():
            b = brd[n]
            assert abs(r["mean"] - float(b["mean"])) < 0.006, (sec, n, r["mean"], b["mean"])
            if n != ref and b.get("p"):
                assert abs(r["p"] - float(b["p"])) < 0.0006, (sec, n, r["p"], b["p"])
    out.append("0. CHECK: the registered filter and hybrid tables are reproduced by this code (means and Holm p-values\n"
               "   equal to heldback/results/BOARD.txt).\n")
    A, RO = added_runs(), readout_files()
    have = sorted({n for v in A.values() for n in v})
    out.append(f"Added selectors with held-back results: {', '.join(have) or 'none yet'}; STG candidate kept: {stg_name()}; "
               f"readout files: {len(RO)} of 62.\n")
    V["stg_choice"] = json.loads((RES / "stg_choice.json").read_text()) if (RES / "stg_choice.json").exists() else None

    def get_added(name, fn):
        return lambda b, rep: fn(A[(b, rep)][name]) if name in A.get((b, rep), {}) else None

    fixed = lambda r: float(np.mean([hb.at(r, k) for k in hb.SIZES]))        # noqa: E731
    b1 = lambda r: float(hb.at(r, r["kb1"]))                                  # noqa: E731

    def rand(fn):                       # fn(acc curve in %, cv curve, nq) -> value; mean over the 20 draws
        def g(b, rep):
            z = RO.get((b, rep))
            if z is None:
                return None
            return float(np.mean([fn(z["rand_accT"][i] * 100, z["rand_cv"][i], int(z["rand_nq"])) for i in range(len(z["rand_accT"]))]))
        return g

    def kb1(cv, nq):
        best = cv.max()
        return int(np.nonzero(cv >= best - np.sqrt(best * (1 - best) / nq))[0].max()) + 1

    at = lambda a, k: a[min(k, len(a)) - 1]                                   # noqa: E731
    # ---- 1. filters, extended
    filt = dict(filt_reg)
    for n in have:
        filt[n] = per_dataset(get_added(n, fixed))
    if RO:
        filt["random"] = per_dataset(rand(lambda a, cv, nq: float(np.mean([at(a, k) for k in hb.SIZES]))))
    new = [n for n in filt if n not in filt_reg]
    if new:
        rows_new, fr = table(filt, "duel_f", family=new)
        rows_all, _ = table(filt, "duel_f")
        reg_rows, reg_fr = table(filt_reg, "duel_f")
        order = sorted(filt, key=lambda n: -np.nanmean(filt[n]) if not np.isnan(np.nanmean(filt[n])) else 0)
        out.append(show("1. FILTERS, mean TEST accuracy over 5, 10, 20, 40, 60 features (L1 1-NN). Added rows: "
                        + ", ".join(NAME[n] for n in new) + ".\n   p Holm: over the added rows only (registered rows: not corrected here).",
                        rows_new, order, fr))
        sig_reg = [n for n in reg_rows if reg_rows[n].get("p", 1) < 0.05]
        sig_enl = [n for n in sig_reg if rows_all[n]["p"] < 0.05]
        out.append(f"   Enlarged Holm family ({len(rows_all) - 1} selectors): {len(sig_enl)} of the {len(sig_reg)} registered significant "
                   f"comparisons stay below 0.05" + ("" if len(sig_enl) == len(sig_reg) else "; lost: " + ", ".join(NAME[n] for n in sig_reg if n not in sig_enl))
                   + ".\n   Added rows under the enlarged family: " + ", ".join(f"{NAME[n]} p = {rows_all[n]['p']:.3f}" for n in new) + "\n")
        V["filters"] = dict(rows=rows_new, rows_enlarged=rows_all, friedman=fr, order=order, new=new,
                            per_dataset={n: [None if np.isnan(x) else float(x) for x in filt[n]] for n in new + ["duel_f", "jm_pool"]},
                            enlarged_kept=len(sig_enl), registered_sig=len(sig_reg))
        V["filters_by_size"] = {}
        for k in SIZES6:
            vals = {n: np.array(hb.per_dataset(n, lambda r, k=k: hb.at(r, k)), float) for n in hb.FILT}
            for n in have:
                vals[n] = per_dataset(get_added(n, lambda r, k=k: float(hb.at(r, k))))
            if RO:
                vals["random"] = per_dataset(rand(lambda a, cv, nq, k=k: float(at(a, k))))
            V["filters_by_size"][str(k)] = {n: float(np.nanmean(v)) for n, v in vals.items()}
        out.append("   Mean accuracy at each size:\n   " + f"{'selector':18s}" + "".join(f"{k:>7d}" for k in SIZES6) + "\n" + "\n".join(
            "   " + f"{NAME[n][:18]:18s}" + "".join(f"{V['filters_by_size'][str(k)][n]:7.2f}" for k in SIZES6) for n in ["duel_f", "jm_pool"] + new) + "\n")
    # ---- 2. hybrids, extended (+ all features)
    hyb = dict(hyb_reg)
    kept = {n: np.array(hb.per_dataset(n, lambda r: float(r["kb1"])), float) for n in hb.HYB}
    for n in have:
        hyb[n] = per_dataset(get_added(n, b1))
        kept[n] = per_dataset(get_added(n, lambda r: float(r["kb1"])))
    if RO:
        hyb["random"] = per_dataset(rand(lambda a, cv, nq: float(at(a, kb1(cv, nq)))))
        kept["random"] = per_dataset(rand(lambda a, cv, nq: float(min(kb1(cv, nq), len(a)))))
        hyb["all"] = per_dataset(lambda b, rep: float(RO[(b, rep)]["allfeat"]) * 100 if (b, rep) in RO else None)
    newh = [n for n in hyb if n not in hyb_reg]
    if newh:
        fam = [n for n in newh if n != "all"]
        rows_new, fr = table({n: v for n, v in hyb.items() if n != "all"}, "duel_h", family=fam)
        rows_all, _ = table({n: v for n, v in hyb.items() if n != "all"}, "duel_h")
        reg_rows, _ = table(hyb_reg, "duel_h")
        order = sorted([n for n in hyb if n != "all"], key=lambda n: -np.nanmean(hyb[n]))
        for n in rows_new:
            rows_new[n]["k"] = float(np.nanmean(kept[n]))
        out.append(show("2. HYBRIDS, TEST accuracy at the size of rule B1 (L1 1-NN). Added rows: " + ", ".join(NAME[n] for n in fam)
                        + ".\n   p Holm: over the added rows only.", rows_new, order, fr))
        out.append("   Mean number of features kept: " + ", ".join(f"{NAME[n]} {rows_new[n]['k']:.1f}" for n in ["duel_h"] + fam) + "\n")
        sig_reg = [n for n in reg_rows if reg_rows[n].get("p", 1) < 0.05]
        sig_enl = [n for n in sig_reg if rows_all[n]["p"] < 0.05]
        out.append(f"   Enlarged Holm family ({len(rows_all) - 1} selectors): {len(sig_enl)} of the {len(sig_reg)} registered significant "
                   f"comparisons stay below 0.05" + ("" if len(sig_enl) == len(sig_reg) else "; lost: " + ", ".join(NAME[n] for n in sig_reg if n not in sig_enl))
                   + ".\n   Added rows under the enlarged family: " + ", ".join(f"{NAME[n]} p = {rows_all[n]['p']:.3f}" for n in fam) + "\n")
        V["hybrids"] = dict(rows=rows_new, rows_enlarged=rows_all, friedman=fr, order=order, new=fam,
                            per_dataset={n: [None if np.isnan(x) else float(x) for x in hyb[n]] for n in newh + ["duel_h"]},
                            enlarged_kept=len(sig_enl), registered_sig=len(sig_reg))
        if "all" in hyb:
            a, dh = hyb["all"], hyb["duel_h"]
            dif = dh - a
            allrow = dict(mean=float(a.mean()), duel=float(dh.mean()), diff=float((a - dh).mean()), W=int((dif > TIE).sum()),
                          T=int((np.abs(dif) <= TIE).sum()), L=int((dif < -TIE).sum()), p=wil(dif),
                          per_dataset=[float(x) for x in a], duel_per_dataset=[float(x) for x in dh])
            # every registered hybrid against all features (descriptive): how many datasets each is above all features
            above = {n: int(np.sum(hyb[n] - a > TIE)) for n in hyb if n != "all" and not np.any(np.isnan(hyb[n]))}
            allrow["above"] = above
            allrow["best_hybrid_above"] = int(np.sum(np.max([hyb[n] for n in above], 0) - a > TIE))
            V["all_features"] = allrow
            out.append("2b. ALL FEATURES (L1 1-NN on every feature of the bundle), against DUEL-H at its B1 size\n"
                       f"   all features {allrow['mean']:.2f}, DUEL-H {allrow['duel']:.2f} (difference {-allrow['diff']:+.2f} for DUEL-H); "
                       f"DUEL-H wins/ties/losses {allrow['W']}/{allrow['T']}/{allrow['L']}; Wilcoxon p = {allrow['p']:.3f}\n   "
                       + "  ".join(f"{hb.DSNAME[d][:9]}:{x:.1f}|{y:.1f}" for d, x, y in zip(hb.DS, a, dh)) + "   (all | DUEL-H)\n")
    # ---- 3. other classifiers on the saved rankings
    if RO:
        nm_all = sorted({str(n) for z in RO.values() for n in z["names"]})
        keep = stg_name()
        lab = lambda n: "stg" if n == keep else n                               # noqa: E731
        bad = [(k, str(n)) for k, z in RO.items() for n, c in zip(z["names"], z["check"]) if not c]
        # size of each failure: largest |recomputed - saved| (points) at the six sizes, and where the saved curve was computed
        worst, devs = 0.0, set()
        for (b, rep), n in bad:
            z = RO[(b, rep)]
            i = [str(x) for x in z["names"]].index(n)
            f = PB / "heldback" / "results" / b / f"r{rep}" / f"{n}.npz"
            if not f.exists():
                f = RES / "heldback" / b / f"r{rep}" / f"{n}.npz"
            s = np.load(f)
            acc = s["accT"].astype(np.float64)
            sav = np.array([acc[min(k, len(acc)) - 1] for k in SIZES6])
            worst = max(worst, float(np.abs(z["acc"][i, 0, :] - sav).max() * 100))
            devs.add(str(s["device"]))
        out.append(f"3. OTHER CLASSIFIERS on the saved rankings (filter view). L1 1-NN recomputed = saved curves: "
                   + ("yes, on every run" if not bad else
                      f"{len(bad)} rankings not bit-identical (largest difference {worst:.1e} points; saved curves computed on: "
                      f"{', '.join(sorted(devs))}): 32-bit rounding of the same predictions") + "\n")
        V["readout_check_failures"] = len(bad)
        V["readout_check_largest_difference_points"] = worst
        V["readout_check_failure_devices"] = sorted(devs)
        V["classifiers"] = {}
        sels = [n for n in hb.FILT] + [n for n in nm_all if lab(n) in ADDED] + ["random"]
        for ci, cname in enumerate(CLASSIFIERS):
            vals = {}
            for n in sels:
                def g(b, rep, n=n):
                    z = RO.get((b, rep))
                    if z is None:
                        return None
                    names = [str(x) for x in z["names"]]
                    if n == "random":
                        idx = [names.index(f"rand{i}") for i in range(5) if f"rand{i}" in names]
                        return float(np.mean([z["acc"][i, ci, :5].mean() for i in idx]) * 100) if idx else None
                    return float(z["acc"][names.index(n), ci, :5].mean() * 100) if n in names else None
                vals[lab(n)] = per_dataset(g)
            rows, fr = table(vals, "duel_f")
            order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
            out.append(show(f"3.{ci + 1}. {cname}: mean TEST accuracy over 5, 10, 20, 40, 60 features; DUEL-F against each (Holm over the table)",
                            rows, order, fr))
            V["classifiers"][cname] = dict(rows=rows, friedman=fr, order=order,
                                           duel_rank_pos=order.index("duel_f") + 1, n_sig=sum(1 for n in rows if rows[n].get("p", 1) < 0.05),
                                           n_rows=len(rows) - 1)
    # ---- 4. stability
    stab = {}
    AR = {k: {**R.get(k, {}), **A.get(k, {})} for k in set(R) | set(A)}
    for n in hb.FILT + ["duel_h", "wrapper"] + have:
        per_k = {}
        for k in (10, 20, 40, 60):
            vals = []
            for ds in hb.NUM:
                runs = [AR.get((ds, rep), {}).get(n) for rep in range(5)]
                if any(r is None for r in runs):
                    vals = None
                    break
                vals.append(nogueira([set(int(j) for j in r["order"][:k]) for r in runs], runs[0]["d"]))
            if vals is not None:
                per_k[k] = float(np.mean(vals))
        if per_k:
            stab[n] = dict(per_k=per_k, mean=float(np.mean(list(per_k.values()))))
    V["stability"] = stab
    out.append("4. STABILITY of the selected sets (Nogueira et al. 2018) over the 5 replicates, mean over the 10 numerical datasets\n"
               f"{'selector':18s} {'k=10':>6s} {'k=20':>6s} {'k=40':>6s} {'k=60':>6s} {'mean':>6s}\n" + "\n".join(
                   f"{NAME.get(n, n)[:18]:18s} " + " ".join(f"{s['per_k'][k]:6.3f}" for k in (10, 20, 40, 60)) + f" {s['mean']:6.3f}"
                   for n, s in sorted(stab.items(), key=lambda t: -t[1]["mean"])) + "\n")
    # ---- 5. run times of the added selectors
    if A:
        V["times"] = {}
        L = ["5. RUN TIMES of the added selectors (seconds per run)"]
        for n in have:
            g = [r[n]["secs"] for r in A.values() if n in r and r[n]["device"].startswith("cuda")]
            c = [r[n]["secs"] for r in A.values() if n in r and not r[n]["device"].startswith("cuda")]
            V["times"][n] = dict(n_gpu=len(g), median_gpu=float(np.median(g)) if g else None, max_gpu=float(np.max(g)) if g else None,
                                 n_cpu=len(c), median_cpu=float(np.median(c)) if c else None, total_h=float((sum(g) + sum(c)) / 3600))
            L.append(f"   {NAME[n]:14s} GPU runs {len(g):2d}" + (f" median {np.median(g):6.1f} max {np.max(g):7.1f}" if g else "")
                     + f" | CPU runs {len(c):2d}" + (f" median {np.median(c):6.1f}" if c else "") + f" | total {(sum(g) + sum(c)) / 3600:.2f} h")
        fails = sorted((RES / "heldback").glob("*/r*/*.failed.json"))
        V["failures"] = [dict(bundle=f.parent.parent.name, rep=f.parent.name, name=f.name.split(".")[0], **json.loads(f.read_text())) for f in fails]
        L.append(f"   failures: {len(fails)}" + "".join(f"\n     {x['bundle']} {x['rep']} {x['name']}: {x['reason'][:120]}" for x in V["failures"]))
        out.append("\n".join(L) + "\n")
    txt = "EXPLORATORY ADDITIONS to the held-back comparison of Paper B (PLAN.md). Not part of the registered run.\n\n" + "\n".join(out)
    (HERE / "BOARD_X.txt").write_text(txt)
    (HERE / "values_x.json").write_text(json.dumps(V, indent=1))
    print(txt)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
