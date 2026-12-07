#!/usr/bin/env python3
"""Tables of the classifier study of 2026-11-27 (exploratory; PLAN.md, Record entry of that day). Held-back data.

Reads (read-only) the registered results (L1 1-NN curves of every ranking), the results of the additions of
2026-11-20, and classifiers/results/heldback/ (run_clf.py: nearest class mean, Gaussian naive Bayes, LDA along the same
rankings, with the cross-validated accuracy of the classifier itself). Writes BOARD_CLF.txt and values_clf.json.

Aggregation and statistics are those of the registered board (exploratory/board_x.py, table()): one value per dataset
= mean over replicates, then banks; Friedman; two-sided Wilcoxon signed-rank test against the reference row, Holm
within the table; ties within 0.1 point. Only the datasets whose runs are all finished are used (stated in the file)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(EX))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import board_x as BX  # noqa: E402  (table(), show(), added_runs(), readout_files(); it imports hb)

hb = BX.hb
RES = HERE / "results" / "heldback"
CLF = ("ncm", "gnb", "lda")
CNAME = {"l1": "L1 1-NN", "ncm": "nearest class mean", "gnb": "naive Bayes", "lda": "LDA"}
SIZES = hb.SIZES
RAND = [f"rand{i}" for i in range(5)]
BUNDLE_DS = {b: ds for ds in hb.DS for b in hb.BANKS[ds]}


def b1(cv, nq):
    cv = np.asarray(cv, float)
    best = float(np.max(cv))
    return int(np.flatnonzero(cv >= best - np.sqrt(best * (1 - best) / nq))[-1]) + 1


def load():
    """(bundle, rep) -> ranking -> classifier -> dict(acc (L,) in %, cv (L,), nq, kb1). Classifier 'l1' = the registered
    L1 1-NN curves (registered run, additions of 2026-11-20, random rankings of part A2)."""
    R, A, RO = hb.runs(), BX.added_runs(), BX.readout_files()
    out = {}
    for f in sorted(RES.glob("*/r*.npz")):
        key = (f.parent.name, int(f.stem[1:]))
        z = np.load(f)
        nq = int(z["nq"])
        d = {}
        for i, name in enumerate(str(x) for x in z["names"]):
            L = int(z["length"][i])
            rec = {}
            for j, c in enumerate(CLF):
                cv = z["cv"][i, j, :L]
                rec[c] = dict(acc=z["acc"][i, j, :L] * 100, cv=cv, nq=nq, kb1=b1(cv, nq))
            if name in RAND:
                r = RO[key]
                k = int(name[4:])
                acc, cv, n1 = r["rand_accT"][k].astype(float) * 100, r["rand_cv"][k].astype(float), int(r["rand_nq"])
            else:
                s = (A.get(key, {}) if name in BX.ADDED else R[key])[name]
                acc, cv, n1 = np.asarray(s["acc"], float), np.asarray(s["cv"], float) / 100, int(s["nq"])
            assert len(acc) == L and n1 == nq, (key, name, len(acc), L, n1, nq)
            rec["l1"] = dict(acc=acc, cv=cv, nq=nq, kb1=b1(cv, nq))
            d[name] = rec
        out[key] = d
    return out


def per_dataset(D, DS, get):
    """get(record of one run) -> value or None; mean over replicates then banks, nan if a run or a ranking is missing."""
    out = []
    for ds in DS:
        vals = []
        for b in hb.BANKS[ds]:
            v = [get(D[(b, rep)]) if (b, rep) in D else None for rep in range(hb.REPS[ds])]
            vals.append(None if any(x is None for x in v) else float(np.mean(v)))
        out.append(np.nan if any(v is None for v in vals) else float(np.mean(vals)))
    return np.array(out)


def at(rec, k):
    return float(rec["acc"][min(k, len(rec["acc"])) - 1])


def choose(run_rec, cands):
    """The classifier with the highest cross-validated accuracy at its own B1 size (first of `cands` on a tie)."""
    best = max(cands, key=lambda c: (run_rec[c]["cv"][run_rec[c]["kb1"] - 1], -cands.index(c)))
    return best


def main():
    D = load()
    DS = [ds for ds in hb.DS if all((b, rep) in D for b in hb.BANKS[ds] for rep in range(hb.REPS[ds]))]
    out, V = [], dict(datasets=DS)
    out.append("CLASSIFIER STUDY of 2026-11-27 (exploratory; PLAN.md, Record). Held-back data, saved rankings, no selector run.\n"
               f"Datasets with every run finished: {len(DS)} of 14" + ("" if len(DS) == 14 else " (" + ", ".join(hb.DSNAME[d] for d in DS) + ")") + ".\n"
               "Classifiers: L1 1-NN = the registered curves; nearest class mean, Gaussian naive Bayes, LDA (Ledoit-Wolf) = clf.py,\n"
               "scikit-learn defaults. 'Random' = mean of the first 5 random rankings of part A2.\n")
    sels_f = list(hb.FILT) + list(BX.ADDED)
    sels_h = list(hb.HYB) + list(BX.ADDED)

    def val(sel, fn):
        if sel == "random":
            def g(run):
                v = [fn(run[r]) if r in run else None for r in RAND]
                return None if any(x is None for x in v) else float(np.mean(v))
        else:
            def g(run):
                return fn(run[sel]) if sel in run else None
        return per_dataset(D, DS, g)

    # ---- 1. filter view
    out.append("1. FILTER VIEW: mean TEST accuracy over 5, 10, 20, 40, 60 features; DUEL-F against each (Holm over the table)\n")
    V["filter"] = {}
    for c in ("l1",) + CLF:
        vals = {s: val(s, lambda rec, c=c: float(np.mean([at(rec[c], k) for k in SIZES]))) for s in sels_f + ["random"]}
        rows, fr = BX.table(vals, "duel_f")
        order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
        out.append(BX.show(f"1.{(('l1',) + CLF).index(c) + 1} {CNAME[c]}", rows, order, fr))
        full = [n for n in order if rows[n]["rank"] is not None]
        V["filter"][c] = dict(rows=rows, friedman=fr, order=order, position=full.index("duel_f") + 1, n_full=len(full),
                              n_sig=sum(1 for n in rows if rows[n].get("p", 1) < 0.05), n_rows=len(rows) - 1,
                              per_dataset={n: [None if np.isnan(x) else float(x) for x in vals[n]] for n in ("duel_f", "jm_pool")})
        V["filter"][c]["by_size"] = {str(k): {s: float(np.nanmean(val(s, lambda rec, c=c, k=k: at(rec[c], k)))) for s in sels_f + ["random"]}
                                     for k in (5, 10, 20, 40, 60, 120)}
    # ---- 2. hybrid view: the classifier chooses the size of every ranking (rule B1 on its own cross-validation)
    out.append("2. HYBRID VIEW: the classifier itself chooses the size of each ranking (rule B1 on its cross-validated accuracy);\n"
               "   TEST accuracy at that size. Reference row: DUEL-F's ranking. 'DUEL-H' = the saved list of DUEL-H, whose pair\n"
               "   starts were arbitrated by the L1 1-NN. For the L1 1-NN this is the registered hybrid table with DUEL-F as reference.\n")
    V["hybrid"] = {}
    for c in ("l1",) + CLF:
        vals = {s: val(s, lambda rec, c=c: at(rec[c], rec[c]["kb1"])) for s in sels_h + ["random"]}
        kept = {s: val(s, lambda rec, c=c: float(rec[c]["kb1"])) for s in sels_h + ["random"]}
        rows, fr = BX.table(vals, "duel_f")
        order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
        out.append(BX.show(f"2.{(('l1',) + CLF).index(c) + 1} {CNAME[c]}", rows, order, fr))
        out.append("   mean number of features kept: " + ", ".join(f"{BX.NAME.get(s, s)} {np.nanmean(kept[s]):.0f}" for s in order[:6]) + "\n")
        full = [n for n in order if rows[n]["rank"] is not None]
        V["hybrid"][c] = dict(rows=rows, friedman=fr, order=order, position=full.index("duel_f") + 1, n_full=len(full),
                              n_sig=sum(1 for n in rows if rows[n].get("p", 1) < 0.05), n_rows=len(rows) - 1,
                              kept={s: float(np.nanmean(kept[s])) for s in vals},
                              per_dataset={n: [None if np.isnan(x) else float(x) for x in vals[n]] for n in ("duel_f", "duel_h", "jm_pool")})
    # ---- 3. the classifiers on DUEL's ranking, each at the size it chooses
    out.append("3. DUEL-F's RANKING under each classifier, at the size that the classifier chooses (B1), per dataset\n"
               f"   {'dataset':12s} {'C':>4s} " + " ".join(f"{CNAME[c][:12]:>13s}" for c in ("l1",) + CLF) + "   best")
    M = {c: val("duel_f", lambda rec, c=c: at(rec[c], rec[c]["kb1"])) for c in ("l1",) + CLF}
    K = {c: val("duel_f", lambda rec, c=c: float(rec[c]["kb1"])) for c in ("l1",) + CLF}
    wins = {c: 0 for c in ("l1",) + CLF}
    for i, ds in enumerate(DS):
        v = [M[c][i] for c in ("l1",) + CLF]
        w = (("l1",) + CLF)[int(np.argmax(v))]
        wins[w] += 1
        out.append(f"   {hb.DSNAME[ds][:12]:12s} {hb.CLASSES[ds]:4d} " + " ".join(f"{M[c][i]:8.2f} ({K[c][i]:3.0f})" for c in ("l1",) + CLF) + f"   {CNAME[w]}")
    out.append(f"   {'mean':12s} {'':4s} " + " ".join(f"{M[c].mean():8.2f} ({K[c].mean():3.0f})" for c in ("l1",) + CLF))
    out.append("   best classifier, number of datasets: " + ", ".join(f"{CNAME[c]} {wins[c]}" for c in wins) + "   (features kept in brackets)\n")
    V["duel_f_levels"] = {c: dict(mean=float(M[c].mean()), per_dataset=[float(x) for x in M[c]], kept=[float(x) for x in K[c]], best_on=wins[c]) for c in M}
    for c in CLF:
        dif = M[c] - M["l1"]
        V["duel_f_levels"][c].update(diff=float(dif.mean()), W=int((dif > BX.TIE).sum()), T=int((np.abs(dif) <= BX.TIE).sum()),
                                     L=int((dif < -BX.TIE).sum()), p=BX.wil(dif))
        out.append(f"   {CNAME[c]} minus L1 1-NN on DUEL-F's ranking: {dif.mean():+.2f} points; higher / tied / lower on "
                   f"{V['duel_f_levels'][c]['W']}/{V['duel_f_levels'][c]['T']}/{V['duel_f_levels'][c]['L']} datasets; Wilcoxon p = {V['duel_f_levels'][c]['p']:.3f}")
    out.append("")
    # ---- 4. the classifier is chosen by cross-validation
    out.append("4. CHOICE OF THE CLASSIFIER BY CROSS-VALIDATION: for each ranking and run, the classifier with the highest\n"
               "   cross-validated accuracy at its own B1 size (a tie goes to the first one listed); TEST accuracy of that classifier.\n")
    V["choice"] = {}
    for tag, cands in (("L1 1-NN or LDA", ["l1", "lda"]), ("L1 1-NN, LDA, nearest class mean or naive Bayes", ["l1", "lda", "ncm", "gnb"])):
        def fn(rec, cands=cands):
            c = choose(rec, cands)
            return at(rec[c], rec[c]["kb1"])
        vals = {s: val(s, fn) for s in sels_h + ["random"]}
        rows, fr = BX.table(vals, "duel_f")
        order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
        out.append(BX.show(f"4.{len(V['choice']) + 1} choice among: {tag}", rows, order, fr))
        base = val("duel_f", lambda rec: at(rec["l1"], rec["l1"]["kb1"]))
        dif = vals["duel_f"] - base
        picked = {c: 0 for c in cands}
        nruns = 0
        for key, run in D.items():
            if BUNDLE_DS[key[0]] in DS:
                picked[choose(run["duel_f"], cands)] += 1
                nruns += 1
        oracle = np.max([val("duel_f", lambda rec, c=c: at(rec[c], rec[c]["kb1"])) for c in cands], 0)
        V["choice"][tag] = dict(rows=rows, friedman=fr, order=order, duel=float(vals["duel_f"].mean()), l1_only=float(base.mean()),
                                gain=float(dif.mean()), W=int((dif > BX.TIE).sum()), T=int((np.abs(dif) <= BX.TIE).sum()),
                                L=int((dif < -BX.TIE).sum()), p=BX.wil(dif), picked=picked, runs=nruns, oracle=float(oracle.mean()),
                                per_dataset=[float(x) for x in vals["duel_f"]], l1_per_dataset=[float(x) for x in base])
        out.append(f"   DUEL-F's ranking: with the choice {vals['duel_f'].mean():.2f}, with the L1 1-NN alone {base.mean():.2f} "
                   f"({dif.mean():+.2f}; higher / tied / lower on {V['choice'][tag]['W']}/{V['choice'][tag]['T']}/{V['choice'][tag]['L']} datasets; "
                   f"Wilcoxon p = {V['choice'][tag]['p']:.3f}); best classifier known in advance: {oracle.mean():.2f}\n"
                   f"   classifier chosen on the {nruns} runs: " + ", ".join(f"{CNAME[c]} {picked[c]}" for c in cands) + "\n"
                   "   per dataset (choice | L1 1-NN alone): " + "  ".join(f"{hb.DSNAME[d][:9]}:{a:.1f}|{b:.1f}" for d, a, b in zip(DS, vals["duel_f"], base)) + "\n")
    # ---- 5. what each ranking gains or loses when another classifier replaces the L1 1-NN (each at its own B1 size)
    out.append("5. EACH RANKING under the four classifiers, each at the size it chooses (B1): mean over the datasets, and its place among\n"
               "   the rankings that ran on every dataset (1 = highest mean). Sorted by the L1 1-NN column.\n"
               f"   {'ranking':18s} " + " ".join(f"{CNAME[c][:12]:>17s}" for c in ("l1",) + CLF) + "   LDA minus L1 1-NN")
    H = {c: {s: val(s, lambda rec, c=c: at(rec[c], rec[c]["kb1"])) for s in sels_h + ["random"]} for c in ("l1",) + CLF}
    full = [s for s in sels_h + ["random"] if not np.isnan(H["l1"][s]).any()]
    place = {c: {s: 1 + sum(H[c][t].mean() > H[c][s].mean() for t in full if t != s) for s in full} for c in H}
    V["transfer"] = {}
    for s in sorted(full, key=lambda n: -H["l1"][n].mean()):
        V["transfer"][s] = {c: dict(mean=float(H[c][s].mean()), place=int(place[c][s])) for c in H}
        out.append(f"   {BX.NAME.get(s, s)[:18]:18s} " + " ".join(f"{H[c][s].mean():10.2f} ({place[c][s]:2d})  " for c in ("l1",) + CLF)
                   + f"   {H['lda'][s].mean() - H['l1'][s].mean():+6.2f}")
    out.append(f"   (places among {len(full)} rankings)\n")
    txt = "\n".join(out)
    (HERE / "BOARD_CLF.txt").write_text(txt)
    (HERE / "values_clf.json").write_text(json.dumps(V, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
