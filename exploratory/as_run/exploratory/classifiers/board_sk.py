#!/usr/bin/env python3
"""Tables of the scikit-learn pass of the classifier study (sk_readouts.py): logistic regression, linear SVM, RBF SVM
and random forest on the saved rankings, filter view, on the held-back datasets other than STex and ALOT; and every
classifier of the study with ALL the features against DUEL-F's first 60 and 120 features under the same classifier.
Statistics as the registered board (exploratory/board_x.py). Writes BOARD_SK.txt and values_sk.json."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
sys.path.insert(0, str(EX))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import board_x as BX  # noqa: E402

hb = BX.hb
CN = {"lr": "logistic regression", "lsvm": "linear SVM", "rbf": "RBF SVM", "rf": "random forest", "ncm": "nearest class mean",
      "gnb": "naive Bayes", "lda": "LDA", "l1": "L1 1-NN"}
RAND = [f"rand{i}" for i in range(5)]
SK = {(f.parent.name, int(f.stem[1:])): np.load(f) for f in sorted((HERE / "results_sk" / "heldback").glob("*/r*.npz"))}
CF = {(f.parent.name, int(f.stem[1:])): np.load(f) for f in sorted((HERE / "results" / "heldback").glob("*/r*.npz"))}
GPU = {(f.parent.name, int(f.stem[1:])): np.load(f) for f in sorted((HERE / "results_gpu" / "heldback").glob("*/r*.npz"))}
GPU_KINDS = ("lr", "lsvm")                      # convex.py: the same two objectives, solved on the GPU (STex and ALOT)
RO = BX.readout_files()
R = hb.runs()


def per_dataset(DS, get):
    out = []
    for ds in DS:
        vals = []
        for b in hb.BANKS[ds]:
            v = [get(b, rep) for rep in range(hb.REPS[ds])]
            vals.append(None if any(x is None for x in v) else float(np.mean(v)))
        out.append(np.nan if any(v is None for v in vals) else float(np.mean(vals)))
    return np.array(out)


def sk_value(sel, ci, sizes):
    """ci: index among lr, lsvm, rbf, rf. A bundle that scikit-learn did not run is read from the GPU results (lr, lsvm)."""
    def g(b, rep):
        z, cj = SK.get((b, rep)), ci
        if z is None:
            z = GPU.get((b, rep)) if ci < len(GPU_KINDS) else None
            if z is None:
                return None
        names = [str(x) for x in z["names"]]
        idx = [names.index(r) for r in RAND] if sel == "random" else ([names.index(sel)] if sel in names else None)
        return None if idx is None else float(np.mean([z["acc"][i, ci, sizes].mean() for i in idx]) * 100)
    return g


def main():
    DS = [ds for ds in hb.DS if all((b, rep) in SK for b in hb.BANKS[ds] for rep in range(hb.REPS[ds]))]
    out, V = [], dict(datasets=DS)
    nc = int(sum(int(z["notconv"]) for z in SK.values()))
    out.append("CLASSIFIER STUDY of 2026-11-27, scikit-learn pass (exploratory). Held-back data, saved rankings, no selector run.\n"
               f"Datasets of the scikit-learn pass: {len(DS)} ({', '.join(hb.DSNAME[d] for d in DS)}).\n"
               f"Logistic regression and linear SVM on STex and ALOT: the same objectives solved on the GPU (convex.py), {len(GPU)} runs.\n"
               f"scikit-learn 1.7.0 defaults: LogisticRegression, LinearSVC, SVC (RBF), RandomForestClassifier. Fits that did not converge: {nc}.\n")
    sels = list(hb.FILT) + list(BX.ADDED) + ["random"]
    cls = [str(x) for x in next(iter(SK.values()))["classifiers"]]
    five = [0, 1, 2, 3, 4]
    out.append("1. FILTER VIEW: mean TEST accuracy over 5, 10, 20, 40, 60 features; DUEL-F against each (Holm over the table)\n")
    # the registered classifier on the same datasets, for reference
    l1 = {}
    for s in sels:
        if s == "random":
            l1[s] = per_dataset(DS, lambda b, rep: float(np.mean([np.mean([RO[(b, rep)]["rand_accT"][i][min(k, len(RO[(b, rep)]["rand_accT"][i])) - 1] for k in hb.SIZES]) for i in range(5)]) * 100))
        elif s in BX.ADDED:
            A = BX.added_runs()
            l1[s] = per_dataset(DS, lambda b, rep, s=s: float(np.mean([hb.at(A[(b, rep)][s], k) for k in hb.SIZES])))
        else:
            l1[s] = per_dataset(DS, lambda b, rep, s=s: float(np.mean([hb.at(R[(b, rep)][s], k) for k in hb.SIZES])) if s in R[(b, rep)] else None)
    V["filter"] = {}
    def finished(ci):
        return [ds for ds in hb.DS if all((b, rep) in SK or (ci < len(GPU_KINDS) and (b, rep) in GPU) for b in hb.BANKS[ds] for rep in range(hb.REPS[ds]))]

    DSC = {c: finished(ci) for ci, c in enumerate(cls)}
    V["datasets_per_classifier"] = DSC
    for tag, vals in [("l1", l1)] + [(c, {s: per_dataset(DSC[c], sk_value(s, ci, five)) for s in sels}) for ci, c in enumerate(cls)]:
        rows, fr = BX.table(vals, "duel_f")
        order = sorted(vals, key=lambda n: -np.nanmean(vals[n]))
        out.append(BX.show(f"1. {CN[tag]}" + (" (the registered classifier, the 12 datasets of the scikit-learn pass)" if tag == "l1" else
                                              f" ({len(DSC[tag])} datasets" + ("; STex and ALOT from the GPU solver" if len(DSC[tag]) == 14 else "") + ")"), rows, order, fr))
        full = [n for n in order if rows[n]["rank"] is not None]
        V["filter"][tag] = dict(rows=rows, friedman=fr, order=order, position=full.index("duel_f") + 1, n_full=len(full),
                                n_sig=sum(1 for n in rows if rows[n].get("p", 1) < 0.05), n_rows=len(rows) - 1,
                                per_dataset={n: [None if np.isnan(x) else float(x) for x in vals[n]] for n in ("duel_f", "jm_pool")})
    out.append("   Mean accuracy at each size, DUEL-F | JM-pooled | best other selector (its name):")
    for ci, c in enumerate(cls):
        line = []
        for si, k in enumerate((5, 10, 20, 40, 60, 120)):
            v = {s: np.nanmean(per_dataset(DSC[c], sk_value(s, ci, [si]))) for s in sels if s != "random"}
            o = max((s for s in v if s not in ("duel_f", "jm_pool", "jm_class") and not np.isnan(v[s])), key=lambda s: v[s])
            line.append(f"{k}: {v['duel_f']:.1f} | {v['jm_pool']:.1f} | {v[o]:.1f} {BX.NAME.get(o, o)}")
        out.append(f"   {CN[c]:20s} " + ";  ".join(line))
    out.append("")
    # ---- 2. all features
    out.append("2. ALL FEATURES against DUEL-F's first 60 and 120 features, same classifier (TEST accuracy, mean over the datasets)\n"
               f"   {'classifier':20s} {'n':>3s} {'all':>7s} {'DUEL 60':>8s} {'DUEL 120':>9s}   DUEL-F at 120 higher / tied / lower than all features")
    alln = [str(x) for x in next(iter(SK.values()))["all_names"]]
    V["all_features"] = {}

    def duel_at(c, k):
        if c in cls:
            ci = cls.index(c)
            return per_dataset(DS, sk_value("duel_f", ci, [(5, 10, 20, 40, 60, 120).index(k)]))
        ci = ("ncm", "gnb", "lda").index(c)

        def g(b, rep):
            z = CF.get((b, rep))
            if z is None:
                return None
            names = [str(x) for x in z["names"]]
            i = names.index("duel_f")
            return float(z["acc"][i, ci, min(k, int(z["length"][i])) - 1] * 100)
        return per_dataset(DS, g)

    for c in alln:
        a = per_dataset(DS, lambda b, rep, c=c: (None if np.isnan(SK[(b, rep)]["allfeat"][alln.index(c)]) else float(SK[(b, rep)]["allfeat"][alln.index(c)] * 100)))
        d60, d120 = duel_at(c, 60), duel_at(c, 120)
        ok = ~np.isnan(a) & ~np.isnan(d120)
        if not ok.any():
            continue
        dif = d120[ok] - a[ok]
        V["all_features"][c] = dict(n=int(ok.sum()), all=float(a[ok].mean()), duel60=float(d60[ok].mean()), duel120=float(d120[ok].mean()),
                                    W=int((dif > BX.TIE).sum()), T=int((np.abs(dif) <= BX.TIE).sum()), L=int((dif < -BX.TIE).sum()), p=BX.wil(dif),
                                    datasets=[d for d, o in zip(DS, ok) if o], all_per_dataset=[float(x) for x in a[ok]], duel120_per_dataset=[float(x) for x in d120[ok]])
        out.append(f"   {CN[c]:20s} {int(ok.sum()):3d} {a[ok].mean():7.2f} {d60[ok].mean():8.2f} {d120[ok].mean():9.2f}   "
                   f"{V['all_features'][c]['W']}/{V['all_features'][c]['T']}/{V['all_features'][c]['L']}  (Wilcoxon p = {V['all_features'][c]['p']:.3f})")
    out.append("   (LDA with all the features is computed only where d <= 2,500, and a texture dataset needs its three banks: few datasets.)\n")
    txt = "\n".join(out)
    (HERE / "BOARD_SK.txt").write_text(txt)
    (HERE / "values_sk.json").write_text(json.dumps(V, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
