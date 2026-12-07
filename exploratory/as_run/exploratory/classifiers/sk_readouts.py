#!/usr/bin/env python3
"""Classifier study of 2026-11-27 (exploratory; PLAN.md, Record entry of that day, D1, D2 filter view, D4): four
scikit-learn classifiers on the SAVED rankings of the held-back run, at 5, 10, 20, 40, 60 and 120 features, and every
classifier of the study with ALL the features. scikit-learn 1.7.0, default settings (fixed in the plan):

  lr    LogisticRegression()            L2, C = 1; max_iter raised to 5,000 so that the solver converges
  lsvm  LinearSVC()                     squared hinge, L2, C = 1, one-vs-rest; max_iter raised to 20,000
  rbf   SVC()                           RBF kernel, C = 1, gamma = "scale", one-vs-one
  rf    RandomForestClassifier()        100 trees; random_state = replicate; one thread

  sk_readouts.py heldback BUNDLE  -> results_sk/heldback/<bundle>/r<r>.npz:
    names (R,), length (R,), acc (R, 4, 6)   TEST accuracy; a list shorter than the size is used whole
    all_names (7,), allfeat (7,)             ncm, gnb, lda, lr, lsvm, rbf, rf with every feature (lda: nan when d > 2,500)
    notconv                                  number of fits that raised a ConvergenceWarning
Rankings: the 19 registered filters, the three added selectors, the first 5 random rankings (as part A3). STex and ALOT
are not run here (PLAN.md: they wait for the GPU versions; the RBF SVM and the forest stay on the 12 other datasets).
One thread; waits while the processor is hot (guard.py). A finished file is never recomputed."""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(EX))
sys.path.insert(0, str(PB / "paper_ind" / "figures" / "src"))
sys.path.insert(0, str(HERE))
import added as A                         # noqa: E402,F401  (sets the paths of the frozen modules)
import duel                               # noqa: E402  (frozen)
import hb                                 # noqa: E402
import guard                              # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import NearestCentroid  # noqa: E402
from sklearn.svm import SVC, LinearSVC  # noqa: E402

OUT = HERE / "results_sk"
HB = PB / "heldback"
KEEP = json.loads((EX / "results" / "stg_choice.json").read_text())["choice"]
ADDED = {"ols": "ols", "lassonet": "lassonet", "stg": KEEP}
SIZES = (5, 10, 20, 40, 60, 120)
NAMES = ("lr", "lsvm", "rbf", "rf")
ALL = ("ncm", "gnb", "lda", "lr", "lsvm", "rbf", "rf")
LDA_MAX_D = 2500


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def make(name, seed):
    return {"lr": lambda: LogisticRegression(max_iter=5000), "lsvm": lambda: LinearSVC(max_iter=20000),
            "rbf": lambda: SVC(), "rf": lambda: RandomForestClassifier(random_state=seed, n_jobs=1),
            "ncm": lambda: NearestCentroid(), "gnb": lambda: GaussianNB(),
            "lda": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")}[name]()


def fit_score(name, seed, xtr, ytr, xte, yte):
    """(TEST accuracy, 1 if the solver did not converge)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = make(name, seed).fit(xtr, ytr)
        acc = float((m.predict(xte) == yte).mean())
    return acc, int(any(issubclass(x.category, ConvergenceWarning) for x in w))


def run(bundle):
    head = (HB / "PROTOCOL.md").read_text().splitlines()
    assert any(line.startswith("**STATUS: FINAL") for line in head[:5]), "the held-back protocol is not FINAL"
    assert "2026-11-27 15:55 CET: other classifiers" in (EX / "PLAN.md").read_text(), "the plan of this study is not recorded"
    assert not bundle.startswith(("STEX", "ALOT")), "STex and ALOT are not run with scikit-learn (see PLAN.md)"
    z = np.load(HB / "data" / f"{bundle}.npz")
    X, y = z["X"], z["y"].astype(np.int64)
    d = X.shape[1]
    for r in range(int(z["n_reps"])):
        out = OUT / "heldback" / bundle / f"r{r}.npz"
        if out.exists():
            continue
        t0 = time.time()
        tr, te = z[f"tr_{r}"], z[f"te_{r}"]
        ms = duel.zfit(X[tr])
        Xtr, Xte = duel.zapply(X[tr], ms), duel.zapply(X[te], ms)
        ytr, yte = y[tr], y[te]
        lists = {}
        for name in hb.FILT:
            f = HB / "results" / bundle / f"r{r}" / f"{name}.npz"
            if f.exists():
                with np.load(f) as s:
                    lists[name] = [int(j) for j in s["order"]]
        for name, fname in ADDED.items():
            with np.load(EX / "results" / "heldback" / bundle / f"r{r}" / f"{fname}.npz") as s:
                lists[name] = [int(j) for j in s["order"]]
        with np.load(EX / "results" / "readouts" / bundle / f"r{r}.npz") as s:
            for i in range(5):
                lists[f"rand{i}"] = [int(j) for j in s["rand_order"][i]]
        names = list(lists)
        acc = np.full((len(names), len(NAMES), len(SIZES)), np.nan)
        notconv = 0
        for i, n in enumerate(names):
            guard.cool(log)
            o = lists[n]
            for si, k in enumerate(SIZES):
                stop = min(k, len(o))
                if si > 0 and stop == min(SIZES[si - 1], len(o)):
                    acc[i, :, si] = acc[i, :, si - 1]                      # the same columns as the size before
                    continue
                for ci, c in enumerate(NAMES):
                    acc[i, ci, si], nc = fit_score(c, r, Xtr[:, o[:stop]], ytr, Xte[:, o[:stop]], yte)
                    notconv += nc
        allfeat = np.full(len(ALL), np.nan)
        for ci, c in enumerate(ALL):
            guard.cool(log)
            if c == "lda" and d > LDA_MAX_D:
                continue
            allfeat[ci], nc = fit_score(c, r, Xtr, ytr, Xte, yte)
            notconv += nc
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, names=np.array(names), length=np.array([len(lists[n]) for n in names]), acc=acc, classifiers=np.array(NAMES),
                     all_names=np.array(ALL), allfeat=allfeat, notconv=np.array(notconv), secs=np.array(time.time() - t0))
        os.replace(tmp, out)
        i = names.index("duel_f")
        log(f"{bundle} r{r}: DUEL-F at 60 features lr / lsvm / rbf / rf: " + " / ".join(f"{acc[i, c, 4] * 100:.1f}" for c in range(4))
            + "; all features " + ", ".join(f"{c} {allfeat[j] * 100:.1f}" for j, c in enumerate(ALL) if not np.isnan(allfeat[j]))
            + f"; not converged {notconv} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "heldback" else sys.exit(__doc__)
