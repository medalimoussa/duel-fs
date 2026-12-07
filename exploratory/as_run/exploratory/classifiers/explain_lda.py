#!/usr/bin/env python3
"""For the cells where the LDA of clf.py and scikit-learn give different accuracies: are the differing predictions ties
in scikit-learn's own scores? explain(bundle, rep, ranking, k) -> (number of differing predictions, largest score gap
between the two classes in scikit-learn's decision function, scale of the scores, distinct TEST rows on these columns)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE))
import added as A  # noqa: E402,F401
import duel  # noqa: E402
import clf  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402

torch.set_num_threads(1)
_cache = {}


def data(bundle, rep):
    if (bundle, rep) not in _cache:
        z = np.load(PB / "heldback" / "data" / f"{bundle}.npz")
        X, y = z["X"], z["y"].astype(np.int64)
        tr, te = z[f"tr_{rep}"], z[f"te_{rep}"]
        ms = duel.zfit(X[tr])
        _cache.clear()
        _cache[(bundle, rep)] = (duel.zapply(X[tr], ms), y[tr], duel.zapply(X[te], ms), y[te])
    return _cache[(bundle, rep)]


def explain(bundle, rep, order, k):
    Xtr, ytr, Xte, yte = data(bundle, rep)
    full = [int(j) for j in order][:min(120, Xtr.shape[1])]            # the run fits the whole list and reads size k
    o = full[:k]
    C = int(max(ytr.max(), yte.max())) + 1
    mine = clf.predict_all(torch.tensor(Xtr[:, full]), torch.tensor(ytr), torch.tensor(Xte[:, full]), C, names=("lda",))["lda"][:, len(o) - 1].numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr[:, o], ytr)
    ref, s = m.predict(Xte[:, o]), m.decision_function(Xte[:, o])
    s = np.stack([-s, s], 1) / 2 if s.ndim == 1 else s
    cls = list(m.classes_)
    dif = np.flatnonzero(mine != ref)
    gap = max((abs(s[i, cls.index(ref[i])] - s[i, cls.index(mine[i])]) for i in dif), default=0.0)
    return len(dif), float(gap), float(np.abs(s).max()), len(np.unique(np.round(Xte[:, o], 9), axis=0)), len(yte)
