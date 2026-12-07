#!/usr/bin/env python3
"""clf.py against scikit-learn 1.7.0: for every prefix size k, the predictions of the three closed-form classifiers
must be those of the scikit-learn estimator fitted on the first k columns. Synthetic data only (no dataset is read)."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clf  # noqa: E402

torch.set_num_threads(1)


def sk(name):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import NearestCentroid
    return {"ncm": NearestCentroid, "gnb": GaussianNB,
            "lda": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")}[name]()


def make(seed, sizes, K, m=300, sep=1.0, corr=0.6, integer=False, dup=False, const=False):
    r = np.random.default_rng(seed)
    C = len(sizes)
    mu = r.normal(0, sep, (C, K))
    A = np.eye(K) + corr * r.normal(0, 1, (K, K)) / np.sqrt(K)
    y = np.repeat(np.arange(C), sizes)
    x = mu[y] + r.normal(0, 1, (len(y), K)) @ A
    yq = r.integers(0, C, m)
    xq = mu[yq] + r.normal(0, 1, (m, K)) @ A
    if integer:                                    # counts: many columns are constant inside a class
        x, xq = np.round(x * 0.7), np.round(xq * 0.7)
    if dup:
        x[:, 3], xq[:, 3] = x[:, 1], xq[:, 1]
    if const:
        x[:, 2], xq[:, 2] = 0.0, 0.0
    return x, y, xq, C


CASES = {
    "balanced, 5 classes": dict(sizes=[20] * 5, K=12),
    "two classes": dict(sizes=[40, 25], K=15),
    "tiny and unequal classes": dict(sizes=[1, 2, 3, 20, 40], K=10),
    "more columns than rows per class": dict(sizes=[8, 9, 7, 8], K=40),
    "counts (columns constant inside a class)": dict(sizes=[6, 5, 7, 6, 5, 6], K=14, integer=True),
    "a duplicated column and a constant column": dict(sizes=[15, 12, 18], K=9, dup=True, const=True),
    "many classes, few rows": dict(sizes=[5] * 40, K=30, sep=0.6),
}


class Equal(unittest.TestCase):
    """Predictions must be equal. Where they differ, the two classes must be tied in scikit-learn's own scores (a tie is
    broken by rounding in scikit-learn and by the first class here): any other difference fails the test."""
    ties = {}

    @staticmethod
    def scores(name, model, xq):
        if name == "ncm":
            return -((xq[:, None, :] - model.centroids_[None, :, :]) ** 2).sum(2)
        if name == "gnb":
            return model.predict_joint_log_proba(xq)
        s = model.decision_function(xq)
        return np.stack([-s, s], 1) / 2 if s.ndim == 1 else s

    def check(self, x, y, xq, C, label):
        out = clf.predict_all(torch.tensor(x), torch.tensor(y), torch.tensor(xq), C)
        for name in clf.NAMES:
            bad = tie = 0
            for k in range(1, x.shape[1] + 1):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = sk(name).fit(x[:, :k], y)
                    ref = model.predict(xq[:, :k])
                    sc = self.scores(name, model, xq[:, :k])
                mine = out[name][:, k - 1].numpy()
                for i in np.flatnonzero(mine != ref):
                    cls = list(model.classes_)
                    a, b = sc[i, cls.index(mine[i])] if mine[i] in cls else -np.inf, sc[i, cls.index(ref[i])]
                    if abs(a - b) <= 1e-9 * max(1.0, abs(b)):
                        tie += 1
                    else:
                        bad += 1
            self.ties[f"{label} / {name}"] = tie
            self.assertEqual(bad, 0, f"{label}: {name} differs from scikit-learn on {bad} predictions that are not ties")

    def test_cases(self):
        for seed in range(3):
            for label, kw in CASES.items():
                x, y, xq, C = make(seed, **kw)
                self.check(x, y, xq, C, f"{label} (seed {seed})")

    def test_absent_class(self):
        x, y, xq, C = make(7, sizes=[10, 12, 9, 11], K=8)
        keep = y != 2                                    # class 2 has no TRAIN row: never predicted, as in scikit-learn
        self.check(x[keep], y[keep], xq, C, "a class without TRAIN rows")

    def test_zscored_like_the_runs(self):
        x, y, xq, C = make(11, sizes=[9] * 12, K=25, sep=0.8)
        m, s = x.mean(0), x.std(0)
        self.check((x - m) / s, y, (xq - m) / s, C, "z-scored columns")


if __name__ == "__main__":
    prog = unittest.main(verbosity=1, exit=False)
    t = {k: v for k, v in Equal.ties.items() if v}
    print("predictions that differ only by the breaking of an exact tie:", t if t else "none")
