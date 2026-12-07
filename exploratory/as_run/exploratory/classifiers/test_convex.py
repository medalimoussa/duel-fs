#!/usr/bin/env python3
"""convex.py against scikit-learn 1.7.0 (synthetic data): logistic regression and linear SVM, several sizes and several
TRAIN subsets solved at once. Reference = scikit-learn run to a tight tolerance (same objective, one optimum). A
prediction may differ only where scikit-learn's own two best scores are almost equal. Also prints the agreement with
scikit-learn at its DEFAULT tolerance, which is what the scikit-learn pass of the study used."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convex  # noqa: E402
from test_clf import make  # noqa: E402

torch.set_num_threads(1)
NOTE = []


def ref(kind, tight):
    if kind == "lr":
        return LogisticRegression(tol=1e-10, max_iter=200000) if tight else LogisticRegression(max_iter=5000)
    return LinearSVC(tol=1e-10, max_iter=2000000, dual=False) if tight else LinearSVC(max_iter=20000)


class Equal(unittest.TestCase):
    def run_case(self, label, x, y, xq, C, sizes, rows):
        for kind in ("lr", "lsvm"):
            S = None if rows is None else torch.tensor(rows)
            pred, info = convex.solve(kind, torch.tensor(x), torch.tensor(y), C, sizes, S)
            mine = pred(torch.tensor(xq)).numpy()
            bad = close = total = dflt = 0
            for p, k in enumerate(sizes):
                tr = np.ones(len(y), bool) if rows is None else rows[p]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = ref(kind, True).fit(x[tr][:, :k], y[tr])
                    r = m.predict(xq[:, :k])
                    s = m.decision_function(xq[:, :k])
                    d = ref(kind, False).fit(x[tr][:, :k], y[tr]).predict(xq[:, :k])
                s = np.stack([-s, s], 1) if s.ndim == 1 else s
                top = np.sort(s, 1)
                gap = top[:, -1] - top[:, -2]
                dif = mine[p] != r
                close += int((dif & (gap < 1e-4)).sum())
                bad += int((dif & (gap >= 1e-4)).sum())
                dflt += int((mine[p] == d).sum())
                total += len(r)
            NOTE.append(f"{label} / {kind}: {total} predictions, {close} differ on a near-tie, agreement with the default tolerance "
                        f"{100 * dflt / total:.2f} %, {info['evaluations']} evaluations, largest gradient entry {info['gradient']:.1e}")
            self.assertEqual(bad, 0, f"{label} / {kind}: {bad} predictions differ from scikit-learn away from a tie")

    def test_two_classes(self):
        x, y, xq, C = make(1, sizes=[40, 30], K=10, sep=0.5)
        self.run_case("two classes", x, y, xq, C, [1, 3, 10], None)

    def test_multiclass(self):
        x, y, xq, C = make(2, sizes=[15] * 6, K=12, sep=0.7)
        self.run_case("six classes", x, y, xq, C, [2, 5, 12], None)

    def test_subsets_and_absent_class(self):
        x, y, xq, C = make(3, sizes=[12, 10, 3, 14], K=8, sep=0.8)
        r = np.random.default_rng(0)
        fold = r.integers(0, 3, len(y))
        fold[y == 2] = 0                                   # class 2 is absent from the TRAIN part of the first problem
        rows = np.stack([fold != 0, fold != 1, fold != 2, np.ones(len(y), bool)])
        self.run_case("TRAIN subsets, one without a class", x, y, xq, C, [8, 8, 4, 8], rows)

    def test_wide(self):
        x, y, xq, C = make(4, sizes=[6] * 8, K=40, sep=0.6)
        self.run_case("more columns than rows per class", x, y, xq, C, [5, 20, 40], None)


if __name__ == "__main__":
    unittest.main(verbosity=1, exit=False)
    print("\n".join(NOTE))
