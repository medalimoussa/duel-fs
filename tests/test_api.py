"""The public interface gives exactly what the engine of the held-back run gives, and behaves as documented."""
from __future__ import annotations

import unittest

import numpy as np

import duelfs
from duelfs._engine import duel, harness, zoo


def toy(n=240, d=30, C=4, seed=0, shift=1.2, informative=6):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % C
    x = rng.normal(size=(n, d))
    x[:, :informative] += (rng.normal(size=(C, informative)) * shift)[y]
    return x * rng.uniform(0.5, 20, size=d) + rng.normal(size=d), y          # raw features: unequal scales and means


class TestInterface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = toy()
        cls.xz = duel.zapply(cls.x, duel.zfit(cls.x))
        cls.folds = duel.cv_folds(cls.y, None, seed=0)

    def test_methods_are_the_selectors_of_the_run(self):
        self.assertEqual(set(duelfs.METHODS), set(zoo.SELECTORS) | {"wrapper", "duel_h"})
        self.assertEqual(set(duelfs.METHODS), set(harness.ALL_NAMES))
        for name, (_, kind) in zoo.SELECTORS.items():
            self.assertEqual(duelfs.METHODS[name][0], kind, name)

    def test_rank_equals_the_engine(self):
        for name in ("duel_f", "fisher", "soft", "jm_pool", "cat", "fcbf", "rf"):
            with self.subTest(method=name):
                self.assertEqual(duelfs.rank(name, self.x, self.y, 8), zoo.rank(name, self.xz, self.y, 8, seed=0)[0])
        for name in ("duel_h", "wrapper"):
            with self.subTest(method=name):
                self.assertEqual(duelfs.rank(name, self.x, self.y, 8),
                                 harness.select(name, self.xz, self.y, self.folds, 8, seed=0)[0])

    def test_labels_of_any_type(self):
        names = np.array(["oak", "ash", "elm", "fir"])[self.y]                 # sorted order differs from 0..3
        codes = np.unique(names, return_inverse=True)[1]
        self.assertEqual(duelfs.rank("duel_f", self.x, names, 8), zoo.rank("duel_f", self.xz, codes, 8)[0])

    def test_duel_h_is_the_registered_hybrid(self):
        h = duel.select_hybrid(self.xz, self.y, self.folds, K=20, seed=0)
        s = duelfs.DUEL(max_features=20).fit(self.x, self.y)
        self.assertEqual(list(s.ranking_), h["order"])
        self.assertEqual(list(s.selected_), h["subset"])
        self.assertEqual(s.n_selected_, h["k"])
        np.testing.assert_array_equal(s.cv_curve_, h["cv"])
        self.assertEqual(s.n_queries_, h["nq"])
        self.assertEqual(s.transform(self.x).shape, (len(self.y), h["k"]))
        np.testing.assert_array_equal(s.transform(self.x), self.x[:, h["subset"]])
        self.assertEqual(int(s.get_support().sum()), h["k"])

    def test_duel_f_at_a_fixed_size(self):
        s = duelfs.DUEL(hybrid=False, size=7).fit(self.x, self.y)
        self.assertEqual(list(s.selected_), duel.rank_filter(self.xz, self.y, 120)[:7])
        self.assertIsNone(s.cv_curve_)

    def test_any_selector_with_the_size_rules(self):
        order = zoo.rank("fisher", self.xz, self.y, 30)[0]
        accT, cv, nq = harness.curves(order, self.xz, self.y, self.xz, self.y, self.folds)
        kb1, kmax = harness.sizes(cv, nq)
        s = duelfs.Selector("fisher", size="b1").fit(self.x, self.y)
        np.testing.assert_array_equal(s.cv_curve_, cv)
        self.assertEqual((s.n_selected_, s.n_queries_), (kb1, nq))
        self.assertEqual(duelfs.Selector("fisher", size="cv_max").fit(self.x, self.y).n_selected_, kmax)
        curve, n = duelfs.cv_accuracy_curve(order, self.x, self.y)
        np.testing.assert_array_equal(curve, cv)
        self.assertEqual((duelfs.size_b1(curve, n), duelfs.size_cv_max(curve)), (kb1, kmax))

    def test_test_accuracy_curve(self):
        tr, te = np.arange(len(self.y)) % 3 != 0, np.arange(len(self.y)) % 3 == 0
        ms = duel.zfit(self.x[tr])
        xtr, xte = duel.zapply(self.x[tr], ms), duel.zapply(self.x[te], ms)
        order = duelfs.rank("duel_f", self.x[tr], self.y[tr], 10)
        ref = harness.curves(order, xtr, self.y[tr], xte, self.y[te], duel.cv_folds(self.y[tr]))[0]
        np.testing.assert_array_equal(duelfs.nn_accuracy_curve(order, self.x[tr], self.y[tr], self.x[te], self.y[te]), ref)
        a, b = duelfs.standardize(self.x[tr], self.x[te])
        np.testing.assert_array_equal(a, xtr)
        np.testing.assert_array_equal(b, xte)
        unknown = np.where(np.arange(te.sum()) == 0, 99, self.y[te])          # a label never seen in training
        acc = duelfs.nn_accuracy_curve(order, self.x[tr], self.y[tr], self.x[te], unknown)
        self.assertTrue((acc <= ref + 1e-12).all())

    def test_folds_of_whole_groups(self):
        groups = np.arange(len(self.y)) // 4                                   # 60 groups of 4 rows
        f = duelfs.cv_folds(self.y, groups)
        self.assertTrue(all(len(set(f[groups == g])) == 1 for g in np.unique(groups)))
        s = duelfs.DUEL(max_features=10).fit(self.x, self.y, groups=groups)
        h = duel.select_hybrid(self.xz, self.y, duel.cv_folds(self.y, groups, seed=0), K=10, seed=0)
        self.assertEqual(list(s.selected_), h["subset"])

    def test_scikit_learn_pipeline_and_clone(self):
        from sklearn.base import clone
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        s = duelfs.DUEL(hybrid=False, size=6)
        self.assertEqual(clone(s).get_params(), s.get_params())
        pipe = make_pipeline(duelfs.Selector("fisher", size=6), KNeighborsClassifier(1, metric="manhattan"))
        self.assertGreater(pipe.fit(self.x, self.y).score(self.x, self.y), 0.99)   # 1-NN on its own training rows

    def test_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "unknown method"):
            duelfs.rank("nope", self.x, self.y)
        bad = self.x.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            duelfs.DUEL().fit(bad, self.y)
        with self.assertRaisesRegex(ValueError, "size must be"):
            duelfs.DUEL(size="best").fit(self.x, self.y)
        with self.assertRaisesRegex(ValueError, "one label per row"):
            duelfs.rank("duel_f", self.x, self.y[:-1])


if __name__ == "__main__":
    unittest.main()
