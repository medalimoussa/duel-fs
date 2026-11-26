#!/usr/bin/env python3
"""Unit tests for fsb.py (unittest; run: /usr/bin/python3 -m unittest test_fsb -v, from paper_b_selection/code)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "paper_b_selection/code"))
import fsb  # noqa: E402


def toy(n=150, d=40, c=4, seed=0, informative=6):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(c), n // c)
    x = rng.normal(size=(len(y), d))
    x[:, :informative] += 0.8 * rng.normal(size=(c, informative))[y]
    x[:, informative] = x[:, 0] + 0.05 * rng.normal(size=len(y))      # a near-copy of feature 0
    m, s = fsb.zfit(x)
    return fsb.zapply(x, (m, s)), y


class TestTrace(unittest.TestCase):
    def test_gains_match_pilot_solve(self):
        """Sweep gains = J(S + f) - J(S) computed by the pilot's batched (t+1) x (t+1) solves."""
        import fs_benchmark as fb
        import feature_selection_common as fsc
        x, y = toy()
        cd, ts, one_dim, ts_t, cd_t = fb.trace_stats(x, y)
        sw = fsb.TraceSweep(x, y)
        for _ in range(8):
            cand = np.array([f for f in range(x.shape[1]) if f not in sw.selected])
            if sw.selected:
                old = fb.rr.trace_scores_for_candidates(sw.selected, cand, ts, cd, ts_t, cd_t, one_dim, 256)
                old = old - fsc.trace_criterion(sw.selected, ts, cd)
            else:
                old = one_dim[cand]
            new = sw.gains()[cand]
            np.testing.assert_allclose(new, old, rtol=1e-6, atol=1e-9)
            sw.add(int(cand[np.argmax(new)]))

    def test_order_matches_pilot(self):
        import fs_benchmark as fb
        x, y = toy(seed=3)
        self.assertEqual(fsb.select_trace(x, y, 15), [int(i) for i in fb.select("trace", x, y, 15)])


class TestCorrelation(unittest.TestCase):
    def test_pearson(self):
        x, _ = toy()
        x[:, 5] = 3.0                                          # a constant column
        c = fsb.abs_corr(x)
        ref = np.abs(np.corrcoef(np.delete(x, 5, 1), rowvar=False))
        np.testing.assert_allclose(np.delete(np.delete(c, 5, 0), 5, 1), ref, atol=1e-5)
        self.assertTrue(np.all(c[5, np.arange(x.shape[1]) != 5] == 0))

    def test_pilot_was_inflated(self):
        """Fix 1: the pilot's |rho| is ours x N/(N-1) (where not clipped at 1)."""
        import feature_selection_common as fsc
        x, _ = toy(n=40)
        old = fsc.build_abs_feature_correlation(x.astype(np.float32))
        new = fsb.abs_corr(x)
        mask = (old < 0.999) & ~np.eye(x.shape[1], dtype=bool)
        np.testing.assert_allclose(old[mask], new[mask] * 40 / 39, rtol=1e-4)


class TestSoftAndSf(unittest.TestCase):
    def test_budget_is_cap(self):
        """Fix 2: no cluster exceeds the budget, and selection stops when every cluster is full."""
        rng = np.random.default_rng(1)
        y = np.repeat(np.arange(3), 30)
        base = rng.normal(size=(90, 3)) + np.eye(3)[y]
        x = np.repeat(base, 4, axis=1) + 1e-3 * rng.normal(size=(90, 12))   # 3 tight clusters of 4 features
        x = fsb.zapply(x, fsb.zfit(x))
        absc = fsb.abs_corr(x)
        lab = fsb.leader_clusters(absc, 0.95)
        self.assertEqual(len(np.unique(lab)), 3)
        sel = fsb.select_soft(x, y, 12, budget=2, absc=absc, lab=lab)
        self.assertEqual(len(sel), 6)
        self.assertTrue(all(np.sum(lab[sel] == k) <= 2 for k in np.unique(lab)))

    def test_eta0_is_soft(self):
        x, y = toy(seed=2)
        dn = fsb.rank01(np.random.default_rng(0).random(x.shape[1]))
        self.assertEqual(fsb.select_soft(x, y, 10), fsb.select_soft(x, y, 10, dn=dn, eta=0.0))

    def test_sf_avoids_sensitive(self):
        x, y = toy(seed=4)
        dn = np.zeros(x.shape[1]); dn[:6] = 1.0                    # the informative features are declared sensitive
        sel = fsb.select_soft(x, y, 5, dn=dn, eta=10.0)
        self.assertTrue(all(f >= 6 for f in sel))

    def test_csfs_one_per_component(self):
        x, y = toy(seed=5)
        absc = fsb.abs_corr(x)
        lab = fsb.components(absc, 0.95)
        sel = fsb.select_csfs(x, y, 10, absc=absc)
        self.assertEqual(len(set(lab[sel])), len(sel))
        self.assertNotEqual(lab[0], -1)
        self.assertEqual(lab[0], lab[6])                           # the near-copy shares feature 0's component


class TestD(unittest.TestCase):
    def test_declared(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(100, 20))
        alt1 = x.copy(); alt1[:, :3] += rng.normal(size=(100, 3))
        alt2 = x.copy(); alt2[:, 3:5] += 2 * rng.normal(size=(100, 2))
        d = fsb.declared_D(x, [alt1, alt2])
        self.assertEqual(set(np.argsort(-d)[:5]), {0, 1, 2, 3, 4})
        self.assertAlmostEqual(d.max(), 1.0); self.assertAlmostEqual(d.min(), 0.0)

    def test_measured(self):
        rng = np.random.default_rng(0)
        y = np.repeat(np.arange(3), 60); g = np.tile(np.repeat(np.arange(3), 20), 3)
        x = rng.normal(size=(180, 10))
        x[:, :2] += 3 * rng.normal(size=(3, 3, 2))[y, g]          # group effect in features 0 and 1
        keep = ~((y == 2) & (g == 0))                            # class 2 missing in group 0
        d = fsb.measured_D(x[keep], y[keep], g[keep])
        self.assertEqual(set(np.argsort(-d)[:2]), {0, 1})


class TestReadouts(unittest.TestCase):
    def test_nn_curve(self):
        from sklearn.neighbors import KNeighborsClassifier
        x, y = toy(seed=6)
        order = [3, 1, 0, 7, 9]
        tr, va = np.arange(0, len(y), 2), np.arange(1, len(y), 2)
        cur = fsb.nn_curve(x[tr], y[tr], [x[va]], y[va], order)
        for n in (1, 3, 5):
            ref = KNeighborsClassifier(1).fit(x[tr][:, order[:n]], y[tr]).score(x[va][:, order[:n]], y[va])
            self.assertAlmostEqual(cur[n - 1], 100 * ref, places=4)
        p = fsb.nn_preds(x[tr], y[tr], x[va], order)
        self.assertAlmostEqual(100 * np.mean(p[-1] == y[va]), cur[-1], places=4)


class TestFullReadouts(unittest.TestCase):
    def test_lda_full_matches_sklearn(self):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(7)
        y = np.repeat(np.arange(5), 60); x = rng.normal(size=(300, 400)); x[:, :20] += rng.normal(size=(5, 20))[y]
        tr, te = np.arange(0, 300, 2), np.arange(1, 300, 2)
        sc = StandardScaler().fit(x[tr])
        ref = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(x[tr]), y[tr]).predict(sc.transform(x[te]))
        self.assertTrue(np.array_equal(ref, fsb.lda_predict_full(x[tr], y[tr], x[te])))

    def test_nn_full_matches_sklearn(self):
        from sklearn.neighbors import KNeighborsClassifier
        x, y = toy(seed=8); tr, te = np.arange(0, len(y), 2), np.arange(1, len(y), 2)
        ms = fsb.zfit(x[tr])
        ref = KNeighborsClassifier(1).fit(fsb.zapply(x[tr], ms), y[tr]).predict(fsb.zapply(x[te], ms))
        self.assertTrue(np.array_equal(ref, fsb.nn_predict_full(x[tr], y[tr], x[te])))


if __name__ == "__main__":
    unittest.main()
