#!/usr/bin/env python3
"""Unit tests for engines.py (run: /usr/bin/python3 -m unittest test_engines -v, from paper_b_selection/rethink)."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engines as E  # noqa: E402

RIDGE = 1e-3


def toy(n=240, d=30, c=4, seed=0, groups=3):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(c), n // c)
    g = np.tile(np.repeat(np.arange(groups), n // c // groups), c)
    x = rng.normal(size=(n, d))
    x[:, :8] += 0.9 * rng.normal(size=(c, 8))[y]
    x[:, 4:12] += 0.7 * rng.normal(size=(c, groups, 8))[y, g]          # group effects
    x[:, 12] = x[:, 0] + 0.3 * rng.normal(size=n)                      # a correlated partner
    x = (x - x.mean(0)) / x.std(0)
    return x, y, g


def brute_within(x, y, S):
    """Pooled within-class covariance (+ ridge) of the columns S, and the class means."""
    c = int(y.max()) + 1
    m = np.stack([x[y == k][:, S].mean(0) for k in range(c)])
    xc = x[:, S] - m[y]
    w = xc.T @ xc / (len(y) - c) + RIDGE * np.eye(len(S))
    return m, np.linalg.inv(w)


def brute_dist(x, y, q, S):
    m, wi = brute_within(x, y, S)
    diff = q[:, S][:, None, :] - m[None, :, :]
    return np.einsum("qcs,st,qct->qc", diff, wi, diff), m, wi


def score(true, other):
    return np.mean(true < other), np.mean((other - true) / (other + true + 1e-12))


class TestWithinSweep(unittest.TestCase):
    def setUp(self):
        x, y, g = toy()
        self.tr, self.te = np.arange(0, 240, 2), np.arange(1, 240, 2)
        self.x, self.y, self.g = x, y, g
        self.S = [3, 12, 0, 7]
        self.sw = E.WithinSweep(x[self.tr], y[self.tr], RIDGE, rows={"a": x[self.te]}, cells=y[self.tr] * 10 + g[self.tr])
        for j in self.S:
            self.sw.add(j)

    def test_distances(self):
        D, m, wi = brute_dist(self.x[self.tr], self.y[self.tr], self.x[self.te], self.S)
        np.testing.assert_allclose(self.sw.dist["a"].cpu().numpy(), D, rtol=1e-8, atol=1e-10)
        pd = np.einsum("ijs,st,ijt->ij", m[:, None] - m[None], wi, m[:, None] - m[None])
        np.testing.assert_allclose(self.sw.pair.cpu().numpy(), pd, rtol=1e-8, atol=1e-10)

    def test_lda_candidates_and_state(self):
        yq = self.y[self.te]
        acc, mar = self.sw.lda_candidates("a", yq)
        for f in (1, 5, 20, 29):
            D, _, _ = brute_dist(self.x[self.tr], self.y[self.tr], self.x[self.te], self.S + [f])
            tr = D[np.arange(len(yq)), yq]
            D2 = D.copy(); D2[np.arange(len(yq)), yq] = np.inf
            a, m = score(tr, D2.min(1))
            self.assertAlmostEqual(float(acc[f]), a, places=10)
            self.assertAlmostEqual(float(mar[f]), m, places=8)
        self.assertTrue(np.isinf(float(acc[3])))
        D, _, _ = brute_dist(self.x[self.tr], self.y[self.tr], self.x[self.te], self.S)
        a0, _, pred = self.sw.lda_state("a", yq)
        self.assertTrue(np.array_equal(pred, D.argmin(1)))
        self.assertAlmostEqual(a0, np.mean(D.argmin(1) == yq), places=10)

    def test_inputs_are_not_modified(self):
        """The sweep works on copies: the caller's arrays stay intact (they were overwritten on the CPU before the fix)."""
        x, y, g = toy(seed=7)
        xa = x[self.te].copy(); xt = x[self.tr].copy()
        sw = E.WithinSweep(xt, y[self.tr], RIDGE, rows={"a": xa})
        for j in (1, 4, 9):
            sw.add(j)
        np.testing.assert_array_equal(xa, x[self.te])
        np.testing.assert_array_equal(xt, x[self.tr])

    def test_pair_gains(self):
        m, wi = brute_within(self.x[self.tr], self.y[self.tr], self.S)
        c = self.sw.C
        iu, ju = np.triu_indices(c, 1)

        def pair_d2(S):
            mm, ww = brute_within(self.x[self.tr], self.y[self.tr], S)
            d = mm[iu] - mm[ju]
            return np.einsum("ps,st,pt->p", d, ww, d)
        base = pair_d2(self.S)
        lh, phi, bh = self.sw.lh(), self.sw.peb("phi"), self.sw.peb("bhat")
        for f in (1, 5, 20):
            new = pair_d2(self.S + [f])
            self.assertAlmostEqual(float(lh[f]), np.mean(new - base), places=8)
            self.assertAlmostEqual(float(phi[f]), np.mean(norm.cdf(-np.sqrt(base) / 2) - norm.cdf(-np.sqrt(new) / 2)), places=10)
            self.assertAlmostEqual(float(bh[f]), np.mean(np.exp(-base / 8) - np.exp(-new / 8)), places=10)
        self.assertAlmostEqual(self.sw.pair_criterion("phi"), np.mean(norm.cdf(-np.sqrt(base) / 2)), places=10)

    def test_group_variance(self):
        """vg() = between-cell variance of the residual of each feature given S (within-class regression)."""
        xt, yt, gt = self.x[self.tr], self.y[self.tr], self.g[self.tr]
        m, wi = brute_within(xt, yt, self.S)
        c = self.sw.C
        mall = np.stack([xt[yt == k].mean(0) for k in range(c)])
        xc = xt - mall[yt]
        beta = wi @ (xc[:, self.S].T @ xc / (len(yt) - c))                    # (|S|, d) regression coefficients
        res = xt - xt[:, self.S] @ beta
        f = 20
        per_class = []
        for k in range(c):
            cm = [res[(yt == k) & (gt == s), f].mean() for s in np.unique(gt[yt == k])]
            per_class.append(np.var(cm, ddof=1))
        self.assertAlmostEqual(float(self.sw.vg()[f]), np.mean(per_class), places=8)
        self.assertTrue(np.all(np.isfinite(self.sw.gdeb().cpu().numpy()[[1, 5, 20]])))
        self.assertTrue(np.isfinite(float(self.sw.peb("ghphi")[5])) and np.isfinite(float(self.sw.peb("hphi")[5])))

    def test_honest_criterion_penalizes_noise(self):
        """After many features, adding pure noise must lower the honest criterion's gain below the plug-in gain."""
        self.assertLess(float(self.sw.peb("hphi")[25]), float(self.sw.peb("phi")[25]))


class TestNN(unittest.TestCase):
    def test_candidates(self):
        x, y, g = toy(seed=1)
        tr, te = np.arange(0, 240, 2), np.arange(1, 240, 2)
        eng = E.NNEngine(x[te], y[te], x[tr], y[tr])
        S = [2, 9]
        for j in S:
            eng.add(j)
        acc, mar = eng.candidates()

        def brute(cols):
            D = ((x[te][:, None, cols] - x[tr][None, :, cols]) ** 2).sum(2)
            same = y[te][:, None] == y[tr][None, :]
            hit = np.where(same, D, np.inf).min(1); miss = np.where(~same, D, np.inf).min(1)
            return score(hit, miss), y[tr][D.argmin(1)]
        for f in (0, 4, 17):
            (a, m), _ = brute(S + [f])
            self.assertAlmostEqual(float(acc[f]), a, places=6)
            self.assertAlmostEqual(float(mar[f]), m, places=4)
        (a0, m0), pred = brute(S)
        st = eng.state()
        self.assertAlmostEqual(st[0], a0, places=6)
        self.assertTrue(np.array_equal(st[2], pred))
        self.assertTrue(np.isinf(float(acc[2])))

    def test_fast_candidates(self):
        """With complete neighbour lists the fast scores are exact; with short lists the refined best ones are exact."""
        x, y, g = toy(seed=5)
        tr, te = np.arange(0, 240, 2), np.arange(1, 240, 2)
        eng = E.NNEngine(x[te], y[te], x[tr], y[tr])
        for j in (2, 9, 4):
            eng.add(j)
        ea, em = eng.candidates()
        fa, fm, viol = eng.candidates_fast(L=10 ** 6, refine=0)
        ok = np.isfinite(ea.cpu().numpy())
        np.testing.assert_allclose(fa.cpu().numpy()[ok], ea.cpu().numpy()[ok], atol=1e-9)
        np.testing.assert_allclose(fm.cpu().numpy()[ok], em.cpu().numpy()[ok], atol=1e-6)
        self.assertEqual(float(viol.max()), 0.0)
        fa, fm, viol = eng.candidates_fast(L=4, refine=6)
        top = np.argsort(-(fa + fm * 0.5 / eng.nq).cpu().numpy())[:3]
        np.testing.assert_allclose(fa.cpu().numpy()[top], ea.cpu().numpy()[top], atol=1e-9)
        order, _ = E.greedy_nn(E.NNEngine(x[te], y[te], x[tr], y[tr]), 6, fast=True)
        ref, _ = E.greedy_nn(E.NNEngine(x[te], y[te], x[tr], y[tr]), 6, fast=False)
        self.assertEqual(len(order), 6)
        self.assertEqual(order[0], ref[0])

    def test_fold_mask(self):
        x, y, g = toy(seed=2)
        fold = g                                                              # leave-one-group-out
        eng = E.NNEngine(x, y, x, y, valid=fold[:, None] != fold[None, :])
        for j in (1, 6, 3):
            eng.add(j)
        ok = 0
        for k in np.unique(fold):
            q, r = fold == k, fold != k
            D = ((x[q][:, None, :][:, :, [1, 6, 3]] - x[r][None, :, :][:, :, [1, 6, 3]]) ** 2).sum(2)
            ok += np.sum(y[r][D.argmin(1)] == y[q])
        self.assertAlmostEqual(eng.state()[0], ok / len(y), places=6)


class TestCVAndGreedy(unittest.TestCase):
    def test_cv_sweep(self):
        x, y, g = toy(seed=3)
        cv = E.CVSweep(x, y, g, RIDGE)
        S = [0, 5]
        for j in S:
            cv.add(j)
        acc, _ = cv.candidates()
        f = 2
        ok = 0
        for k in np.unique(g):
            D, _, _ = brute_dist(x[g != k], y[g != k], x[g == k], S + [f])
            ok += np.sum(D.argmin(1) == y[g == k])
        self.assertAlmostEqual(float(acc[f]), ok / len(y), places=10)

    def test_greedy_matches_manual(self):
        x, y, g = toy(seed=4)
        tr, te = np.arange(0, 240, 2), np.arange(1, 240, 2)
        eng = E.NNEngine(x[te], y[te], x[tr], y[tr])
        follow = E.NNEngine(x[te], y[te], x[tr], y[tr])
        order, hist = E.greedy(eng, 5, len(te), also=[follow])
        self.assertEqual(len(set(order)), 5)
        self.assertEqual(follow.selected, order)
        self.assertAlmostEqual(follow.state()[0], hist[-1, 0], places=6)
        sw = E.WithinSweep(x[tr], y[tr], RIDGE)
        ref = E.WithinSweep(x[tr], y[tr], RIDGE)
        o2, h2 = E.greedy_criterion(sw, lambda s: s.lh(), 4)
        self.assertEqual(len(o2), 4)
        for j, gj in zip(o2, h2):                                              # each step took the largest exact gain
            g = ref.lh()
            self.assertEqual(int(g.argmax()), j)
            self.assertAlmostEqual(float(g[j]), gj, places=12)
            ref.add(j)


if __name__ == "__main__":
    unittest.main()
