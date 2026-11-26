#!/usr/bin/env python3
"""Unit tests of run_proto2.PairSweep: the incremental state and the candidate values against direct computation,
and the triplet formula against a Monte Carlo simulation. Run: /usr/bin/python3 -B -m unittest test_proto2 -v"""
import sys
import unittest
from math import erf, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_proto2 as P2  # noqa: E402


def phi(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def direct(x, y, S, kind, kappa=1.0):
    """The criterion of the set S computed from the full within-class covariance."""
    C = int(y.max()) + 1
    M = np.stack([x[y == c].mean(0) for c in range(C)])
    xc = x - M[y]
    Sig = xc.T @ xc / (len(y) - C)
    S = list(S)
    Ss = Sig[np.ix_(S, S)]
    F = float((Ss ** 2).sum())
    tot, n = 0.0, 0
    for i in range(C):
        for j in range(i + 1, C):
            dl = M[i, S] - M[j, S]
            N, Q = float(dl @ dl), float(dl @ Ss @ dl)
            z = N / (2 * sqrt(Q)) if kind == "ephi" else N / sqrt(12 * F + 8 * Q)
            tot += phi(-kappa * z); n += 1
    return tot / n


class TestPairSweep(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n, d, C = 160, 14, 4
        self.y = np.repeat(np.arange(C), n // C)
        A = rng.normal(size=(d, d)) * 0.4 + np.eye(d)
        self.x = rng.normal(size=(n, d)) @ A + rng.normal(size=(C, d))[self.y] * 0.8
        self.x0 = self.x.copy()

    def test_state_and_candidates_match_direct_computation(self):
        for kind, kappa in (("ephi", 1.0), ("tphi", 1.0), ("tphi", 3.0)):
            sw = P2.PairSweep(self.x, self.y)
            S = []
            for j in (3, 9, 0, 12):
                val = sw.values(kind, kappa).cpu().numpy()
                for f in (1, 5, 13):
                    if f not in S:
                        self.assertAlmostEqual(val[f], direct(self.x, self.y, S + [f], kind, kappa), places=10)
                sw.add(j); S.append(j)
                self.assertAlmostEqual(sw.value(kind, kappa), direct(self.x, self.y, S, kind, kappa), places=10)
                self.assertTrue(np.isinf(sw.values(kind, kappa).cpu().numpy()[j]))

    def test_inputs_are_not_modified(self):
        sw = P2.PairSweep(self.x, self.y)
        sw.add(2); sw.add(7); sw.values("tphi")
        np.testing.assert_array_equal(self.x, self.x0)

    def test_greedy_takes_the_lowest_value_each_step(self):
        sw = P2.PairSweep(self.x, self.y)
        o, h = P2.greedy_pair(sw, "tphi", 6)
        self.assertEqual(len(set(o)), 6)
        for t in range(6):
            best = min(direct(self.x, self.y, o[:t] + [f], "tphi") for f in range(self.x.shape[1]) if f not in o[:t])
            self.assertAlmostEqual(h[t], best, places=10)

    def test_constant_feature_never_enters(self):
        x = self.x.copy(); x[:, 4] = 0.0
        sw = P2.PairSweep(x, self.y)
        o, _ = P2.greedy_pair(sw, "tphi", 13)
        self.assertNotIn(4, o)
        self.assertEqual(len(o), 13)

    def test_triplet_formula_against_simulation(self):
        """P(||x - x''||^2 < ||x - x'||^2) for Gaussian classes is close to Phi(-N / sqrt(12 F + 8 Q))."""
        rng = np.random.default_rng(1)
        p = 40
        A = rng.normal(size=(p, p)) * 0.25 + np.eye(p)
        Sig = A @ A.T
        for scale in (0.5, 1.0):
            dl = rng.normal(size=p) * scale
            L = np.linalg.cholesky(Sig)
            m = 400000
            x, x1, x2 = (rng.normal(size=(m, p)) @ L.T for _ in range(3))
            x2 = x2 - dl                                                         # the other class sits at -delta
            emp = np.mean(((x - x2) ** 2).sum(1) < ((x - x1) ** 2).sum(1))
            N, Q, F = float(dl @ dl), float(dl @ Sig @ dl), float((Sig ** 2).sum())
            self.assertAlmostEqual(emp, phi(-N / sqrt(12 * F + 8 * Q)), delta=0.02)


if __name__ == "__main__":
    unittest.main()
