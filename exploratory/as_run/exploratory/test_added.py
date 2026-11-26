#!/usr/bin/env python3
"""Tests of the added selectors (exploratory; PLAN.md, part B). Run: /usr/bin/python3 -B test_added.py"""
from __future__ import annotations

import numpy as np

import added as A


def _planted(n=300, d=200, C=3, m=5, shift=2.5, seed=0):
    """Gaussian noise features; the first m carry class-mean shifts (each separates one class from the others)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n)
    X = rng.standard_normal((n, d))
    for j in range(m):
        X[:, j] += shift * (y == j % C)
    X = (X - X.mean(0)) / X.std(0)
    return X, y, set(range(m))


def _ssc(Xs, Y):
    """Sum of squared canonical correlations between the columns of Xs and of Y (both centered inside)."""
    qx = np.linalg.qr(Xs - Xs.mean(0))[0]
    yc = Y - Y.mean(0)
    u, s, _ = np.linalg.svd(yc, full_matrices=False)
    qy = u[:, s > 1e-9 * s.max()]
    return float(np.sum((qx.T @ qy) ** 2))


def test_order_ties_take_the_lower_index():
    assert A._order([1.0, 3.0, 3.0, 0.5], 3) == [1, 2, 0]


def test_ols_equals_the_brute_force_greedy_search():
    X, y, _ = _planted(n=200, d=30, C=4, m=6, shift=1.5, seed=1)
    Y = np.eye(4)[y]
    got = A.ols(X, y, 6)
    sel = []
    for _ in range(6):
        cand = [j for j in range(X.shape[1]) if j not in sel]
        sel.append(cand[int(np.argmax([_ssc(X[:, sel + [j]], Y) for j in cand]))])
    assert got == sel, (got, sel)


def test_ols_returns_a_shorter_list_when_no_independent_feature_is_left():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((20, 100))
    X = (X - X.mean(0)) / X.std(0)
    y = np.arange(20) % 2
    out = A.ols(X, y, 60)
    assert 1 <= len(out) < 60 and len(set(out)) == len(out), len(out)


def test_lassonet_ranks_the_planted_features_first():
    X, y, planted = _planted(seed=3)
    out = A.lassonet(X, y, 10, seed=0)
    assert len(planted & set(out[:5])) >= 4, out


def test_stg_ranks_the_planted_features_first():
    X, y, planted = _planted(seed=4)
    for name in A.STG_NAMES:
        out = A.rank(name, X, y, 10, seed=0)[0]
        assert len(planted & set(out[:5])) >= 4, (name, out)


def test_rank_is_reproducible_for_a_seed():
    X, y, _ = _planted(n=120, d=60, seed=5)
    for name in ("lassonet", "stg_l01"):
        assert A.rank(name, X, y, 8, seed=1)[0] == A.rank(name, X, y, 8, seed=1)[0], name


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t0:.1f} s)", flush=True)
    print("all tests passed on", A.DEV)
