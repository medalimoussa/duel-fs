#!/usr/bin/env python3
"""Tests of readouts.py on DEVELOPMENT data (never the held-back data). Run: /usr/bin/python3 -B test_readouts.py

Accuracies are means taken in 32-bit floats on the GPU (as the frozen curve function does), so they are compared with the
64-bit references to 1e-6; one differing prediction would change an accuracy by 1/n >= 2e-4."""
from __future__ import annotations

import numpy as np

import readouts as RO
import harness as H
import stopping as S
import tourney as T


def _rep(cfg="lung"):
    R = T.RR.Rep(cfg, 0)
    xt, xa = np.asarray(R.xt, np.float64), np.asarray(R.xa, np.float64)
    return R, xt, np.asarray(R.yt), xa, np.asarray(R.ya)


def _brute(xtr, ytr, xte, yte, p, k):
    """Numpy reference in 64-bit floats: k-NN with distance |.|^p summed; vote ties -> the nearest neighbour's class."""
    D = (np.abs(xte[:, None, :] - xtr[None, :, :]) ** p).sum(2)
    idx = np.argsort(D, 1, kind="stable")[:, :k]
    pred = []
    for row in ytr[idx]:
        cnt = [(row == c).sum() for c in row]
        pred.append(row[int(np.argmax(cnt))])
    return float((np.array(pred) == yte).mean())


def test_curves_on_the_selected_columns_equal_the_frozen_call():
    R, xt, yt, xa, ya = _rep()
    order = list(np.random.default_rng(0).permutation(R.d)[:40])
    fold = np.asarray(R.fold_g)
    a1, c1, n1 = H.curves(order, xt, yt, xa, ya, fold, q=R.q, seed=0)
    a2, c2, n2 = RO.curves_cols(order, xt, yt, xa, ya, fold, R.q, 0)
    assert np.array_equal(a1, a2) and np.array_equal(c1, c2) and n1 == n2


def test_l1_readout_equals_the_frozen_curve_and_short_lists_are_used_whole():
    R, xt, yt, xa, ya = _rep()
    order = list(np.random.default_rng(1).permutation(R.d)[:120])
    ref = S.nn_curve(xa, ya, xt, yt, order)
    acc = RO.readouts(order, xt, yt, xa, ya)
    assert all(acc[0, i] == ref[k - 1] for i, k in enumerate(RO.SIZES))
    short = RO.readouts(order[:30], xt, yt, xa, ya)
    assert short[0, 2] == ref[19] and all(short[0, i] == ref[29] for i in (3, 4, 5))
    assert np.array_equal(short[:, 3], short[:, 5])


def test_l2_and_knn_equal_a_brute_force_reference():
    R, xt, yt, xa, ya = _rep()
    order = list(np.random.default_rng(2).permutation(R.d)[:60])
    acc = RO.readouts(order, xt, yt, xa, ya)
    for i, k in enumerate(RO.SIZES[:5]):
        c = order[:k]
        assert abs(acc[1, i] - _brute(xt[:, c], yt, xa[:, c], ya, 2, 1)) < 1e-6, ("L2", k)
        assert abs(acc[2, i] - _brute(xt[:, c], yt, xa[:, c], ya, 1, RO.KNN)) < 1e-6, ("5-NN", k)
        assert abs(acc[0, i] - _brute(xt[:, c], yt, xa[:, c], ya, 1, 1)) < 1e-6, ("L1", k)


def test_all_features_equals_a_brute_force_reference():
    R, xt, yt, xa, ya = _rep("tox171")
    got = RO.all_features(xt, yt, xa, ya, block=500, rows=37)
    D = np.zeros((len(ya), len(yt)))
    for b in range(0, xt.shape[1], 1000):
        D += np.abs(xa[:, None, b:b + 1000] - xt[None, :, b:b + 1000]).sum(2)
    assert abs(got - float((yt[D.argmin(1)] == ya).mean())) < 1e-6


def test_lda_is_scikit_learn_with_ledoit_wolf_shrinkage():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    R, xt, yt, xa, ya = _rep()
    c = list(np.random.default_rng(3).permutation(R.d)[:20])
    ref = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(xt[:, c], yt).score(xa[:, c], ya)
    assert abs(RO.readouts(c, xt, yt, xa, ya)[3, 2] - ref) < 1e-6


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t0:.1f} s)", flush=True)
    print("all tests passed on", RO.DEV)
