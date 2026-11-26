#!/usr/bin/env python3
"""DUEL, frozen 2026-11-16 (memo 22): the entry point of the method for every later run. It wraps the tournament code
without changing it; test_tourney.py checks that it reproduces the stored development lists.

Two versions, in the taxonomy of the paper (filter / wrapper / hybrid):

  DUEL-F (filter): the ranking of stages 1-3 with no classifier at all = tournament variant "v1" (frozen 2026-11-14;
      plain numpy reference: ref_v1.py). Pair starts are left out: they are safe only with the classifier's
      arbitration (memo 18: pair starts decided by the statistic alone cost 3.6 to 3.8 points on ISOLET and HAR).
      A filter is reported at fixed sizes.          ->  rank_filter(X, y, K)

  DUEL-H (hybrid): the frozen DUEL of memo 20, section 7 = tournament variant "v2c_fast": the same ranking, with pair
      starts arbitrated by the cross-validated L1 1-NN, traced to 120 features; then the size is chosen on the same
      classifier's cross-validated curve: the LARGEST size whose accuracy is within one binomial standard error of the
      best (rule B1 of memo 20).                    ->  select_hybrid(X, y, folds)

Inputs: X = TRAIN features (n, d) z-scored with TRAIN statistics (zfit / zapply; the test rows use the same
statistics); y = class labels 0..C-1; folds = the cross-validation fold of every TRAIN row (cv_folds: whole groups where
the data have groups, else stratified random folds). CV queries: every TRAIN row up to 2,500 (pair check) and 3,000
(size rule), else the same fixed 2,500 rows (queries()). The classifier is always the 1-NN with the L1 distance.
"""
from __future__ import annotations

import numpy as np

from . import pairstart as PS
from . import stopping as S
from . import tourney as T

CONSTANTS = dict(
    correlation_strength=0.5,      # gamma: correlations between features at half strength in the conditioning
    ridge=1e-3,                    # added to the pooled within-class variances
    nu0=10.0,                      # class correlations shrunk towards the pooled ones with the weight of 10 rows
    kappa=1.0,                     # chance level of the partner term, x 1
    pair_screen=(10_000, 200),     # closed-form pre-screen keeps 10,000 pairs, the exact score keeps 200
    pair_check_z=2.0,              # a pair starts only if the CV 1-NN prefers it to the two best singles by z > 2
    list_length=120,               # the list is traced to 120 features (or d)
    size_rule="largest k with a_k >= a_max - sqrt(a_max (1 - a_max) / n_q)",
)
SPEC_F, SPEC_H = T.V["v1"], T.V["v2c_fast"]


def zfit(x):
    """TRAIN mean and standard deviation of every feature (a constant feature gets 1)."""
    m, s = x.mean(0), x.std(0)
    return m, np.where(s < 1e-8, 1.0, s)


def zapply(x, ms):
    return (x - ms[0]) / ms[1]


def cv_folds(y, groups=None, seed=0, k=5):
    """Fold of every TRAIN row, as in the development test bed (rethink/data.py): whole groups (at most k folds) when
    groups are given, else stratified random folds."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    rnd = np.zeros(len(y), np.int64)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        rnd[idx] = np.arange(len(idx)) % k
    if groups is None:
        return rnd
    ids = np.unique(groups)
    if len(ids) <= k:
        return np.searchsorted(ids, groups)
    return (rng.permutation(len(ids)) % k)[np.searchsorted(ids, groups)]


def queries(n, seed=0):
    """The fixed CV query rows when TRAIN is large: 2,500 rows drawn with the seed of the test bed (7 + seed)."""
    rng = np.random.default_rng(7 + seed)
    return np.sort(rng.permutation(n)[:2500])


def rank_filter(X, y, K=120):
    """DUEL-F: the first K features of the classifier-free ranking (v1)."""
    sp = SPEC_F
    return [int(j) for j in T.forward(T.Pair(T.Stats(X, y, ridge=sp["ridge"]), sp), min(K, X.shape[1]), sp)]


def size_b1(cv, nq):
    """Rule B1: the largest size whose CV accuracy is within one binomial standard error of the best."""
    best = float(np.max(cv))
    se = np.sqrt(best * (1 - best) / nq)
    return int(np.flatnonzero(np.asarray(cv) >= best - se)[-1]) + 1


def select_hybrid(X, y, folds, K=120, q=None, seed=0):
    """DUEL-H. Returns order (the list, up to K), cv (CV accuracy of the L1 1-NN after 1..len(order) features), nq,
    k (the size kept), subset (the first k features) and pair_starts (positions where a pair was added)."""
    X, y, folds = np.asarray(X), np.asarray(y), np.asarray(folds)
    n = len(y)
    if q is None and n > 2500:
        q = queries(n, seed)
    sp = SPEC_H
    sc = T.Pair(T.Stats(X, y, ridge=sp["ridge"]), sp)
    qa = np.arange(n) if n <= 2500 else np.asarray(q)                  # queries of the pair check
    cv = PS.CVCheck(X[qa], y[qa], X, y, folds[qa][:, None] != folds[None, :])
    order = PS.forward_ps(sc, min(K, X.shape[1]), sp, cv=cv)
    qb = np.arange(n) if n <= 3000 else np.asarray(q)                  # queries of the size rule
    x64 = np.asarray(X, np.float64)
    curve = S.nn_curve(x64[qb], y[qb], x64, y, order, valid=folds[qb][:, None] != folds[None, :])
    k = size_b1(curve, len(qb))
    out = dict(order=order, cv=curve, nq=len(qb), k=k, subset=order[:k], pair_starts=list(getattr(sc, "pair_starts", [])))
    del sc, cv
    T.E.free()
    return out
