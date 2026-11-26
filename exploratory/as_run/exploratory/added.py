#!/usr/bin/env python3
"""Selectors added after the registered held-back run of Paper B (exploratory; PLAN.md, part B).

Each one is the unmodified reference implementation of its authors, installed in pkgs/ (pip --no-deps --target):
  ols       forward selection on the sum of squared canonical correlations with the one-hot labels, by orthogonal
            least squares (Zhang & Lang, Pattern Recognition 2022): FastCan 0.5.0, greedy search, default tolerance
  lassonet  LassoNet (Lemhadri et al., JMLR 2021): lassonet 0.0.22, every default (one hidden layer of 100 units,
            M = 10, path multiplier 1.02); the features are ranked by the penalty at which they leave the path
  stg       stochastic gates (Yamada et al., ICML 2020): stg 0.1.2 with the settings of the authors' classification
            example (hidden layers 60 and 20, tanh, SGD with learning rate 0.1, full batch, sigma = 0.5, 6,000 epochs);
            the features are ranked by their gate parameter mu. Its penalty weight lambda has no dataset-free value:
            stg_l002, stg_l01 and stg_l05 are the three values planned for the development data; stg_p002, stg_p01
            and stg_p05 are the same values per feature (amendment of 2026-11-19, PLAN.md, Record).

X = TRAIN features z-scored with TRAIN statistics (n, d); y = labels 0..C-1. Returns the features in order, best first.
Deviations, fixed in PLAN.md before any run: the two networks see at most ROWS_MAX TRAIN rows (stratified sample, as the
registered zoo does for its costly selectors); ties are broken by the lower feature index; a list can be shorter than K
when the method cannot go further (ols: at most n - 1 features, the rank of the centred TRAIN matrix)."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PB = HERE.parent
for p in (HERE / "pkgs", PB / "competitors"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import zoo as Z  # noqa: E402  (the frozen zoo: sets the paths of the frozen modules and the GPU memory cap)
import torch  # noqa: E402

DEV = str(Z.DEV)
ROWS_MAX = 5000
STG_EPOCHS = 6000
STG_LAMBDAS = {"stg_l002": 0.02, "stg_l01": 0.1, "stg_l05": 0.5}        # the package's `lam`, as planned
STG_PER_FEATURE = {"stg_p002": 0.02, "stg_p01": 0.1, "stg_p05": 0.5}    # amendment of 2026-11-19 (PLAN.md, Record):
STG_EXAMPLE_D = 20                                                       # lam = value x d / 20, see _stg
STG_NAMES = list(STG_LAMBDAS) + list(STG_PER_FEATURE)


def _order(score, K):
    """Indices by decreasing score; ties by the lower index."""
    score = np.asarray(score, np.float64)
    return [int(j) for j in np.lexsort((np.arange(len(score)), -score))[:K]]


def ols(X, y, K, seed=0):
    from fastcan import FastCan
    X = np.asarray(X, np.float64)
    y = np.asarray(y)
    Y = np.zeros((len(y), int(y.max()) + 1))
    Y[np.arange(len(y)), y] = 1.0
    k = min(K, X.shape[1], len(y) - 1)       # the centred TRAIN matrix has rank n - 1 at most: nothing independent beyond
    while k >= 1:
        try:
            return [int(j) for j in FastCan(n_features_to_select=k, verbose=0).fit(X, Y).indices_]
        except RuntimeError as ex:                     # no independent or useful feature left after i selections
            m = re.search(r"with the (\d+) selected|selecting the (\d+)th", str(ex))
            if not m:
                raise
            i = int(m.group(1) or m.group(2))
            if i >= k:
                raise
            k = i
    return []


def lassonet(X, y, K, seed=0):
    from lassonet import LassoNetClassifier
    rows = Z._stratified(y, ROWS_MAX, seed)
    Xr, yr = np.asarray(X, np.float32)[rows], np.asarray(y, np.int64)[rows]
    model = LassoNetClassifier(device=torch.device(DEV), verbose=0, random_state=seed, torch_seed=seed)
    model.path(Xr, yr)
    imp = model.feature_importances_
    imp = imp.detach().cpu().numpy() if hasattr(imp, "detach") else np.asarray(imp)
    del model
    return _order(imp, K)


def _stg(lam, per_feature=False):
    """per_feature: the package averages its penalty over the d features (loss + lam x mean_d of the gate
    probabilities), so a given `lam` weighs d times less per feature on a wide bank. The authors' example has d = 20;
    with per_feature the weight per feature is the example's: lam_used = lam x d / 20."""
    def run(X, y, K, seed=0):
        import collections
        import collections.abc
        for nm in ("Sequence", "Mapping", "Set", "MutableMapping", "MutableSequence", "Iterable"):
            if not hasattr(collections, nm):        # stg 0.1.2 (2020) uses names that left `collections` in Python 3.10;
                setattr(collections, nm, getattr(collections.abc, nm))   # aliased here, the package itself is unmodified
        from stg import STG
        rows = Z._stratified(y, ROWS_MAX, seed)
        Xr, yr = np.asarray(X, np.float32)[rows], np.asarray(y, np.int64)[rows]
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = STG(task_type="classification", input_dim=Xr.shape[1], output_dim=int(yr.max()) + 1, hidden_dims=[60, 20],
                    activation="tanh", optimizer="SGD", learning_rate=0.1, batch_size=Xr.shape[0], feature_selection=True,
                    sigma=0.5, lam=lam * Xr.shape[1] / STG_EXAMPLE_D if per_feature else lam, random_state=seed,
                    device=torch.device(DEV))
        model.fit(Xr, yr, nr_epochs=STG_EPOCHS, verbose=False)
        mu = np.asarray(model.get_gates(mode="raw"), np.float64)
        del model
        return _order(mu, K)
    return run


SELECTORS = {"ols": ols, "lassonet": lassonet, **{name: _stg(lam) for name, lam in STG_LAMBDAS.items()},
             **{name: _stg(lam, per_feature=True) for name, lam in STG_PER_FEATURE.items()}}


def rank(name, X, y, K, seed=0):
    """The ordered features of the added selector `name` (at most K) and the seconds used."""
    t0 = time.time()
    out = SELECTORS[name](X, y, K, seed=seed)
    return [int(j) for j in out][:K], time.time() - t0
