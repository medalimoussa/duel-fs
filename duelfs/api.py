"""Public interface of duelfs.

Everything here is a thin layer over the engine (duelfs._engine), which is the code of the paper's held-back run:
a selector called through this module gives the same list as in that run (tests/test_api.py and
tests/test_matches_frozen.py check it).

The conventions of the paper are applied for you:
  - features are z-scored with the statistics of the training rows before any selector sees them;
  - class labels may be anything (they are coded 0..C-1 internally);
  - the classifier is the 1-NN with the L1 distance, on the z-scored features;
  - cross-validation uses five folds inside the training rows, made of whole groups when `groups` is given.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator

from ._engine import duel as _duel
from ._engine import harness as _harness
from ._engine import stopping as _stopping
from ._engine import zoo as _zoo

__all__ = ["METHODS", "DUEL", "Selector", "rank", "standardize", "cv_folds", "nn_accuracy_curve",
           "cv_accuracy_curve", "size_b1", "size_cv_max", "device"]

# name -> (kind, description). "rank": an ordered list of up to `max_features` features; "subset": the selector's own
# subset, ordered (it can be shorter); "hybrid" and "wrapper" use the cross-validated L1 1-NN while they select.
METHODS = {
    "duel_f": ("rank", "DUEL-F, the filter of the paper: one saturating error account per class pair"),
    "duel_h": ("hybrid", "DUEL-H, the hybrid of the paper: DUEL's ranking with pair starts checked by the "
                         "cross-validated L1 1-NN, which also chooses the subset size"),
    "fisher": ("rank", "Fisher score"),
    "relieff": ("rank", "ReliefF"),
    "mrmr": ("rank", "mRMR, mutual information difference form"),
    "jmi": ("rank", "joint mutual information (JMI)"),
    "cmim": ("rank", "conditional mutual information maximisation (CMIM)"),
    "trace": ("rank", "sequential forward selection on the trace criterion (trace-SFS)"),
    "csfs": ("rank", "CSFS (Alimoussa et al., 2021): one feature per cluster of features correlated at 0.95 or more"),
    "soft": ("rank", "Soft-CSFS: the trace criterion with a correlation penalty, at most two features per cluster"),
    "jm_pool": ("rank", "Jeffries-Matusita selector with DUEL's pooled covariance (off-diagonal terms halved)"),
    "jm_class": ("rank", "Jeffries-Matusita selector with class covariances; its memory grows with the number of "
                         "class pairs, so it only fits small problems"),
    "ncfs": ("rank", "neighbourhood component feature selection with the L1 distance (Yang, Wang & Zuo, 2012)"),
    "multisurf": ("rank", "MultiSURF, a Relief variant with an adaptive radius (Urbanowicz et al., 2018)"),
    "hsic": ("rank", "HSIC Lasso (Yamada et al., 2014), block version (Climente-Gonzalez et al., 2019)"),
    "rf": ("rank", "random-forest impurity importance (Breiman, 2001)"),
    "l1lr": ("rank", "multinomial logistic regression with an L1 penalty: order of entry along the path"),
    "fcbf": ("subset", "fast correlation-based filter (Yu & Liu, 2004)"),
    "fast": ("subset", "FAST: clustering by minimum spanning tree, one feature per cluster (Song, Ni & Wang, 2013)"),
    "cat": ("rank", "correlation-adjusted t-scores (Zuber & Strimmer, 2009; Ahdesmaki & Strimmer, 2010)"),
    "wdfs": ("rank", "worst-case discriminative feature selection (Liao et al., 2019)"),
    "uwdfs": ("rank", "uncorrelated worst-case discriminative feature selection, UWDFS-2 (Liao et al., 2019)"),
    "wrapper": ("wrapper", "forward wrapper on the cross-validated accuracy of the L1 1-NN"),
}
_QUERY_LIMIT = 2500          # above this many training rows, the cross-validation uses 2,500 fixed query rows
_STOCHASTIC = ("ncfs", "multisurf", "hsic", "rf")


def device():
    """The device the engine computes on: "cuda" when PyTorch sees a GPU, else "cpu"."""
    return str(_zoo.DEV)


def _check(X, y):
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"X must be a table (rows, features); got {X.ndim} dimension(s)")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError(f"y must hold one label per row of X; got {y.shape} for {len(X)} rows")
    if not np.isfinite(X).all():
        raise ValueError("X holds NaN or infinite values; remove or impute them first")
    classes, codes = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("y holds a single class")
    return X, codes.astype(np.int64), classes


def _method(name):
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; choose among: {', '.join(METHODS)}")
    return name


def standardize(X_train, *others):
    """z-score with the mean and standard deviation of the training rows (a constant feature becomes 0).

    Returns the standardized training table, or a tuple (train, other1, ...) when other tables are given: the test
    rows are standardized with the training statistics, as in the paper."""
    X_train = np.asarray(X_train)
    ms = _duel.zfit(X_train)
    out = tuple(_duel.zapply(np.asarray(x), ms) for x in (X_train, *others))
    return out if others else out[0]


def cv_folds(y, groups=None, n_folds=5, seed=0):
    """The cross-validation fold (0..n_folds-1) of every training row, as in the paper: stratified random folds, or
    folds made of whole groups when `groups` (one group label per row, for example the source image) is given."""
    return _duel.cv_folds(np.asarray(y), None if groups is None else np.asarray(groups), seed=seed, k=n_folds)


def _queries(n, seed):
    return _duel.queries(n, seed) if n > _QUERY_LIMIT else None


def rank(method, X, y, max_features=120, *, groups=None, folds=None, seed=0, standardized=False):
    """The features of X in the order chosen by `method`, best first, as a list of column indices.

    method        a name of METHODS ("duel_f", "duel_h", "fisher", ...).
    X, y          the TRAINING rows (n, d) and their class labels. Never pass test rows.
    max_features  length of the list (the paper uses 120); a "subset" method may return fewer.
    groups        optional group label per row; "duel_h" and "wrapper" then cross-validate on whole groups.
    folds         optional fold of every row, instead of the folds of cv_folds(y, groups, seed=seed).
    seed          seed of the folds and of the methods that draw random numbers (ncfs, multisurf, hsic, rf).
    standardized  set True if X is already z-scored with its own statistics."""
    method = _method(method)
    X, y, _ = _check(X, y)
    Xz = X if standardized else standardize(X)
    K = int(min(max_features, X.shape[1]))
    if METHODS[method][0] in ("hybrid", "wrapper") and folds is None:
        folds = cv_folds(y, groups, seed=seed)
    order, _ = _harness.select(method, Xz, y, None if folds is None else np.asarray(folds), K,
                               q=_queries(len(y), seed), seed=seed)
    return order


def nn_accuracy_curve(order, X_train, y_train, X_test, y_test, *, standardized=False):
    """Accuracy of the L1 1-NN on the test rows after 1, 2, ..., len(order) features of `order`.

    The training rows are the gallery. Unless standardized=True, both tables are z-scored with the training
    statistics first."""
    X_train, y_train, classes = _check(X_train, y_train)
    X_test, y_test = np.asarray(X_test), np.asarray(y_test)
    if not standardized:
        X_train, X_test = standardize(X_train, X_test)
    codes = np.minimum(np.searchsorted(classes, y_test), len(classes) - 1)
    y_test = np.where(classes[codes] == y_test, codes, -1)   # a test label unknown in training can never match
    return _stopping.nn_curve(np.asarray(X_test, np.float64), y_test, np.asarray(X_train, np.float64), y_train,
                              [int(j) for j in order])


def cv_accuracy_curve(order, X, y, *, groups=None, folds=None, seed=0, standardized=False):
    """Cross-validated accuracy of the L1 1-NN on the training rows after 1, 2, ... features of `order`.

    Returns (curve, n_queries). A query row may only use rows of the other folds. With more than 3,000 rows, 2,500
    fixed rows are the queries, as in the paper. n_queries is what the size rule B1 needs."""
    X, y, _ = _check(X, y)
    Xz = np.asarray(X if standardized else standardize(X), np.float64)
    folds = cv_folds(y, groups, seed=seed) if folds is None else np.asarray(folds)
    n = len(y)
    q = np.arange(n) if n <= 3000 else _duel.queries(n, seed)
    curve = _stopping.nn_curve(Xz[q], y[q], Xz, y, [int(j) for j in order], valid=folds[q][:, None] != folds[None, :])
    return curve, len(q)


def size_b1(cv_curve, n_queries):
    """Rule B1 of the paper: the LARGEST number of features whose cross-validated accuracy is within one binomial
    standard error of the best one."""
    return _duel.size_b1(np.asarray(cv_curve), int(n_queries))


def size_cv_max(cv_curve):
    """The usual rule: the number of features with the highest cross-validated accuracy (the first one on ties)."""
    return int(np.argmax(np.asarray(cv_curve))) + 1


class Selector(BaseEstimator):
    """Any selector of the paper as a scikit-learn style transformer.

    Parameters
    ----------
    method : str, default "duel_h"
        A name of duelfs.METHODS.
    size : "b1", "cv_max" or int, default "b1"
        How many features of the list are kept. "b1": rule B1 on the cross-validated accuracy curve of the L1 1-NN
        (the paper's treatment of every hybrid). "cv_max": the size of the highest cross-validated accuracy. An
        integer: that many features, with no cross-validation (the paper's treatment of a filter).
    max_features : int, default 120
        Length of the list from which the size is chosen.
    n_folds : int, default 5
    seed : int, default 0

    Attributes (after fit)
    ----------------------
    ranking_ : array of column indices, best first (at most max_features).
    selected_ : array of the kept column indices, in the order of the ranking.
    n_selected_ : int
    support_ : boolean mask over the columns of X.
    cv_curve_, n_queries_ : the cross-validated accuracy after 1, 2, ... features and the number of query rows
        (None when `size` is an integer).
    classes_, n_features_in_, mean_, scale_ : the class labels, the number of columns, the training statistics.

    transform(X) returns the kept columns of X, unchanged (not z-scored).
    """

    def __init__(self, method="duel_h", size="b1", max_features=120, n_folds=5, seed=0):
        self.method = method
        self.size = size
        self.max_features = max_features
        self.n_folds = n_folds
        self.seed = seed

    def _name(self):
        return _method(self.method)

    def fit(self, X, y, groups=None):
        """Select on the TRAINING rows X (n, d) with labels y; `groups` gives folds made of whole groups."""
        name = self._name()
        if not (self.size in ("b1", "cv_max") or (isinstance(self.size, (int, np.integer)) and self.size >= 1)):
            raise ValueError(f'size must be "b1", "cv_max" or a positive integer; got {self.size!r}')
        X, yc, classes = _check(X, y)
        n, d = X.shape
        self.mean_, self.scale_ = _duel.zfit(X)
        Xz = _duel.zapply(X, (self.mean_, self.scale_))
        K = int(min(self.max_features, d))
        folds = _duel.cv_folds(yc, None if groups is None else np.asarray(groups), seed=self.seed, k=self.n_folds)
        q = _queries(n, self.seed)
        self.cv_curve_, self.n_queries_ = None, None
        if name == "duel_h" and self.size == "b1":                     # exactly the registered DUEL-H
            h = _duel.select_hybrid(Xz, yc, folds, K=K, q=q, seed=self.seed)
            order, k = h["order"], h["k"]
            self.cv_curve_, self.n_queries_ = h["cv"], h["nq"]
        else:
            order, _ = _harness.select(name, Xz, yc, folds, K, q=q, seed=self.seed)
            if len(order) == 0:                                        # a "subset" method may keep nothing
                k = 0
            elif self.size in ("b1", "cv_max"):
                x64 = np.asarray(Xz, np.float64)
                qq = np.arange(n) if n <= 3000 else (q if q is not None else _duel.queries(n, self.seed))
                self.cv_curve_ = _stopping.nn_curve(x64[qq], yc[qq], x64, yc, order,
                                                    valid=folds[qq][:, None] != folds[None, :])
                self.n_queries_ = len(qq)
                k = size_b1(self.cv_curve_, self.n_queries_) if self.size == "b1" else size_cv_max(self.cv_curve_)
            else:
                k = int(min(self.size, len(order)))
        self.ranking_ = np.asarray(order, dtype=np.int64)
        self.n_selected_ = int(k)
        self.selected_ = self.ranking_[:self.n_selected_]
        self.support_ = np.zeros(d, dtype=bool)
        self.support_[self.selected_] = True
        self.classes_, self.n_features_in_ = classes, d
        return self

    def get_support(self, indices=False):
        """The kept columns: a boolean mask, or their indices in the order of the ranking."""
        return self.selected_.copy() if indices else self.support_.copy()

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have {self.n_features_in_} columns")
        return X[:, self.selected_]

    def fit_transform(self, X, y, groups=None):
        return self.fit(X, y, groups=groups).transform(X)


class DUEL(Selector):
    """DUEL, the selector of the paper.

    hybrid=True (default) is DUEL-H: the subset and its size are chosen with the cross-validated L1 1-NN.
    hybrid=False is DUEL-F, the filter: no classifier is used to rank; give `size` an integer to keep that many
    features without any cross-validation.

    >>> sel = DUEL().fit(X_train, y_train)
    >>> sel.selected_                      # the kept columns
    >>> X_train_small = sel.transform(X_train)
    """

    def __init__(self, hybrid=True, size="b1", max_features=120, n_folds=5, seed=0):
        self.hybrid = hybrid
        self.size = size
        self.max_features = max_features
        self.n_folds = n_folds
        self.seed = seed

    def _name(self):
        return "duel_h" if self.hybrid else "duel_f"
