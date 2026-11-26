#!/usr/bin/env python3
"""One protocol for every selector (memo 22, section 5), shared by the development check (dev_board.py) and the
held-back run.

For a TRAIN part (z-scored with TRAIN statistics), its CV folds (whole groups where the data have groups) and a test
part: every selector gives its list, up to K = min(120, d) (a subset selector: its own subset, at most K); then
  - accT: L1 1-NN accuracy on the test part after 1, 2, ... features of the list (TRAIN as the gallery);
  - cv:   L1 1-NN accuracy cross-validated on TRAIN, same folds and queries as DUEL's size rule (all TRAIN rows up to
          3,000, else the fixed 2,500 rows of duel.queries);
  - sizes: B1 (largest size within one binomial standard error of the best CV accuracy; the frozen rule of DUEL-H) and
          the highest CV accuracy (the usual hybrid rule; sensitivity row).
Tables: filters at fixed sizes (5, 10, 20, 40, 60, 120), hybrids at the B1 size, the wrapper at its B1 size."""
from __future__ import annotations

import time

import numpy as np

from . import zoo as Z
from . import stopping as S
from . import duel

FIXED = (5, 10, 20, 40, 60, 120)
ALL_NAMES = list(Z.SELECTORS) + ["wrapper", "duel_h"]


def jm_class_fits(n_classes, d, K=120, limit=4e9):
    """The class-covariance JM keeps P x K x d numbers (memo 17): run it only when they fit in `limit` bytes."""
    return n_classes * (n_classes - 1) / 2 * min(K, d) * d * 4 <= limit


def select(name, Xtr, ytr, folds, K, q=None, seed=0):
    """The list of one selector and the seconds it took."""
    t0 = time.time()
    if name == "duel_h":
        order = duel.select_hybrid(Xtr, ytr, folds, K=K, q=q, seed=seed)["order"]
    elif name == "wrapper":
        from . import wrapper
        order, _ = wrapper.wrapper_l1(Xtr, ytr, folds, K=K, q=q, seed=seed)
    else:
        order, _ = Z.rank(name, Xtr, ytr, K, seed=seed)
    return [int(j) for j in order][:K], time.time() - t0


def curves(order, Xtr, ytr, Xte, yte, folds, q=None, seed=0):
    n = len(ytr)
    q2 = np.arange(n) if n <= 3000 else (np.asarray(q) if q is not None else duel.queries(n, seed))
    x64 = np.asarray(Xtr, np.float64)
    accT = S.nn_curve(np.asarray(Xte, np.float64), yte, x64, ytr, order)
    cv = S.nn_curve(x64[q2], ytr[q2], x64, ytr, order, valid=folds[q2][:, None] != folds[None, :])
    return accT, cv, len(q2)


def sizes(cv, nq):
    """(B1 size, size of the highest CV accuracy)."""
    return duel.size_b1(cv, nq), int(np.argmax(cv)) + 1
