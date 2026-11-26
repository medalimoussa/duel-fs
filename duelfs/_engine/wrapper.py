#!/usr/bin/env python3
"""The wrapper of the paper (memo 22): forward selection on the cross-validated accuracy of the L1 1-NN, the
classifier of every table. Unlike the development board's wrapper (Euclidean 1-NN inside its CV), it is matched.

At every step each remaining feature is scored by the accuracy of the L1 1-NN on TRAIN after adding it (queries: every
TRAIN row up to 2,500, else the fixed 2,500 rows of duel.queries; a query may use only rows of other folds), plus the
mean normalized margin (miss - hit) / (miss + hit) times 0.5 / n_q, which only breaks ties of accuracy (it is worth less
than one query), as in the development board's wrapper. A query counts as correct when its nearest row of its own class
is strictly nearer than its nearest row of another class.

Exactness with neighbour lists: adding a feature only increases L1 distances, so the new nearest hit (miss) of a query
lies among its L current nearest hits (misses) whenever the new minimum found there is at most the (L+1)-th current
distance; the other queries are recomputed in full. The result equals the full computation (test_zoo)."""
from __future__ import annotations

import numpy as np
import torch

from . import zoo as Z

DEV, F32, F64 = Z.DEV, Z.F32, Z.F64


class L1Wrapper:
    def __init__(self, xq, yq, xg, yg, valid, L=64, max_bytes=6e8):
        self.xq, self.xg = Z._t(xq, F32), Z._t(xg, F32)
        self.yq = torch.as_tensor(np.asarray(yq), device=DEV)
        self.yg = torch.as_tensor(np.asarray(yg), device=DEV)
        ok = torch.as_tensor(np.asarray(valid), device=DEV)
        same = self.yq[:, None] == self.yg[None, :]
        self.hitok, self.missok = ok & same, ok & ~same
        self.nq, self.ng = ok.shape
        self.L = int(min(L, self.ng - 1))
        self.Dist = torch.zeros(self.nq, self.ng, dtype=F32, device=DEV)
        self.max_bytes = max_bytes

    def _lists(self, ok):
        Dm = self.Dist.masked_fill(~ok, float("inf"))
        v, i = torch.topk(Dm, self.L + 1, dim=1, largest=False)
        return Dm, v[:, :self.L].contiguous(), i[:, :self.L].contiguous(), v[:, self.L]

    def scores(self, cols):
        """(accuracy, margin) of the L1 1-NN after adding each column of cols: two arrays of len(cols)."""
        Dh, vh, ih, th = self._lists(self.hitok)
        Dm, vm, im, tm = self._lists(self.missok)
        acc, mar = [], []
        ch = max(1, int(self.max_bytes // (self.nq * self.L * 4 * 6)))
        for a in range(0, len(cols), ch):
            c = torch.as_tensor(np.asarray(cols[a:a + ch], np.int64), device=DEV)
            q = self.xq[:, c].T[:, :, None]                                   # (k, nq, 1)
            g = self.xg[:, c].T                                               # (k, ng)
            hit = (vh[None] + (q - g[:, ih]).abs()).min(2).values             # (k, nq)
            miss = (vm[None] + (q - g[:, im]).abs()).min(2).values
            bad = ~((hit <= th[None]) & (miss <= tm[None]))
            for k in torch.nonzero(bad.any(1)).flatten().tolist():
                qs = torch.nonzero(bad[k]).flatten()
                j = int(c[k])
                inc = (self.xq[qs, j][:, None] - self.xg[None, :, j]).abs()
                hit[k, qs] = (Dh[qs] + inc).min(1).values
                miss[k, qs] = (Dm[qs] + inc).min(1).values
            acc.append((hit < miss).to(F64).mean(1))
            mar.append(((miss - hit) / (miss + hit + 1e-12)).to(F64).nan_to_num(nan=-1.0).mean(1))
        return torch.cat(acc).cpu().numpy(), torch.cat(mar).cpu().numpy()

    def add(self, j):
        self.Dist += (self.xq[:, j][:, None] - self.xg[None, :, j]).abs()


def wrapper_l1(X, y, folds, K=120, q=None, seed=0):
    """Forward wrapper: returns the ordered list (K features, or d) and the criterion of each step."""
    from . import duel
    X, y, folds = np.asarray(X), np.asarray(y), np.asarray(folds)
    n, d = X.shape
    qa = np.arange(n) if n <= 2500 else (np.asarray(q) if q is not None else duel.queries(n, seed))
    w = L1Wrapper(X[qa], y[qa], X, y, folds[qa][:, None] != folds[None, :])
    order, hist = [], []
    alive = np.ones(d, bool)
    for _ in range(min(K, d)):
        cols = np.flatnonzero(alive)
        acc, mar = w.scores(cols)
        s = acc + mar * (0.5 / w.nq)
        b = int(np.lexsort((cols, -s))[0])
        j = int(cols[b])
        order.append(j)
        hist.append((float(acc[b]), float(mar[b])))
        alive[j] = False
        w.add(j)
    return order, np.asarray(hist)
