#!/usr/bin/env python3
"""v2a (memo 18): v1 with the accounts of the class pairs read from the classifier.

v1 keeps, for every class pair, an account D accumulated from in-sample statistics; the saturation Phi(-sqrt(D)/2)
decides which pairs still need features. In-sample accounts are optimistic (on small data a pair looks separated long
before it is) and they ignore what the nearest-neighbour classifier really confuses.

v2a keeps the gains of v1 (class means with the correlations halved + partner term) but, after every step, replaces
the accounts by the pair confusion of the L1 1-NN on the selected features, measured by cross-validation on TRAIN
(the group folds of the test bed; at most 2,500 query rows): for a query of class i and a rival class j, the pair is
confused when the nearest training row of class j (in the other folds) is closer than the nearest row of class i.
e_p = (confusions of the pair + 0.5) / (queries of the two classes + 1), and the account is the Gaussian distance that
gives this error: D_p = (2 Phi^-1(1 - e_p))^2 (0 when e_p >= 0.5). The classifier is run once per step on the current
set, never on the candidates: the ranking stays a statistic. The same pass gives the cross-validated accuracy used to
choose the size."""
from __future__ import annotations

import numpy as np
import torch

from . import tourney as T

DEV, F64 = T.DEV, T.F64


class PairCV(T.Pair):
    def __init__(self, st, sp, xq, yq, xg, yg, valid):
        self.f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)          # noqa: E731
        self.xq, self.xg = self.f32(xq), self.f32(xg)
        self.yq = torch.as_tensor(np.asarray(yq), device=DEV)
        self.yg = np.asarray(yg)
        self.bad = ~torch.as_tensor(np.asarray(valid), device=DEV)          # (nq, ng): rows a query may not use
        self.Dist = torch.zeros(self.xq.shape[0], self.xg.shape[0], dtype=torch.float32, device=DEV)
        super().__init__(st, sp)
        C = st.C
        self.cols = [torch.as_tensor(np.flatnonzero(self.yg == c), device=DEV) for c in range(C)]
        self.ohq = torch.zeros(len(self.yq), C, dtype=F64, device=DEV)
        self.ohq[torch.arange(len(self.yq), device=DEV), self.yq] = 1.0
        nq = self.ohq.sum(0)
        self.den = nq[st.iu] + nq[st.ju] + 1.0
        self.cv_acc = []

    def confusion(self):
        """Pair errors e_p and overall accuracy of the cross-validated L1 1-NN on the selected features."""
        Dm = self.Dist.masked_fill(self.bad, float("inf"))
        mins = torch.stack([Dm[:, c].min(1).values if len(c) else torch.full((Dm.shape[0],), float("inf"), device=DEV)
                            for c in self.cols], 1)                         # (nq, C): nearest row of every class
        own = mins.gather(1, self.yq[:, None])
        conf = (mins < own).double() + 0.5 * (mins == own).double()
        conf[torch.arange(len(self.yq), device=DEV), self.yq] = 0.0
        CM = self.ohq.T @ conf                                              # CM[i, j]: queries of i confused with j
        st = self.st
        e = (CM[st.iu, st.ju] + CM[st.ju, st.iu] + 0.5) / self.den
        acc = float((mins.argmin(1) == self.yq).double().mean())
        return e, acc

    def add(self, j):
        super().add(j)                                                      # gains, residuals and partner sums of v1
        j = int(j)
        self.Dist += (self.xq[:, j:j + 1] - self.xg[None, :, j]).abs()
        e, acc = self.confusion()
        self.cv_acc.append(acc)
        z = torch.special.ndtri((1 - e).clamp(0.5, 1 - 1e-12))
        self.D = (2 * z) ** 2                                               # accounts read from the classifier
        self.active = self.all


def make(ctx, sp):
    R = ctx.R
    q = np.arange(len(R.yt)) if len(R.yt) <= 2500 else R.q
    fold = np.asarray(R.fold_g)
    valid = fold[q][:, None] != fold[None, :]
    return PairCV(ctx.stats(sp["ridge"], sp["xform"]), sp, R.xt[q], R.yt[q], R.xt, R.yt, valid)
