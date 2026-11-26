#!/usr/bin/env python3
"""Competitor of v1 (memo 17, section 13): forward selection on the mean pairwise Jeffries-Matusita distance between
Gaussian classes, the standard band selector of remote sensing (Swain & Davis 1978; Bruzzone, Roli & Serpico 1995;
Serpico & Bruzzone 2001; R package varSel). Exact computation on the selected set, with class covariance matrices.

Covariance of class c on the selected set:  Sigma_c = a * A_gamma + (1 - a) * S_c + ridge * I
  S_c      sample covariance of class c (n_c - 1 in the denominator)
  A_gamma  pooled within-class covariance with its off-diagonal multiplied by (1 - gamma)
           (gamma = 0: the sample matrix; "lw": the analytic intensity of Schaefer & Strimmer 2005)
  a = mix  1: one pooled matrix (homoscedastic version); 0: class matrices only (the classical version);
           in between: the class matrix mixed with the pooled one (Friedman 1989; Hoffbeck & Landgrebe 1996).
           A class with fewer than 2 rows uses the pooled matrix.
Bhattacharyya distance of the pair (i, j): B = 1/8 d' Sb^-1 d + 1/2 ln(|Sb| / sqrt(|Sigma_i| |Sigma_j|)), Sb = (Sigma_i + Sigma_j) / 2.
JM = 2 (1 - exp(-B)). The score of a candidate is the increase of the mean JM over the class pairs.
The accounts are kept in the units of v1, D = 8 B, so that 0.5 exp(-D / 8) is the saturation "jm" of tourney.py.

Incremental computation: for every pair the Cholesky factor of Sb on the selected set gains one row per step
(Gram-Schmidt), and so does the factor of every class matrix. The residual variance and the residual mean difference
of every candidate are updated with P x d x k operations per step (P pairs, d features, k selected).
Memory: P x 60 x d numbers (float32 above 4e8), so USPtex with the 13,011-feature bank (57 GB) is out of reach."""
from __future__ import annotations

import numpy as np
import torch

from . import tourney as T

E, DEV, F64 = T.E, T.DEV, T.F64


class JMClass:
    def __init__(self, x, y, sp, K=T.KMAX):
        X = E.t64(x)
        n, d = X.shape
        y = np.asarray(y)
        C = int(y.max()) + 1
        oh = E._onehot(y, C)
        nc = oh.sum(0)
        M = (oh.T @ X) / nc[:, None]
        self.Xc = X - M[torch.as_tensor(y, device=DEV)]
        self.oh, self.d, self.C = oh, d, C
        self.dof = float(max(n - C, 1))
        self.nu = (nc - 1).clamp_min(1)
        A = (self.Xc ** 2).sum(0) / self.dof                      # pooled within-class variances
        self.dead = A < 1e-10
        g = sp["gamma"]
        self.gamma = float(T.Stats(x, y, ridge=sp["ridge"]).lw() if g == "lw" else g)
        self.ridge = float(sp["ridge"])
        a = torch.full((C,), float(sp["mix"]), dtype=F64, device=DEV)
        self.a = torch.where(nc < 2, torch.ones_like(a), a)        # weight of the pooled matrix in each class matrix
        vc = (oh.T @ self.Xc ** 2) / self.nu[:, None]
        self.rc = self.a[:, None] * A[None, :] + (1 - self.a)[:, None] * vc + self.ridge          # (C, d)
        self.iu, self.ju = torch.triu_indices(C, C, 1, device=DEV)
        self.P = P = int(len(self.iu))
        self.rp = (self.rc[self.iu] + self.rc[self.ju]) / 2                                     # (P, d)
        self.mp = M[self.iu] - M[self.ju]                                                       # (P, d)
        big = P * K * d > 4e8
        self.Up = torch.zeros((P, K, d), dtype=torch.float32 if big else F64, device=DEV)
        self.Uc = torch.zeros((C, K, d), dtype=F64, device=DEV)
        self.D = torch.zeros(P, dtype=F64, device=DEV)
        self.order, self.mask = [], self.dead.clone()
        self.step = max(1, int(2e7 // max(d * K, 1)))             # pairs per chunk

    def _gain(self, pp, cols=None):
        """Gain of every candidate (or of cols) on the pairs pp, in the units D = 8 B."""
        rp, mp = self.rp[pp], self.mp[pp]
        rc_i, rc_j = self.rc[self.iu[pp]], self.rc[self.ju[pp]]
        if cols is not None:
            rp, mp, rc_i, rc_j = rp[:, cols], mp[:, cols], rc_i[:, cols], rc_j[:, cols]
        rp = rp.clamp_min(1e-300)
        return mp ** 2 / rp + 4 * torch.log(rp) - 2 * torch.log(rc_i.clamp_min(1e-300)) - 2 * torch.log(rc_j.clamp_min(1e-300))

    def scores(self):
        out = torch.zeros(self.d, dtype=F64, device=DEV)
        free = ~self.mask
        for a in range(0, self.P, self.step):
            pp = torch.arange(a, min(a + self.step, self.P), device=DEV)
            g = self._gain(pp)
            g[:, ~free] = 0.0
            e0 = 0.5 * torch.exp(-self.D[pp] / 8)
            out += (e0[:, None] * -torch.expm1(-g / 8)).sum(0)
        out = out / self.P
        out[self.mask] = -float("inf")
        return out.cpu().numpy()

    def add(self, j):
        j, k = int(j), len(self.order)
        jt = torch.tensor([j], device=DEV)
        for a in range(0, self.P, self.step):
            pp = torch.arange(a, min(a + self.step, self.P), device=DEV)
            self.D[pp] += self._gain(pp, jt)[:, 0]
        # covariances of every feature with j: pooled (shrunk) and per class
        xj = self.Xc[:, j]
        Acol = (self.Xc.T @ xj) / self.dof
        Ajj = float(Acol[j])
        Acol = (1 - self.gamma) * Acol
        Acol[j] = Ajj
        Scol = (self.oh.T @ (self.Xc * xj[:, None])) / self.nu[:, None]
        col = self.a[:, None] * Acol[None, :] + (1 - self.a)[:, None] * Scol
        col[:, j] += self.ridge
        # one Gram-Schmidt step for the class matrices
        sc = self.rc[:, j].clamp_min(1e-300).sqrt()
        prev = torch.bmm(self.Uc[:, :k, j].unsqueeze(1), self.Uc[:, :k, :]).squeeze(1) if k else 0.0
        new = (col - prev) / sc[:, None]
        self.Uc[:, k, :] = new
        self.rc = self.rc - new ** 2
        # and for the pair matrices (average of the two class matrices), with the mean differences
        for a in range(0, self.P, self.step):
            pp = slice(a, min(a + self.step, self.P))
            colp = (col[self.iu[pp]] + col[self.ju[pp]]) / 2
            sp_ = self.rp[pp, j].clamp_min(1e-300).sqrt()
            if k:
                U = self.Up[pp, :k, :].to(F64)
                colp = colp - torch.bmm(U[:, :, j].unsqueeze(1), U).squeeze(1)
                del U
            new = colp / sp_[:, None]
            coef = self.mp[pp, j] / sp_
            self.Up[pp, k, :] = new.to(self.Up.dtype)
            self.rp[pp] = self.rp[pp] - new ** 2
            self.mp[pp] = self.mp[pp] - new * coef[:, None]
            del colp, new
        self.order.append(j)
        self.mask[j] = True


def bhattacharyya_direct(x, y, S, mix, gamma, ridge=1e-3):
    """8 x the Bhattacharyya distance of every class pair on the features S, computed directly (for the tests)."""
    X = np.asarray(x, np.float64)[:, S]
    y = np.asarray(y)
    C = int(y.max()) + 1
    n = len(y)
    mu = np.stack([X[y == c].mean(0) for c in range(C)])
    Xc = X - mu[y]
    A = Xc.T @ Xc / max(n - C, 1)
    Ag = (1 - gamma) * A + gamma * np.diag(np.diag(A))
    Sig = []
    for c in range(C):
        nc = int((y == c).sum())
        if nc < 2:
            Sig.append(Ag + ridge * np.eye(len(S)))
            continue
        Sc = Xc[y == c].T @ Xc[y == c] / (nc - 1)
        Sig.append(mix * Ag + (1 - mix) * Sc + ridge * np.eye(len(S)))
    out = []
    for i, j in zip(*np.triu_indices(C, 1)):
        Sb = (Sig[i] + Sig[j]) / 2
        dm = mu[i] - mu[j]
        ld = lambda m: np.linalg.slogdet(m)[1]          # noqa: E731
        out.append(dm @ np.linalg.solve(Sb, dm) + 4 * ld(Sb) - 2 * ld(Sig[i]) - 2 * ld(Sig[j]))
    return np.array(out)
