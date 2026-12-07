#!/usr/bin/env python3
"""Three closed-form classifiers evaluated after EVERY prefix of a ranking (sizes 1..K in one pass). Classifier study
of 2026-11-27 (exploratory; PLAN.md, Record entry of that day). Each one follows scikit-learn 1.7.0 with its default
settings, and test_clf.py checks that the predictions are those of scikit-learn fitted on the same columns:

  ncm   nearest class mean, Euclidean distance              sklearn.neighbors.NearestCentroid()
  gnb   Gaussian naive Bayes                                sklearn.naive_bayes.GaussianNB()           (var_smoothing 1e-9)
  lda   linear discriminant analysis, Ledoit-Wolf shrinkage sklearn.discriminant_analysis.LinearDiscriminantAnalysis(
        of each class covariance (then pooled)                  solver="lsqr", shrinkage="auto")   (as PLAN.md, A3)

predict_all(xg, yg, xq, C) -> {name: (m, K) predicted class of each query row after 1..K columns}.
xg (n, K): TRAIN rows, the columns already in the order of the ranking; yg (n,): labels in 0..C-1 (a class may be
absent, as happens in a fold of a small dataset: it is then never predicted, as in scikit-learn); xq (m, K): query rows.
All computations are in 64-bit floats; the device is that of the tensors."""
from __future__ import annotations

import math

import torch

F64 = torch.float64
NAMES = ("ncm", "gnb", "lda")
EPS = float(torch.finfo(F64).eps)
VAR_SMOOTHING = 1e-9                      # GaussianNB default
CHUNK = 6.0e7                             # at most this many (query, class) cells are handled at once


class Fit:
    """Per-class statistics of the TRAIN rows on the K ordered columns."""

    def __init__(self, xg, yg, C):
        n, K = xg.shape
        dev = xg.device
        self.C, self.K, self.n = C, K, n
        self.cnt = torch.bincount(yg, minlength=C).to(F64)                     # (C,)
        self.present = self.cnt > 0
        nc = self.cnt.clamp(min=1.0)
        self.means = torch.zeros(C, K, dtype=F64, device=dev).index_add_(0, yg, xg) / nc[:, None]
        xc = xg - self.means[yg]
        srt = torch.argsort(yg, stable=True)
        ys = yg[srt]
        start = torch.cumsum(torch.bincount(ys, minlength=C), 0) - torch.bincount(ys, minlength=C)
        pos = torch.arange(n, device=dev) - start[ys]
        nmax = int(self.cnt.max().item())
        self.P = torch.zeros(C, nmax, K, dtype=F64, device=dev)               # class-centred rows, zero rows = padding
        self.P[ys, pos] = xc[srt]
        self.var = (self.P ** 2).sum(1) / nc[:, None]                          # biased class variances (C, K)
        self.prior = self.cnt / n                                              # class frequencies
        self.logprior = torch.where(self.present, torch.log(self.prior.clamp(min=1e-300)), torch.full_like(self.prior, -math.inf))
        self.var_all = xg.var(0, unbiased=False)                               # variance of every column over all TRAIN rows


def _chunks(m, C):
    step = max(1, int(CHUNK // max(C, 1)))
    return [(a, min(a + step, m)) for a in range(0, m, step)]


def ncm(f: Fit, xq):
    """Nearest class mean: argmin of the squared Euclidean distance (first class on a tie)."""
    m, K = xq.shape
    out = torch.empty(m, K, dtype=torch.long, device=xq.device)
    bar = torch.where(f.present, torch.zeros_like(f.cnt), torch.full_like(f.cnt, math.inf))
    for a, b in _chunks(m, f.C):
        S = bar[None, :].repeat(b - a, 1)
        for j in range(K):
            S += (xq[a:b, j, None] - f.means[None, :, j]) ** 2
            out[a:b, j] = S.argmin(1)
    return out


def gnb(f: Fit, xq):
    """Gaussian naive Bayes. The variance floor of scikit-learn, 1e-9 times the largest variance of the columns used,
    depends on the size: when it changes, the sums are recomputed with the new floor."""
    m, K = xq.shape
    out = torch.empty(m, K, dtype=torch.long, device=xq.device)
    floor = VAR_SMOOTHING * torch.cummax(f.var_all, 0).values                  # (K,)
    log2pi = math.log(2.0 * math.pi)

    def term(a, b, j, e):
        v = f.var[:, j] + e
        return -0.5 * (log2pi + torch.log(v))[None, :] - 0.5 * (xq[a:b, j, None] - f.means[None, :, j]) ** 2 / v[None, :]

    for a, b in _chunks(m, f.C):
        S = torch.zeros(b - a, f.C, dtype=F64, device=xq.device)
        for j in range(K):
            e = floor[j]
            if j > 0 and float(e) != float(floor[j - 1]):
                S.zero_()
                for i in range(j):
                    S += term(a, b, i, e)
            S += term(a, b, j, e)
            out[a:b, j] = (S + f.logprior[None, :]).argmax(1)
    return out


def lda_shrinkage(f: Fit):
    """Ledoit-Wolf shrinkage of every class on the first k columns, k = 1..K, as sklearn.covariance.ledoit_wolf applied
    to the class rows standardised by StandardScaler (what LinearDiscriminantAnalysis does with shrinkage='auto').
    Returns cov (C, K, K) biased class covariances, scale2 (C, K), shrink (C, K), mu (C, K)."""
    C, K = f.C, f.K
    nc = f.cnt.clamp(min=1.0)
    # StandardScaler: a column is constant in the class when var <= n * eps * var + (n * mean * eps)^2, mean = class mean
    const = f.var <= nc[:, None] * EPS * f.var + (nc[:, None] * f.means * EPS) ** 2
    scale = torch.where(const, torch.ones_like(f.var), torch.sqrt(f.var))
    Xs = f.P / scale[:, None, :]                                               # standardised class rows (C, nmax, K)
    S = torch.bmm(Xs.transpose(1, 2), Xs) / nc[:, None, None]                 # their empirical covariance (C, K, K)
    diag = torch.diagonal(S, dim1=1, dim2=2)                                   # (C, K)
    k = torch.arange(1, K + 1, dtype=F64, device=S.device)[None, :]
    tr = torch.cumsum(diag, 1)                                                 # trace of the leading block
    mu = tr / k
    Q = S ** 2
    low = torch.tril(Q).sum(2)                                                 # row t: sum of Q[t, i], i <= t
    delta_ = torch.cumsum(2.0 * low - torch.diagonal(Q, dim1=1, dim2=2), 1)    # sum of Q over the leading block
    beta_ = (torch.cumsum(Xs ** 2, 2) ** 2).sum(1)                             # sum over rows of (squared norm)^2
    n = nc[:, None]
    beta = 1.0 / (k * n) * (beta_ / n - delta_)
    delta = (delta_ - 2.0 * mu * tr + k * mu ** 2) / k
    beta = torch.minimum(beta, delta)
    shrink = torch.where(beta == 0, torch.zeros_like(beta), beta / delta)
    shrink[:, 0] = 0.0                                                         # one column: scikit-learn returns 0
    shrink = torch.nan_to_num(shrink, nan=0.0, posinf=0.0, neginf=0.0)
    cov = torch.bmm(f.P.transpose(1, 2), f.P) / nc[:, None, None]
    return cov, scale ** 2, shrink, mu


def lda(f: Fit, xq):
    """LDA with the pooled Ledoit-Wolf covariance; minimum-norm least squares as scipy.linalg.lstsq (cut-off eps)."""
    m, K = xq.shape
    out = torch.empty(m, K, dtype=torch.long, device=xq.device)
    cov, scale2, shrink, mu = lda_shrinkage(f)
    absent = ~f.present
    for kk in range(1, K + 1):
        w = f.prior * (1.0 - shrink[:, kk - 1])                                # (C,)
        pooled = torch.einsum("c,cij->ij", w, cov[:, :kk, :kk])
        pooled = pooled + torch.diag((f.prior * shrink[:, kk - 1] * mu[:, kk - 1])[:, None].mul(scale2[:, :kk]).sum(0))
        lam, V = torch.linalg.eigh(pooled)
        keep = lam.abs() > EPS * lam.abs().max()
        inv = (V[:, keep] / lam[keep][None, :]) @ V[:, keep].T
        coef = f.means[:, :kk] @ inv                                           # (C, kk)
        icpt = -0.5 * (f.means[:, :kk] * coef).sum(1) + f.logprior
        icpt = torch.where(absent, torch.full_like(icpt, -math.inf), icpt)
        for a, b in _chunks(m, f.C):
            out[a:b, kk - 1] = (xq[a:b, :kk] @ coef.T + icpt[None, :]).argmax(1)
    return out


FUN = {"ncm": ncm, "gnb": gnb, "lda": lda}


def predict_all(xg, yg, xq, C, names=NAMES):
    f = Fit(xg, yg, C)
    return {n: FUN[n](f, xq) for n in names}
