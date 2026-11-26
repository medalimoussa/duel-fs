#!/usr/bin/env python3
"""v1 of the selection method of Paper B (frozen 2026-11-14): reference implementation in plain numpy.

Written from the text of memo 16, section 4, by the independent reviewer of that memo (review16/implementation/
ref_impl.py), and kept here as the definition of v1. tourney.py (variant "v1") is the fast version; test_tourney.py
checks that both give the same list.

Input: X (n, d) = the TRAIN features, z-scored; y (n,) = class labels 0..C-1. Output: the ordered list of K features,
the accounts D of the class pairs, and the number of exact ties at the top at each step.

One account D per class pair (squared distance accumulated by the selected features). At each step every candidate f
brings to every pair a gain = class-mean part + partner part:
  class-mean part: f is regressed on the selected features inside the classes, with the covariances between features
      multiplied by (1 - gamma); the residual difference of the two class means, squared, over the residual variance;
  partner part: for every selected feature s, T = 4 ln(1 - rb^2) - 2 ln(1 - r1^2) - 2 ln(1 - r2^2) - kappa (1 + rb^2)(w1 + w2),
      floored at 0, with r1, r2 the correlations of (f, s) inside the two classes (shrunk towards the pooled one with the
      weight of nu0 rows), rb their mean, w_c = (1 - lambda_c)^2 / (n_c - 1); the part is the mean of T over the selected s.
Score of f = mean over the pairs of Phi(-sqrt(D)/2) - Phi(-sqrt(D + gain)/2). The best candidate is taken (lowest index on
exact ties) and its gains are added to the accounts.
Constants: gamma = 0.5, ridge = 1e-3, nu0 = 10, kappa = 1."""
import numpy as np
from scipy.stats import norm


def ref_select(X, y, K=60, gamma=0.5, ridge=1e-3, nu0=10.0, kappa=1.0):
    n, d = X.shape
    C = int(y.max()) + 1
    oh = np.eye(C)[y]
    nc = oh.sum(0)
    M = oh.T @ X / nc[:, None]                       # class means
    Xc = X - M[y]                                    # rows centred on their class mean
    dof = max(n - C, 1)
    raw = (Xc ** 2).sum(0) / dof                     # pooled within-class variance
    sig = raw + ridge
    iu, ju = np.triu_indices(C, 1)                   # the class pairs
    D = np.zeros(len(iu))
    S, Cs = [], []
    Tsum = np.zeros((len(iu), d))                    # partner term summed over the selected features
    nu = np.maximum(nc - 1, 0)
    vraw = (oh.T @ Xc ** 2) / np.maximum(nu, 1)[:, None]            # class variances
    lam = nu0 / (nu0 + nu)                           # weight of the pooled correlation in a class correlation
    lam[nu < 2] = 1.0
    w = (1 - lam) ** 2 / np.maximum(nu, 1)
    delta = M[iu] - M[ju]
    ties = []
    for _ in range(min(K, d)):
        if not S:
            g = delta ** 2 / sig[None, :]
        else:
            Cm = np.stack(Cs)                        # shrunk covariances of the selected features with all features
            A = np.linalg.solve(Cm[:, S], Cm)        # regression of every feature on the selected ones
            v = np.maximum(sig - (Cm * A).sum(0), 1e-12)
            RM = M - M[:, S] @ A                     # residual class means
            g = (RM[iu] - RM[ju]) ** 2 / v[None, :] + Tsum / len(S)
        score = (norm.cdf(-0.5 * np.sqrt(D))[:, None] - norm.cdf(-0.5 * np.sqrt(D[:, None] + g))).mean(0)
        score[S] = -np.inf
        score[raw < 1e-10] = -np.inf                 # constant features are never taken
        j = int(np.argmax(score))
        ties.append(int((score == score[j]).sum()))
        D = D + g[:, j]
        S.append(j)
        c = Xc.T @ Xc[:, j] / dof * (1 - gamma)
        c[j] = sig[j]
        Cs.append(c)
        kc = (oh.T @ (Xc * Xc[:, [j]])) / np.maximum(nu, 1)[:, None]           # class covariances with feature j
        den = np.sqrt(vraw * vraw[:, [j]])
        rw = (Xc.T @ Xc[:, j] / dof) / np.maximum(np.sqrt(raw * raw[j]), 1e-12)   # pooled correlation with feature j
        r = np.where(den > 1e-12, kc / np.maximum(den, 1e-12), rw[None, :])
        R = np.clip((1 - lam)[:, None] * r + lam[:, None] * rw[None, :], -0.999, 0.999)
        R[:, j] = 0
        ri, rj = R[iu], R[ju]
        rb = (ri + rj) / 2
        t = 4 * np.log1p(-rb ** 2) - 2 * np.log1p(-ri ** 2) - 2 * np.log1p(-rj ** 2) - kappa * (1 + rb ** 2) * (w[iu] + w[ju])[:, None]
        Tsum += np.maximum(t, 0)
    return S, D, ties
