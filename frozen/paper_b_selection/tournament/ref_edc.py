#!/usr/bin/env python3
"""Reference implementation in plain numpy of the class-mean part matched to a plain-distance classifier (memo 19,
item A; engine variant "v1_edc"). It is v1 (ref_v1.py) with one change: the class-mean part.

v1 regresses each candidate on the selected features with the correlations multiplied by 0.5 (a Mahalanobis increment
with a shrunk covariance). Here the account of a class pair is the separation that a classifier comparing PLAIN
distances to the two class means obtains on the selected set S:
    D_E(S) = N^2 / Q,   N = sum over s in S of delta_s^2,   Q = delta_S' Sigma_SS delta_S,
with delta the difference of the two class means and Sigma the pooled within-class covariance (not shrunk; ridge on
the diagonal as in v1). Its error is Phi(-sqrt(D_E)/2), as for v1's accounts. The gain of a candidate f is
D_E(S + f) - D_E(S) (it can be negative); the partner term of v1 is added unchanged.
Input: X (n, d) z-scored TRAIN features, y (n,) labels 0..C-1. Output: ordered list of K features, accounts D."""
import numpy as np
from scipy.stats import norm


def ref_select_edc(X, y, K=60, ridge=1e-3, nu0=10.0, kappa=1.0, partner=True):
    n, d = X.shape
    C = int(y.max()) + 1
    oh = np.eye(C)[y]
    nc = oh.sum(0)
    M = oh.T @ X / nc[:, None]
    Xc = X - M[y]
    dof = max(n - C, 1)
    raw = (Xc ** 2).sum(0) / dof
    sig = raw + ridge
    iu, ju = np.triu_indices(C, 1)
    delta = M[iu] - M[ju]                            # (P, d)
    D = np.zeros(len(iu))
    N = np.zeros(len(iu))
    Q = np.zeros(len(iu))
    S = []
    Sig = Xc.T @ Xc / dof                            # pooled within-class covariance (d, d)
    np.fill_diagonal(Sig, sig)
    Tsum = np.zeros((len(iu), d))
    nu = np.maximum(nc - 1, 0)
    vraw = (oh.T @ Xc ** 2) / np.maximum(nu, 1)[:, None]
    lam = nu0 / (nu0 + nu)
    lam[nu < 2] = 1.0
    w = (1 - lam) ** 2 / np.maximum(nu, 1)
    for _ in range(min(K, d)):
        U = delta[:, S] @ Sig[S, :] if S else np.zeros_like(delta)     # delta_S' Sigma_S,f for every pair and feature
        Nn = N[:, None] + delta ** 2
        Qn = Q[:, None] + 2 * delta * U + delta ** 2 * sig[None, :]
        cur = np.where(Q > 0, N ** 2 / np.maximum(Q, 1e-300), 0.0)
        g = np.where(Qn > 0, Nn ** 2 / np.maximum(Qn, 1e-300), 0.0) - cur[:, None]
        if S and partner:
            g = g + Tsum / len(S)
        score = (norm.cdf(-0.5 * np.sqrt(np.maximum(D, 0)))[:, None]
                 - norm.cdf(-0.5 * np.sqrt(np.maximum(D[:, None] + g, 0)))).mean(0)
        score[S] = -np.inf
        score[raw < 1e-10] = -np.inf
        j = int(np.argmax(score))
        D = D + g[:, j]
        Q = Qn[:, j]
        N = Nn[:, j]
        S.append(j)
        if partner:
            kc = (oh.T @ (Xc * Xc[:, [j]])) / np.maximum(nu, 1)[:, None]
            den = np.sqrt(vraw * vraw[:, [j]])
            rw = (Xc.T @ Xc[:, j] / dof) / np.maximum(np.sqrt(raw * raw[j]), 1e-12)
            r = np.where(den > 1e-12, kc / np.maximum(den, 1e-12), rw[None, :])
            R = np.clip((1 - lam)[:, None] * r + lam[:, None] * rw[None, :], -0.999, 0.999)
            R[:, j] = 0
            ri, rj = R[iu], R[ju]
            rb = (ri + rj) / 2
            t = 4 * np.log1p(-rb ** 2) - 2 * np.log1p(-ri ** 2) - 2 * np.log1p(-rj ** 2) - kappa * (1 + rb ** 2) * (w[iu] + w[ju])[:, None]
            Tsum += np.maximum(t, 0)
    return S, D
