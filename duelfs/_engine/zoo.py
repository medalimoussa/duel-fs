#!/usr/bin/env python3
"""Paper B competitors (memo 22, section 5): one entry point, rank(name, X, y, K, ...), for every selector of the
development check and of the held-back run.

X = TRAIN features z-scored with TRAIN statistics (n, d); y = class labels 0..C-1. Every selector returns its features
in order, best first. "Subset" selectors (FCBF, FAST) return their own subset, ordered, which can be shorter than K.

Reused unchanged (the development board's versions):
  fisher, relieff, mrmr (MID), jmi, cmim        scripts/fs_benchmark.py
  trace (SFS on the trace criterion), csfs, soft (Soft-CSFS)   code/fsb.py
  jm_pool (pooled covariance, off-diagonal halved), jm_class (class covariances mixed 50 % with the pooled one,
      analytic shrinkage; memory P x 120 x d, so only for few classes)            tournament (memo 17, section 13)
  duel_f                                        tournament/duel.py (frozen 2026-11-16)
New here, each following its paper (deviations are stated in the function):
  ncfs      neighbourhood component feature selection with the L1 distance (Yang, Wang & Zuo 2012)
  multisurf near-neighbour Relief with an adaptive radius (Urbanowicz et al. 2018)
  hsic      HSIC Lasso (Yamada et al. 2014), block version (Climente-Gonzalez et al. 2019), entry order of the
            positive LARS path
  rf        random-forest impurity importance (Breiman 2001)
  l1lr      multinomial logistic regression with an L1 penalty: order of entry along the path
  fcbf      fast correlation-based filter (Yu & Liu 2004)                         -> subset
  fast      clustering by minimum spanning tree, one feature per cluster (Song, Ni & Wang 2013)   -> subset
  cat       correlation-adjusted t-scores, multi-class (Zuber & Strimmer 2009; Ahdesmaki & Strimmer 2010)
  wdfs, uwdfs   worst-case discriminative selection and its uncorrelated version UWDFS-2 (Liao et al. 2019)
  wrapper   forward selection on the cross-validated L1 1-NN accuracy (the classifier of the paper), see wrapper.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PB = HERE.parent
for p in (PB / "tournament", PB / "rethink", PB / "code", PB.parent / "scripts"):
    if str(p) not in sys.path:
        pass
from . import tourney as T  # noqa: E402

DEV, F64 = T.DEV, T.F64
F32 = torch.float32


def _t(x, dtype=F64):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEV)


def _onehot(y, C, dtype=F64):
    oh = torch.zeros(len(y), C, dtype=dtype, device=DEV)
    oh[torch.arange(len(y), device=DEV), torch.as_tensor(np.asarray(y), device=DEV)] = 1
    return oh


def _top(score, K):
    """Indices of the K largest scores, ties by the lower index."""
    s = np.asarray(score, np.float64)
    s = np.where(np.isfinite(s), s, -np.inf)
    return [int(j) for j in np.lexsort((np.arange(len(s)), -s))[:K]]


def _stratified(y, m, seed):
    """At most m rows, every class kept in proportion (at least 2 rows per class when it has them)."""
    y = np.asarray(y)
    if len(y) <= m:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = max(min(2, len(idx)), int(round(m * len(idx) / len(y))))
        out.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(out))


# ----------------------------------------------------------------------------------------------- WDFS and UWDFS-2
def _wdfs_parts(X, y):
    """Class means, the largest within-class variance of each feature (1 / n_i, as in the paper), the class pairs."""
    Xt = _t(X)
    C = int(np.max(y)) + 1
    oh = _onehot(y, C)
    nc = oh.sum(0)
    M = (oh.T @ Xt) / nc[:, None]
    V = (oh.T @ Xt ** 2) / nc[:, None] - M ** 2
    sw = V.clamp_min(0).max(0).values.clamp_min(1e-12)
    iu, ju = torch.triu_indices(C, C, 1, device=DEV)
    return M, sw, iu, ju


def wdfs(X, y, K, block=4096):
    """WDFS (Liao et al. 2019, eq. 10): min over class pairs of (mu_i - mu_j)^2 over the max within-class variance."""
    M, sw, iu, ju = _wdfs_parts(X, y)
    smin = torch.full((M.shape[1],), float("inf"), dtype=F64, device=DEV)
    for a in range(0, len(iu), block):
        smin = torch.minimum(smin, ((M[iu[a:a + block]] - M[ju[a:a + block]]) ** 2).min(0).values)
    return _top((smin / sw).cpu().numpy(), K)


def uwdfs(X, y, K, block=4096):
    """UWDFS-2 (Liao et al. 2019, Algorithm 2 with the score vectors of eq. 19): after each pick, every score is
    multiplied by 1 - rho, rho = |Pearson correlation| between the candidate's vector of pair scores and the pick's."""
    M, sw, iu, ju = _wdfs_parts(X, y)
    P, d = len(iu), M.shape[1]
    s1 = torch.zeros(d, dtype=F64, device=DEV)                        # sums over the pairs, for the correlations
    s2 = torch.zeros(d, dtype=F64, device=DEV)
    smin = torch.full((d,), float("inf"), dtype=F64, device=DEV)
    for a in range(0, P, block):
        v = (M[iu[a:a + block]] - M[ju[a:a + block]]) ** 2 / sw
        s1 += v.sum(0)
        s2 += (v ** 2).sum(0)
        smin = torch.minimum(smin, v.min(0).values)
    mean = s1 / P
    sd = (s2 / P - mean ** 2).clamp_min(0).sqrt()
    score = smin.clone()
    order = []
    alive = torch.ones(d, dtype=torch.bool, device=DEV)
    for _ in range(min(K, d)):
        j = int(torch.argmax(torch.where(alive, score, torch.full_like(score, -float("inf")))))
        order.append(j)
        alive[j] = False
        cov = torch.zeros(d, dtype=F64, device=DEV)
        for a in range(0, P, block):
            v = (M[iu[a:a + block]] - M[ju[a:a + block]]) ** 2 / sw
            cov += v.T @ v[:, j]
        cov = cov / P - mean * mean[j]
        rho = (cov / (sd * sd[j]).clamp_min(1e-300)).abs().clamp(max=1.0)
        rho[sd < 1e-300] = 0.0
        score = score * (1 - rho)
    return order


# ----------------------------------------------------------------------------------------------------- CAT scores
def cat(X, y, K, eig_max=15000):
    """Multi-class CAT scores (Zuber & Strimmer 2009; Ahdesmaki & Strimmer 2010): shrinkage t-scores of every class
    centroid against the pooled centroid, decorrelated by R^(-1/2), R the shrinkage within-class correlation
    (Schaefer & Strimmer 2005); a feature's score is the sum over the classes of its squared CAT scores (sda.ranking).
    Variances are shrunk towards their median (Opgen-Rhein & Strimmer 2007)."""
    Xt = _t(X)
    n, d = Xt.shape
    C = int(np.max(y)) + 1
    oh = _onehot(y, C)
    nc = oh.sum(0)
    M = (oh.T @ Xt) / nc[:, None]
    mu = (nc[:, None] * M).sum(0) / n
    R0 = Xt - M[torch.as_tensor(np.asarray(y), device=DEV)]                 # within-class residuals
    dof = max(n - C, 1)
    v = (R0 ** 2).sum(0) / dof
    w = R0 ** 2                                                         # variance shrinkage towards the median
    var_v = n / (n - 1) ** 3 * ((w - w.mean(0)) ** 2).sum(0)
    med = v.median()
    lam_v = float((var_v.sum() / ((v - med) ** 2).sum().clamp_min(1e-300)).clamp(0, 1))
    vs = lam_v * med + (1 - lam_v) * v
    sd = vs.clamp_min(1e-12).sqrt()
    Z = R0 / ((R0 ** 2).sum(0) / (n - 1)).clamp_min(1e-12).sqrt()       # standardized residuals: Z'Z / (n-1) = R
    zz = (Z ** 2).sum(0)                                                # (d,) column sums of squares
    rr = (Z ** 2).sum(1)                                                # (n,) row sums of squares
    G = Z @ Z.T if n <= d else Z.T @ Z                                  # same Frobenius norm, the smaller matrix
    sum_w2 = float((rr ** 2).sum() - (Z ** 4).sum())                    # sum over i != j of sum_k w_kij^2
    sum_wbar2 = float(((G ** 2).sum() - (zz ** 2).sum()) / n ** 2)      # sum over i != j of mean_k(w_kij)^2
    var_r = n / (n - 1) ** 3 * (sum_w2 - n * sum_wbar2)
    sum_r2 = n ** 2 * sum_wbar2 / (n - 1) ** 2
    lam = float(np.clip(var_r / max(sum_r2, 1e-300), 0.0, 1.0))
    t = (M - mu) / (sd * torch.sqrt((1.0 / nc - 1.0 / n).clamp_min(1e-12))[:, None])     # (C, d)
    if lam >= 1.0:
        catk = t
    elif d <= eig_max:
        R = (G if n > d else Z.T @ Z) / (n - 1)
        R = (1 - lam) * R + lam * torch.eye(d, dtype=F64, device=DEV)
        ev, U = torch.linalg.eigh(R)
        catk = ((t @ U) * ev.clamp_min(1e-12).rsqrt()) @ U.T
    else:                                                               # p >> n: through the SVD of the n x d matrix
        U, s, Vh = torch.linalg.svd(Z / np.sqrt(n - 1), full_matrices=False)
        coef = ((1 - lam) * s ** 2 + lam).rsqrt() - lam ** -0.5
        catk = ((t @ Vh.T) * coef) @ Vh + lam ** -0.5 * t
    return _top((catk ** 2).sum(0).cpu().numpy(), K)


# ------------------------------------------------------------------------------------------ symmetric uncertainty
def _disc(X, bins=5):
    from . import fs_benchmark as fb
    return fb.discretize(np.asarray(X), bins)


def _entropy_cols(xd, b):
    n, d = xd.shape
    cnt = np.zeros((d, b))
    for v in range(b):
        cnt[:, v] = (xd == v).sum(0)
    p = cnt / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(p * np.log(p), 1)


def _su_with(xd, v, bv, hx, hv=None):
    """Symmetric uncertainty of every column of xd (values < b) with one discrete vector v (values < bv)."""
    n, d = xd.shape
    b = int(xd.max()) + 1
    idx = (np.arange(d)[None, :] * b + xd) * bv + v[:, None]
    cnt = np.bincount(idx.ravel(), minlength=d * b * bv).reshape(d, b * bv) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        hj = -np.nansum(cnt * np.log(cnt), 1)
    if hv is None:
        pv = np.bincount(v, minlength=bv) / n
        hv = float(-np.sum(pv[pv > 0] * np.log(pv[pv > 0])))
    den = hx + hv
    return np.where(den > 0, 2.0 * (hx + hv - hj) / np.where(den > 0, den, 1.0), 0.0)


def fcbf(X, y, K=None, bins=5, delta=0.0):
    """FCBF (Yu & Liu 2004): features ranked by SU with the class (kept when above delta); going down the list, a
    feature f_p removes every later f_q with SU(f_p, f_q) >= SU(f_q, class). Returns the ordered subset (its own
    size). Discretization: 5 equal-frequency bins, as for JMI and CMIM on the board."""
    xd = _disc(X, bins)
    yc = np.asarray(y)
    hx = _entropy_cols(xd, bins)
    su_c = _su_with(xd, yc, int(yc.max()) + 1, hx)
    order = [int(j) for j in np.lexsort((np.arange(len(su_c)), -su_c)) if su_c[j] > delta]
    alive = np.ones(len(order), bool)
    keep = []
    for a in range(len(order)):
        if not alive[a]:
            continue
        p = order[a]
        keep.append(p)
        rest = np.flatnonzero(alive[a + 1:]) + a + 1
        if not len(rest):
            break
        q = np.asarray([order[r] for r in rest])
        su_pq = _su_with(xd[:, q], xd[:, p], bins, hx[q], hx[p])
        alive[rest[su_pq >= su_c[q]]] = False
    return keep if K is None else keep[:K]


def fast(X, y, K=None, bins=5):
    """FAST (Song, Ni & Wang 2013): (1) keep the features whose SU with the class exceeds the value of the
    floor(sqrt(D) log2 D)-th ranked feature; (2) minimum spanning tree (Prim; here scipy) of the complete graph
    weighted by SU(f_i, f_j); (3) remove the tree edges with SU(f_i, f_j) smaller than both SU(f_i, class) and
    SU(f_j, class); (4) one feature per remaining tree: the most relevant. Returns the subset ordered by relevance.
    As published, the tree is a MINIMUM spanning tree on SU, so two near-copies (SU close to 1) are not linked by a tree
    edge and can both be kept (test_zoo checks FCBF, not FAST, for copies). Deviation: 5 equal-frequency bins (as for
    JMI and CMIM on the board) instead of the paper's MDL discretization; lg = log base 2."""
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    xd = _disc(X, bins)
    yc = np.asarray(y)
    D = xd.shape[1]
    hx = _entropy_cols(xd, bins)
    su_c = _su_with(xd, yc, int(yc.max()) + 1, hx)
    m = int(np.floor(np.sqrt(D) * np.log2(max(D, 2))))
    srt = np.lexsort((np.arange(D), -su_c))
    theta = su_c[srt[min(m, D) - 1]]
    rel = np.asarray([j for j in srt if su_c[j] > theta] or [int(srt[0])])
    r = len(rel)
    W = np.zeros((r, r))
    for a in range(r - 1):
        W[a, a + 1:] = _su_with(xd[:, rel[a + 1:]], xd[:, rel[a]], bins, hx[rel[a + 1:]], hx[rel[a]])
    W = np.maximum(W, W.T)
    mst = minimum_spanning_tree(np.triu(W + 1e-12, 1)).toarray()       # +1e-12: an SU of 0 stays an edge
    mst = np.maximum(mst, mst.T)
    a_idx, b_idx = np.nonzero(np.triu(mst, 1))
    keep_edge = ~((W[a_idx, b_idx] < su_c[rel[a_idx]]) & (W[a_idx, b_idx] < su_c[rel[b_idx]]))
    G = np.zeros((r, r))
    G[a_idx[keep_edge], b_idx[keep_edge]] = 1
    ncomp, lab = connected_components(G, directed=False)
    reps = [int(rel[np.flatnonzero(lab == c)[np.argmax(su_c[rel[lab == c]])]]) for c in range(ncomp)]
    reps.sort(key=lambda j: (-su_c[j], j))
    return reps if K is None else reps[:K]


# ------------------------------------------------------------------------------------------------------ MultiSURF
def multisurf(X, y, K, max_targets=2500, seed=0, block=128):
    """MultiSURF (Urbanowicz et al. 2018): for every target row, the near neighbours are the rows closer than the mean
    minus half the standard deviation of its distances to all other rows (Manhattan distance on range-normalized
    features, as Relief's diff). The update is the multi-class ReliefF one, with the near neighbours in place of the k
    nearest: + sum over the other classes c of P(c) / (1 - P(class of the target)) x mean diff to the near misses of
    class c, - mean diff to the near hits. Deviation: at most 2,500 target rows (stratified), every row as neighbour."""
    Xn = np.asarray(X, np.float64)
    rng_ = Xn.max(0) - Xn.min(0)
    rng_[rng_ < 1e-12] = 1.0
    Xt = _t((Xn - Xn.min(0)) / rng_, F32)
    yv = np.asarray(y)
    n, d = Xt.shape
    C = int(yv.max()) + 1
    prior = np.bincount(yv, minlength=C) / n
    tg = _stratified(yv, max_targets, seed)
    ytt = torch.as_tensor(yv, device=DEV)
    W = torch.zeros(d, dtype=F64, device=DEV)
    pri = torch.as_tensor(prior, dtype=F64, device=DEV)
    for a in range(0, len(tg), block):
        ti = torch.as_tensor(tg[a:a + block], device=DEV)
        Dm = torch.cdist(Xt[ti], Xt, p=1).to(F64)                       # (b, n)
        Dm[torch.arange(len(ti), device=DEV), ti] = float("nan")
        mean = torch.nanmean(Dm, 1)
        sd = torch.sqrt(torch.nanmean((Dm - mean[:, None]) ** 2, 1))
        near = (Dm < (mean - sd / 2)[:, None]) & ~torch.isnan(Dm)        # (b, n)
        yi = ytt[ti]
        same = yi[:, None] == ytt[None, :]
        hit = (near & same).to(F64)
        hit = hit / hit.sum(1, keepdim=True).clamp_min(1)
        coef = torch.zeros_like(hit)                                    # miss weights: P(c) / (1 - P(c_i)) / |misses of c|
        for c in range(C):
            m_c = (near & (ytt[None, :] == c) & (yi[:, None] != c)).to(F64)
            cnt = m_c.sum(1, keepdim=True).clamp_min(1)
            coef += m_c / cnt * (pri[c] / (1 - pri[yi]).clamp_min(1e-12))[:, None]
        wgt = (coef - hit).to(F32)                                      # (b, n): + misses, - hits
        for k in range(len(ti)):
            nz = torch.nonzero(wgt[k]).flatten()
            if len(nz):
                W += (wgt[k, nz][:, None] * (Xt[ti[k]][None, :] - Xt[nz]).abs()).sum(0).to(F64)
    return _top((W / len(tg)).cpu().numpy(), K)


# -------------------------------------------------------------------------------------------------- NCFS with L1
def ncfs(X, y, K, lam=None, sigma=1.0, iters=100, lr=0.05, budget=1e9, seed=0, keep=None):
    """NCFS (Yang, Wang & Zuo 2012): weights w maximizing mean_i p_i - lam sum_l w_l^2, p_i = sum_j [y_j = y_i] p_ij,
    p_ij = softmax over j != i of -D_w(i, j) / sigma, D_w(i, j) = sum_l w_l^2 |x_il - x_jl| (the weighted L1 distance).
    Defaults of MATLAB fscnca: lam = 1 / n, sigma = 1, w = 1 at the start. Gradient of the paper (eq. 9), Adam steps.
    Deviation: the rows are a stratified subsample of s rows, s^2 d <= 1e9 but at least 4 rows per class on average
    (all rows when n is small)."""
    yv = np.asarray(y)
    n, d = np.asarray(X).shape
    s = int(min(n, max(50, np.sqrt(budget / max(d, 1)), 4 * (int(yv.max()) + 1))))
    rows = _stratified(yv, s, seed)
    Xs = _t(np.asarray(X)[rows], F32)
    ys = torch.as_tensor(yv[rows], device=DEV)
    m = len(rows)
    lam = 1.0 / n if lam is None else lam
    same = (ys[:, None] == ys[None, :]).to(F32)
    eye = torch.eye(m, dtype=torch.bool, device=DEV)
    iu, ju = torch.triu_indices(m, m, 1, device=DEV)                       # the pairs i < j
    npair = len(iu)
    limit = 2.5e8 if str(DEV).startswith("cuda") else 1.2e9                # numbers kept in memory (1 GB / 4.8 GB)
    pb = max(1, int(5e7 // max(d, 1)))                                      # pairs per block when not kept
    A = None
    if (npair * d <= limit) if keep is None else keep:                      # |x_il - x_jl| of every pair, computed once
        A = torch.empty(npair, d, dtype=F32, device=DEV)
        for a in range(0, npair, pb):
            A[a:a + pb] = (Xs[iu[a:a + pb]] - Xs[ju[a:a + pb]]).abs()
    w = torch.ones(d, dtype=F32, device=DEV)
    opt_m = torch.zeros_like(w)
    opt_v = torch.zeros_like(w)
    b1, b2 = 0.9, 0.999

    def pair_dot(vec_d=None, vec_p=None):
        """A @ vec_d (one value per pair) or A^T @ vec_p (one value per feature), A by blocks when not kept."""
        if A is not None:
            return A @ vec_d if vec_d is not None else A.T @ vec_p
        out = torch.zeros(npair if vec_d is not None else d, dtype=F32, device=DEV)
        for a in range(0, npair, pb):
            blk = (Xs[iu[a:a + pb]] - Xs[ju[a:a + pb]]).abs()
            if vec_d is not None:
                out[a:a + pb] = blk @ vec_d
            else:
                out += blk.T @ vec_p[a:a + pb]
        return out

    for it in range(1, iters + 1):
        w2 = w ** 2
        v = pair_dot(vec_d=w2)
        Dm = torch.zeros(m, m, dtype=F32, device=DEV)
        Dm[iu, ju] = v
        Dm[ju, iu] = v
        p = torch.softmax((-Dm / sigma).masked_fill(eye, float("-inf")), 1)       # (m, m)
        pi = (p * same).sum(1)
        coef = (pi[:, None] * p - same * p) / m                           # p_ij (p_i - y_ij) / m
        g = pair_dot(vec_p=coef[iu, ju] + coef[ju, iu])                   # sum over i != j of coef_ij |x_il - x_jl|
        grad = 2 * w * (g / sigma - lam)                                   # ascent direction of the objective
        opt_m = b1 * opt_m + (1 - b1) * grad
        opt_v = b2 * opt_v + (1 - b2) * grad ** 2
        w = w + lr * (opt_m / (1 - b1 ** it)) / ((opt_v / (1 - b2 ** it)).sqrt() + 1e-8)
    return _top((w ** 2).cpu().numpy(), K)


# ----------------------------------------------------------------------------------------- random forest, L1-LR
def rf(X, y, K, seed=0, n_estimators=500, n_jobs=8):
    """Random-forest impurity importance (Breiman 2001; scikit-learn defaults, 500 trees, sqrt(d) features per split)."""
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=n_estimators, max_features="sqrt", n_jobs=n_jobs, random_state=seed)
    m.fit(np.asarray(X, np.float32), np.asarray(y))
    return _top(m.feature_importances_, K)


def l1lr(X, y, K, n_lambda=50, ratio=1e-3, iters=150, tol=1e-6):
    """Multinomial logistic regression with an L1 penalty on the coefficients (intercepts free), solved by FISTA along
    a decreasing path of 50 penalties from lambda_max (no feature) to lambda_max / 1000, warm starts. A feature enters
    when any of its class coefficients becomes non-zero; the ranking is the order of entry (ties: the larger summed
    |coefficient| at entry). Features that never enter come last, by the gradient at the end of the path."""
    Xt = _t(X)
    yv = np.asarray(y)
    n, d = Xt.shape
    C = int(yv.max()) + 1
    Y = _onehot(yv, C)
    prior = Y.mean(0)
    b0 = torch.log(prior.clamp_min(1e-12))
    B = torch.zeros(d, C, dtype=F64, device=DEV)
    v = torch.randn(d, dtype=F64, device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))
    for _ in range(30):                                                # power iteration: largest singular value of X
        v = Xt.T @ (Xt @ v)
        v = v / v.norm()
    L = float((Xt @ v).norm() ** 2) / n + 1e-12                          # Lipschitz bound of the mean loss
    step = 1.0 / L

    def grad(Bm, c0):
        Pm = torch.softmax(Xt @ Bm + c0, 1)
        Gm = Xt.T @ (Pm - Y) / n
        return Gm, (Pm - Y).mean(0)

    G0, _ = grad(B, b0)
    lmax = float(G0.abs().max())
    entry = np.full(d, np.inf)
    mag = np.zeros(d)
    lambdas = lmax * np.logspace(0, np.log10(ratio), n_lambda)
    c0 = b0.clone()
    for li, lam in enumerate(lambdas):
        Z, zc, tk = B.clone(), c0.clone(), 1.0
        for _ in range(iters):
            Gm, gc = grad(Z, zc)
            Bn = Z - step * Gm
            Bn = torch.sign(Bn) * (Bn.abs() - step * lam).clamp_min(0)
            cn = zc - step * gc
            tn = (1 + np.sqrt(1 + 4 * tk ** 2)) / 2
            Z = Bn + ((tk - 1) / tn) * (Bn - B)
            zc = cn + ((tk - 1) / tn) * (cn - c0)
            diff = float((Bn - B).abs().max())
            B, c0, tk = Bn, cn, tn
            if diff < tol:
                break
        nz = (B.abs().sum(1) > 0).cpu().numpy()
        new = nz & ~np.isfinite(entry)
        entry[new] = li
        mag[new] = B.abs().sum(1).cpu().numpy()[new]
        if np.isfinite(entry).sum() >= K:
            break
    Gm, _ = grad(B, c0)
    rest = Gm.abs().max(1).values.cpu().numpy()
    key = np.where(np.isfinite(entry), entry, n_lambda + 1)
    tie = np.where(np.isfinite(entry), -mag, -rest)
    return [int(j) for j in np.lexsort((np.arange(d), tie, key))[:K]]


# -------------------------------------------------------------------------------------------------- HSIC Lasso
def _block_layout(n, B, M, seed):
    rng = np.random.default_rng(seed)
    nb = n // B
    return [rng.permutation(n)[:nb * B].reshape(nb, B) for _ in range(M)]


def _kernel_vecs(x, layout, kind, sigma=1.0, ny=None):
    """Concatenated, centred, Frobenius-normalized block kernels for the columns of x (n, k) or for labels.
    kind = "gauss": Gaussian kernel of width sigma on z-scored values; "delta": 1 / n_c if same class, else 0."""
    out = []
    for perm in layout:
        nb, B = perm.shape
        H = torch.eye(B, dtype=F32, device=DEV) - 1.0 / B
        if kind == "gauss":
            xb = x[torch.as_tensor(perm, device=DEV)]                       # (nb, B, k)
            Kb = torch.exp(-(xb[:, :, None, :] - xb[:, None, :, :]) ** 2 / (2 * sigma ** 2))   # (nb, B, B, k)
            Kb = torch.einsum("ab,nbck,cd->nadk", H, Kb, H)
            nrm = Kb.pow(2).sum((1, 2), keepdim=True).sqrt().clamp_min(1e-12)
            out.append((Kb / nrm).reshape(nb * B * B, -1))
        else:
            yb = x[torch.as_tensor(perm, device=DEV)]                       # (nb, B) labels
            same = (yb[:, :, None] == yb[:, None, :]).to(F32)
            Kb = same / ny[yb][:, None, :]
            Kb = torch.einsum("ab,nbc,cd->nad", H, Kb, H)
            nrm = Kb.pow(2).sum((1, 2), keepdim=True).sqrt().clamp_min(1e-12)
            out.append((Kb / nrm).reshape(nb * B * B, 1))
    V = torch.cat(out, 0)
    return V / np.sqrt(sum(p.shape[0] for p in layout))


def hsic(X, y, K, B=20, M=3, n_max=2000, seed=0, chunk=128):
    """HSIC Lasso (Yamada et al. 2014) for classification, block version (Climente-Gonzalez et al. 2019, B = 20,
    M = 3): min_{alpha >= 0} 1/2 ||L - sum_k alpha_k K_k||^2 + lambda ||alpha||_1, with centred, normalized Gaussian
    kernels (width 1 on z-scored features) and the normalized delta kernel of the labels; the features are ranked by
    their order of entry along the positive LARS path (as pyHSICLasso's nlars). Deviations: at most 2,000 rows
    (stratified); the kernel columns are computed on the fly, by chunks, when they do not fit in 2 GB."""
    yv = np.asarray(y)
    rows = _stratified(yv, n_max, seed)
    Xs = _t(np.asarray(X)[rows], F32)
    ys = torch.as_tensor(yv[rows], device=DEV)
    n, d = Xs.shape
    layout = _block_layout(n, B, M, seed)
    ny = torch.bincount(ys, minlength=int(yv.max()) + 1).to(F32)
    target = _kernel_vecs(ys, layout, "delta", ny=ny)[:, 0]               # (N,)
    N = target.shape[0]
    cache = N * d * 4 <= 2e9
    Phi = _kernel_vecs(Xs, layout, "gauss") if cache else None

    def cols(idx):
        return Phi[:, idx] if cache else _kernel_vecs(Xs[:, idx], layout, "gauss")

    def phi_t(vec):                                                        # Phi^T vec, by chunks
        if cache:
            return Phi.T @ vec
        return torch.cat([_kernel_vecs(Xs[:, a:a + chunk], layout, "gauss").T @ vec for a in range(0, d, chunk)])

    # positive LARS (Efron et al. 2004, section 3.4): coefficients stay >= 0; a coefficient that would cross 0 leaves
    c = phi_t(target).to(F64)                                              # correlations with the residual
    hsic_y = c.clone()
    active, beta, order = [], torch.zeros(0, dtype=F64, device=DEV), []
    A_cols = torch.zeros(N, 0, dtype=F32, device=DEV)
    j = int(torch.argmax(c))
    if float(c[j]) > 0:
        active, order = [j], [j]
        A_cols = cols([j])
        beta = torch.zeros(1, dtype=F64, device=DEV)
    for _ in range(4 * K):
        if not active or len(order) >= K:
            break
        ia = torch.as_tensor(active, device=DEV)
        Cmax = float(c[ia].max())
        if Cmax <= 1e-12:
            break
        Gm = (A_cols.T @ A_cols).to(F64)
        Gi1 = torch.linalg.solve(Gm + 1e-10 * torch.eye(len(active), dtype=F64, device=DEV),
                                 torch.ones(len(active), dtype=F64, device=DEV))
        AA = float(1.0 / torch.sqrt(Gi1.sum().clamp_min(1e-300)))
        wv = AA * Gi1                                                      # direction of the active coefficients
        u = (A_cols.to(F64) @ wv).to(F32)                                  # equiangular vector
        a = phi_t(u).to(F64)
        den = AA - a
        g = torch.where(den > 1e-12, (Cmax - c) / den, torch.full_like(c, float("inf")))
        g[ia] = float("inf")
        g[g <= 1e-12] = float("inf")
        gamma_in, j_in = float(g.min()), int(torch.argmin(g))
        neg = torch.nonzero(wv < 0).flatten()
        gamma_out, k_out = float("inf"), None
        if len(neg):
            ratios = -beta[neg] / wv[neg]
            k = int(torch.argmin(ratios))
            if float(ratios[k]) > 1e-12:
                gamma_out, k_out = float(ratios[k]), int(neg[k])
        gamma_end = Cmax / AA                                              # all correlations reach 0: end of the path
        gamma = min(gamma_in, gamma_out, gamma_end)
        beta = beta + gamma * wv
        c = c - gamma * a
        if gamma == gamma_end:
            break
        if gamma == gamma_out:                                             # lasso step: the coefficient leaves
            keep = [i for i in range(len(active)) if i != k_out]
            active, beta, A_cols = [active[i] for i in keep], beta[keep], A_cols[:, keep]
            continue
        active.append(j_in)
        if j_in not in order:
            order.append(j_in)
        A_cols = torch.cat([A_cols, cols([j_in])], 1)
        beta = torch.cat([beta, torch.zeros(1, dtype=F64, device=DEV)])
    if len(order) < K:                                                      # complete by HSIC with the labels
        rest = [j for j in _top(hsic_y.cpu().numpy(), d) if j not in set(order)]
        order += rest[:K - len(order)]
    return order[:K]


# -------------------------------------------------------------------------------------------- reused selectors
def _fb(name):
    from . import fs_benchmark as fb
    return lambda X, y, K, **kw: [int(j) for j in fb.select(name, np.asarray(X), np.asarray(y), K)]


def _fsb(name):
    from . import fsb
    fn = {"trace": fsb.select_trace, "csfs": lambda x, y, k: fsb.select_csfs(x, y, k, 0.95), "soft": fsb.select_soft}[name]
    return lambda X, y, K, **kw: [int(j) for j in fn(np.asarray(X), np.asarray(y), K)]


def _jm(variant):
    def run(X, y, K, **kw):
        sp = T.V[variant]
        if sp["score"] == "jmc":
            from . import jm
            sc = jm.JMClass(np.asarray(X), np.asarray(y), sp, K=min(K, np.asarray(X).shape[1]))
        else:
            sc = T.Pair(T.Stats(np.asarray(X), np.asarray(y), ridge=sp["ridge"]), sp)
        return [int(j) for j in T.forward(sc, min(K, np.asarray(X).shape[1]), sp)]
    return run


def _duel_f(X, y, K, **kw):
    from . import duel
    return duel.rank_filter(np.asarray(X), np.asarray(y), K)


SELECTORS = {
    "duel_f": (_duel_f, "rank"),
    "fisher": (_fb("fisher"), "rank"), "relieff": (_fb("relieff"), "rank"), "mrmr": (_fb("mrmr_mid"), "rank"),
    "jmi": (_fb("jmi"), "rank"), "cmim": (_fb("cmim"), "rank"),
    "trace": (_fsb("trace"), "rank"), "csfs": (_fsb("csfs"), "rank"), "soft": (_fsb("soft"), "rank"),
    "jm_pool": (_jm("jm_pool_s50"), "rank"), "jm_class": (_jm("jm_c50_lw"), "rank"),
    "ncfs": (ncfs, "rank"), "multisurf": (multisurf, "rank"), "hsic": (hsic, "rank"), "rf": (rf, "rank"),
    "l1lr": (l1lr, "rank"), "fcbf": (fcbf, "subset"), "fast": (fast, "subset"), "cat": (cat, "rank"),
    "wdfs": (wdfs, "rank"), "uwdfs": (uwdfs, "rank"),
}


def rank(name, X, y, K, seed=0):
    """The ordered features of selector `name` (at most K; a subset selector may return fewer) and the seconds used."""
    fn, _ = SELECTORS[name]
    t0 = time.time()
    kw = {"seed": seed} if name in ("ncfs", "multisurf", "hsic", "rf") else {}
    out = fn(X, y, K, **kw)
    return [int(j) for j in out][:K], time.time() - t0
