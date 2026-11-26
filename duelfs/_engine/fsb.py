#!/usr/bin/env python3
"""Paper B, G0: the selection core rewritten with the bugs of 01_method_audit.md §3 fixed.

Every selector returns an ordering of up to k features computed ONLY from the rows passed in. Callers pass inner-training
rows, z-scored with the statistics of those rows; nothing here sees validation or test data.

  trace   greedy forward selection with J(S) = tr(T_S^-1 B_S) (Pillai's trace = Generalized Fisher Score). T and B are
          class-balanced around the global mean, with a 1e-9 ridge, as in the pilot code (feature_selection_common.py).
          The gain of f given S is (1/C) sum_c r_cf^2 / s_f (residual class-mean differences r, residual variance s), kept
          exact by a sweep (incremental Cholesky) update: O(N D + D t + C D) per step, no D x D matrix. The pilot code solved
          a (t+1) x (t+1) system per candidate; the two agree to rounding (test_fsb.py).
  csfs    original CSFS: connected components of |rho| >= tau, one feature per component. tau is fixed in advance: the
          published automatic rule always returns the top of its grid (01 §1).
  soft    Soft-CSFS: minmax_C(gain) - lam * max_{g in S} |rho(f, g)|, leader clusters at tau, at most `budget` per cluster.
  sf      S(f) = Soft-CSFS score - eta * D(f), with D in [0, 1] a ranked nuisance sensitivity; eta = 0 is Soft-CSFS.

Fixes against the pilot code:
  1. |rho| is the Pearson correlation. The pilot divided population-normalized products by N - 1, so |rho| was x N/(N-1).
  2. The cluster budget is a cap: when no remaining candidate is under budget, selection stops. The pilot made every
     candidate eligible again (never triggered at k <= 100).
  6. Declared D = rank of the max over the declared alteration kinds of the mean |z(altered) - z(clean)|, which is what
     the pilot ran (its docstring said mean). Measured D is class-conditional, so it uses the training labels by design.
  7. One budget k for every selector and protocol (the pilot used 50 or 100 depending on the dataset).
Kept for parity, as method definitions (01 §3 items 4-5): the 1e-9 ridge, so near-copies can still win, and the min-max
normalization over the current candidates, so lam's effective weight drifts. The principled replacements (shrinkage,
derived weights) are method work, not G0.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

RIDGE = 1e-9
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- scaling and correlation
def zfit(x):
    m, s = x.mean(0), x.std(0)
    s = np.where(s < 1e-8, 1.0, s)
    return m, s


def zapply(x, ms):
    return (x - ms[0]) / ms[1]


def abs_corr(x):
    """|Pearson correlation| between the columns of x, as float32 (D x D). Constant columns: 0 off the diagonal."""
    xt = torch.as_tensor(np.asarray(x, np.float64), device=DEV)
    xt = xt - xt.mean(0)
    sd = xt.pow(2).mean(0).sqrt()
    ok = sd > 1e-12
    xt[:, ok] = xt[:, ok] / sd[ok]
    xt[:, ~ok] = 0.0
    c = (xt.T @ xt / xt.shape[0]).abs().clamp_(max=1.0)
    c.fill_diagonal_(1.0)
    out = c.to(torch.float32).cpu().numpy()
    del xt, c
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return out


def leader_clusters(absc, tau):
    """Leader clusters, visiting features in index order: an unassigned feature takes every unassigned |rho| >= tau."""
    d = absc.shape[0]
    lab = np.full(d, -1, np.int64)
    k = 0
    for f in range(d):
        if lab[f] >= 0:
            continue
        members = np.flatnonzero((absc[f] >= tau) & (lab < 0))
        lab[members if members.size else np.array([f])] = k
        k += 1
    return lab


def components(absc, tau):
    """Connected components of the graph |rho| >= tau (CSFS clusters)."""
    adj = absc >= tau
    np.fill_diagonal(adj, False)
    return connected_components(csr_matrix(adj), directed=False)[1].astype(np.int64)


# ----------------------------------------------------------------------------- exact greedy Pillai (sweep)
class TraceSweep:
    """Gains J(S + f) - J(S) for every f, updated exactly when a feature is added to S."""

    def __init__(self, x, y, ridge=RIDGE):
        x = np.asarray(x, np.float64)
        _, yi = np.unique(y, return_inverse=True)
        c = int(yi.max()) + 1
        nc = np.bincount(yi)
        self.xc = x - x.mean(0)
        means = np.stack([x[yi == k].mean(0) for k in range(c)])
        self.r = means - x.mean(0)                                  # (C, D) class-mean differences
        self.w = 1.0 / (c * nc[yi])                                 # T = sum_i w_i xc_i xc_i^T
        self.s = (self.w[:, None] * self.xc ** 2).sum(0) + ridge    # diag(T) + ridge
        self.ridge = ridge
        self.u = []                                                 # normalized residual cross-covariances
        self.selected = []

    def gains(self):
        g = (self.r ** 2).mean(0) / np.maximum(self.s, 1e-300)
        g[self.selected] = -np.inf
        return g

    def add(self, j):
        a = self.xc.T @ (self.w * self.xc[:, j])                    # column j of T
        a[j] += self.ridge
        for u in self.u:
            a -= u * u[j]
        sj = self.s[j]
        self.r -= np.outer(self.r[:, j], a / sj)
        self.s -= a ** 2 / sj
        self.u.append(a / np.sqrt(sj))
        self.selected.append(int(j))


def _argmax_low(scores, cand):
    """Highest score, ties to the lowest index."""
    return int(cand[np.lexsort((cand, -scores))[0]])


def select_trace(x, y, k):
    """Trace-SFS. Tie rule of the pilot (run_trace_sfs_plain.py): np.isclose to the max, then the lowest index."""
    sw = TraceSweep(x, y)
    for _ in range(min(k, x.shape[1])):
        g = sw.gains()
        ok = np.isfinite(g)
        cand = np.flatnonzero(ok)
        j = int(cand[np.isclose(g[cand], g[cand].max(), atol=1e-12)].min())
        sw.add(j)
    return sw.selected


def select_csfs(x, y, k, tau=0.95, absc=None):
    absc = abs_corr(x) if absc is None else absc
    lab = components(absc, tau)
    sw = TraceSweep(x, y)
    active = np.ones(x.shape[1], bool)
    for _ in range(k):
        cand = np.flatnonzero(active)
        if cand.size == 0:
            break
        j = _argmax_low(sw.gains()[cand], cand)
        sw.add(j)
        active[lab == lab[j]] = False
    return sw.selected


def minmax(v):
    lo, hi = float(v.min()), float(v.max())
    return np.zeros_like(v) if hi <= lo + 1e-12 else (v - lo) / (hi - lo)


def select_soft(x, y, k, lam=0.25, tau=0.95, budget=2, dn=None, eta=0.0, absc=None, lab=None):
    """Soft-CSFS (dn None or eta 0) or S(f) (eta > 0, dn = ranked nuisance sensitivity in [0, 1])."""
    absc = abs_corr(x) if absc is None else absc
    lab = leader_clusters(absc, tau) if lab is None else lab
    sw = TraceSweep(x, y)
    d = x.shape[1]
    red = np.zeros(d)
    count = np.zeros(int(lab.max()) + 1, np.int64)
    taken = np.zeros(d, bool)
    for _ in range(k):
        cand = np.flatnonzero(~taken & (count[lab] < budget))
        if cand.size == 0:                                          # fix 2: the budget is a cap
            break
        s = minmax(sw.gains()[cand]) - lam * red[cand]
        if eta > 0:
            s = s - eta * dn[cand]
        j = _argmax_low(s, cand)
        sw.add(j)
        taken[j] = True
        count[lab[j]] += 1
        red = np.maximum(red, absc[:, j])
    return sw.selected


# ----------------------------------------------------------------------------- nuisance sensitivity D
def rank01(v):
    return np.argsort(np.argsort(v, kind="stable"), kind="stable") / max(len(v) - 1, 1)


def declared_D(xz, xz_alt):
    """Rank of max over the declared kinds of mean |z(altered) - z(clean)| (rows aligned with xz)."""
    return rank01(np.max([np.abs(a - xz).mean(0) for a in xz_alt], 0))


def measured_D(xz, y, g):
    """Rank of the between-group variance of the class means over the mean within-(class, group) variance.
    Only classes present in at least two groups count; cells with fewer than 2 rows are skipped."""
    num, den, used = np.zeros(xz.shape[1]), np.zeros(xz.shape[1]), 0
    for c in np.unique(y):
        cells = [xz[(y == c) & (g == s)] for s in np.unique(g[y == c])]
        cells = [a for a in cells if len(a) >= 2]
        if len(cells) < 2:
            continue
        num += np.var(np.stack([a.mean(0) for a in cells]), 0)
        den += np.mean([a.var(0) for a in cells], 0)
        used += 1
    if used == 0:
        raise ValueError("measured_D needs a class present in at least two groups")
    return rank01((num / used) / (den / used + 1e-12))


# ----------------------------------------------------------------------------- readout curves
def nn_curve(xg, yg, queries, yq, order):
    """Mean over query sets of the 1-NN accuracy (%) of every prefix; gallery xg (already standardized)."""
    G = torch.as_tensor(xg[:, order], dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(yg, device=DEV)
    yq_t = torch.as_tensor(yq, device=DEV)
    out = np.zeros(len(order))
    for q in queries:
        Q = torch.as_tensor(q[:, order], dtype=torch.float32, device=DEV)
        dist = torch.zeros(len(q), len(xg), dtype=torch.float32, device=DEV)
        for j in range(len(order)):
            dist += (Q[:, j][:, None] - G[:, j][None, :]) ** 2
            out[j] += float((Y[dist.argmin(1)] == yq_t).float().mean())
    return 100 * out / len(queries)


def nn_preds(xg, yg, xq, order):
    """1-NN predictions of every prefix (n = 1..len(order)) for one query set: array (len(order), len(xq))."""
    G = torch.as_tensor(xg[:, order], dtype=torch.float32, device=DEV)
    Q = torch.as_tensor(xq[:, order], dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(yg, device=DEV)
    dist = torch.zeros(len(xq), len(xg), dtype=torch.float32, device=DEV)
    out = []
    for j in range(len(order)):
        dist += (Q[:, j][:, None] - G[:, j][None, :]) ** 2
        out.append(Y[dist.argmin(1)].cpu().numpy())
    return np.stack(out)


def lda_fit_predict(xg, yg, xq_list, cols):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xg[:, cols])
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(xg[:, cols]), yg)
    return [m.predict(sc.transform(q[:, cols])) for q in xq_list]


def lda_curve(xg, yg, queries, yq, order):
    out = np.zeros(len(order))
    for j in range(len(order)):
        out[j] = np.mean([np.mean(p == yq) for p in lda_fit_predict(xg, yg, queries, list(order[:j + 1]))])
    return 100 * out


def lda_preds(xg, yg, xq, order):
    return np.stack([lda_fit_predict(xg, yg, [xq], list(order[:j + 1]))[0] for j in range(len(order))])


# ----------------------------------------------------------------------------- LDA on all features (sample space)
def ledoit_wolf_dual(z):
    """sklearn.covariance.ledoit_wolf_shrinkage on centered z (n, p), its p x p sums rewritten in sample space.
    Copied from scripts/v15_classical_lda.py (Paper A), where it was checked against scikit-learn."""
    n, p = z.shape; g = z @ z.T; sq = np.diag(g)
    tr = sq.sum() / n; mu = tr / p
    delta_ = (g ** 2).sum() / n ** 2
    beta = ((sq ** 2).sum() / n - delta_) / (p * n)
    delta = (delta_ - 2 * mu * tr + p * mu ** 2) / p
    beta = min(beta, delta)
    return (0.0 if beta == 0 else beta / delta), mu


def lda_predict_full(xtr, ytr, xte):
    """StandardScaler + LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), solved with the Woodbury identity.
    Copied from scripts/v15_classical_lda.py (Paper A: identical predictions to scikit-learn on real descriptors)."""
    from scipy.linalg import cho_factor, cho_solve
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(xtr.astype(np.float64)); a = sc.transform(xtr.astype(np.float64)); b = sc.transform(xte.astype(np.float64))
    classes, counts = np.unique(ytr, return_counts=True); priors = counts / len(ytr)
    means = np.stack([a[ytr == c].mean(0) for c in classes])
    diag = np.zeros(a.shape[1]); rows = []
    for c, pr, ng, m in zip(classes, priors, counts, means):
        h = a[ytr == c] - m
        scale = StandardScaler().fit(a[ytr == c]).scale_
        alpha, mu = ledoit_wolf_dual(h / scale)
        diag += pr * alpha * mu * scale ** 2
        rows.append(np.sqrt(pr * (1 - alpha) / ng) * h)
    u = np.vstack(rows); ud = u / diag; md = means / diag
    k = ud @ u.T; k[np.diag_indices_from(k)] += 1
    coef = md - (ud.T @ cho_solve(cho_factor(k), u @ md.T)).T
    intercept = -0.5 * (means * coef).sum(1) + np.log(priors)
    return classes[(b @ coef.T + intercept).argmax(1)]


def nn_predict_full(xtr, ytr, xte, chunk=512):
    """Standardized (training statistics) Euclidean 1-NN on all features."""
    ms = zfit(xtr)
    g = torch.as_tensor(zapply(xtr, ms), dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(ytr, device=DEV); out = []
    for s in range(0, len(xte), chunk):
        q = torch.as_tensor(zapply(xte[s:s + chunk], ms), dtype=torch.float32, device=DEV)
        out.append(yt[torch.cdist(q, g).argmin(1)].cpu().numpy())
    return np.concatenate(out)
