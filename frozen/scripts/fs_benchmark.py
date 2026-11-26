#!/usr/bin/env python3
"""Feature-selection benchmark on the postprocessed LMB-LBP descriptors (the Table 5 bundles).

Two validation protocols, as in the paper (the test split is used once, to score the chosen prefix):
  H  : the selector runs on 80% of the training images (stratified, seed 42); the prefix length n* maximizes
       standardized 1-NN accuracy on the remaining 20% (same code path as run_robust_csfs.py).
  CV : the selector runs on all training images; n* maximizes the 1-NN accuracy averaged over 10 repetitions
       of a stratified 3-fold CV inside the training set (same code path as run_selectors_kfold.py).
Test accuracy: standardized 1-NN with the whole training set as gallery (same as evaluate_trace_test_curves.py).

Selectors return an ordering of up to K features, computed on the selection data only:
  random, fisher (ANOVA F), relieff (Kononenko), mrmr_fcq (F / mean|corr|, Zhao et al. 2019),
  mrmr_mid / mrmr_miq (Peng et al. 2005, discretized MI), jmi (Yang & Moody 1999; Brown et al. 2012),
  cmim (Fleuret 2004), extratrees (impurity importance), trace (Trace-SFS), csfs (original CSFS),
  soft (Soft-CSFS, lambda = 0.25 by default).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

import run_robust_csfs as rr
from run_csfs_original import DEFAULT_THRESHOLDS, clustering_trace, long_dependency_clusters
from evaluate_trace_test_curves import one_nn_euclidean, standardize_from_train

ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")
CAP = ROOT / "reports/controlled_accuracy_push"
DATASETS = {"NB": "cap_proxy_newbark_all_joint", "KTH": "cap_proxy_kth_sa_geometry", "TC13": "cap20_proxy_outex10_all_joint",
            "TC31": "cap_proxy_outex31_geometry", "TC32": "cap_proxy_outex32_threshold_only", "PAQ": "cap20_proxy_paquet_all_joint",
            "USP": "cap20_proxy_usptex_all_joint", "TC34": "cap20_proxy_outex34_threshold_only"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data and protocols
def load(name: str, bundle: str | None = None):
    b = Path(bundle) if bundle else CAP / DATASETS[name] / f"{DATASETS[name]}_uniform_u2_powernorm_a0p7"
    z = np.load(b / "descriptors.npz")
    return (np.asarray(z["train_descriptors"], dtype=np.float64), np.asarray(z["train_labels"], dtype=np.int64),
            np.asarray(z["test_descriptors"], dtype=np.float64), np.asarray(z["test_labels"], dtype=np.int64))


def zscore(a: np.ndarray, *others: np.ndarray):
    m, s = a.mean(0), a.std(0)
    s[s < 1e-8] = 1.0
    return [(a - m) / s] + [(o - m) / s for o in others]


def holdout_curve(xf, yf, xv, yv, order):
    """Validation accuracy of every prefix, as run_robust_csfs.py (fit statistics, fit gallery)."""
    out = []
    for k in range(1, len(order) + 1):
        cols = np.asarray(order[:k], dtype=np.int64)
        out.append(float(rr.validation_acc(xf.astype(np.float32), yf, xv.astype(np.float32), yv, list(cols), 256, DEV)))
    return out


def cv_curve(x, y, order, repeats=10, folds=3, seed=42):
    """Mean accuracy over repeated stratified K-fold splits, as run_selectors_kfold.py (global statistics)."""
    splits = []
    for r in range(repeats):
        for tr, va in rr.stratified_kfold_indices(y, folds, seed=seed + r):
            splits.append((torch.as_tensor(tr, device=DEV), torch.as_tensor(va, device=DEV)))
    xt = torch.as_tensor(x, dtype=torch.float32, device=DEV); yt = torch.as_tensor(y, device=DEV)
    dist = torch.zeros(len(y), len(y), dtype=torch.float32, device=DEV)
    out = []
    for f in order:
        col = xt[:, f]
        dist += (col[:, None] - col[None, :]) ** 2
        accs = []
        for tr, va in splits:
            nn = tr[dist[va][:, tr].argmin(dim=1)]
            accs.append(float((yt[nn] == yt[va]).float().mean()))
        out.append(float(np.mean(accs)))
    return out


def test_curve(xtr, ytr, xte, yte, order):
    """Test accuracy of every prefix, as evaluate_trace_test_curves.py."""
    out = []
    for k in range(1, len(order) + 1):
        cols = list(order[:k])
        a, b = standardize_from_train(xtr[:, cols].astype(np.float32), xte[:, cols].astype(np.float32))
        out.append(one_nn_euclidean(a, ytr, b, yte, device=DEV))
    return out


# ----------------------------------------------------------------------------- relevance scores
def anova_f(x, y):
    classes = np.unique(y); n, c = len(y), len(classes); mu = x.mean(0)
    ssb = np.zeros(x.shape[1]); ssw = np.zeros(x.shape[1])
    for k in classes:
        xc = x[y == k]; ssb += len(xc) * (xc.mean(0) - mu) ** 2; ssw += ((xc - xc.mean(0)) ** 2).sum(0)
    return (ssb / max(c - 1, 1)) / np.maximum(ssw / max(n - c, 1), 1e-12)


def relieff_weights(x, y, k=10):
    """ReliefF (Kononenko 1994): Manhattan neighbours in range-normalized space, k hits and k misses per class."""
    rng_ = x.max(0) - x.min(0); rng_[rng_ < 1e-12] = 1.0
    xn = torch.as_tensor(x / rng_, dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(y, device=DEV); n = len(y)
    classes, counts = np.unique(y, return_counts=True); prior = counts / n
    dist = torch.cdist(xn, xn, p=1); dist.fill_diagonal_(float("inf"))
    w = torch.zeros(x.shape[1], dtype=torch.float32, device=DEV)
    for ci, c in enumerate(classes):
        idx_c = torch.as_tensor(np.flatnonzero(y == c), device=DEV)
        kc = int(min(k, len(idx_c) - 1 if len(idx_c) > 1 else 1))
        # hits for anchors of class c
        if len(idx_c) > 1:
            d_hit = dist[idx_c][:, idx_c]
            nb = idx_c[d_hit.topk(kc, dim=1, largest=False).indices]                     # (n_c, kc)
            w -= (xn[idx_c][:, None, :] - xn[nb]).abs().mean(1).sum(0) / n
        # misses in class c for anchors of every other class
        others = torch.as_tensor(np.flatnonzero(y != c), device=DEV)
        km = int(min(k, len(idx_c)))
        nb = idx_c[dist[others][:, idx_c].topk(km, dim=1, largest=False).indices]       # (n_o, km)
        coef = torch.as_tensor(prior[ci] / (1.0 - prior[np.searchsorted(classes, y[others.cpu().numpy()])]),
                               dtype=torch.float32, device=DEV)
        for s in range(0, len(others), 512):
            sl = slice(s, s + 512)
            diff = (xn[others[sl]][:, None, :] - xn[nb[sl]]).abs().mean(1)              # (b, D)
            w += (coef[sl][:, None] * diff).sum(0) / n
    return w.cpu().numpy()


# ----------------------------------------------------------------------------- information-theoretic
def discretize(x, bins):
    r = rankdata(x, axis=0, method="average")                                             # ties stay together
    return np.minimum(((r - 1) * bins / x.shape[0]).astype(np.int64), bins - 1)


def mi_with(xd, v, bins_v):
    """I(f; v) for every feature f of xd (n, D, values < B) and one discrete vector v (n,), values < bins_v."""
    n, d = xd.shape; b = int(xd.max()) + 1
    idx = (np.arange(d)[None, :] * b + xd) * bins_v + v[:, None]
    cnt = np.bincount(idx.ravel(), minlength=d * b * bins_v).reshape(d, b, bins_v).astype(np.float64) / n
    pa = cnt.sum(2, keepdims=True); pb = cnt.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cnt * (np.log(cnt) - np.log(pa) - np.log(pb))
    return np.nansum(t, axis=(1, 2))


def joint_counts(xd, s_col, y, bins, ncls):
    """p(f = a, s = b, y = c) for every feature f: (D, B, B, C)."""
    n, d = xd.shape
    idx = ((np.arange(d)[None, :] * bins + xd) * bins + s_col[:, None]) * ncls + y[:, None]
    return np.bincount(idx.ravel(), minlength=d * bins * bins * ncls).reshape(d, bins, bins, ncls).astype(np.float64) / n


def ent(p, axes):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(p * np.log(p), axis=axes)


# ----------------------------------------------------------------------------- selectors (orderings)
def sel_ranking(scores, k):
    return list(np.argsort(-scores, kind="mergesort")[:k])


def sel_mrmr_fcq(x, y, k):
    f = anova_f(x, y); corr = rr.build_abs_feature_correlation(x.astype(np.float32))
    order = [int(np.argmax(f))]; red = corr[:, order[0]].copy(); avail = np.ones(x.shape[1], bool); avail[order[0]] = False
    for t in range(1, k):
        score = np.where(avail, f / np.maximum(red / t, 1e-6), -np.inf)
        j = int(np.argmax(score)); order.append(j); avail[j] = False; red += corr[:, j]
    return order


def sel_mrmr_mi(x, y, k, mode="MID", bins=10):
    xd = discretize(x, bins); yc = np.unique(y, return_inverse=True)[1]; ncls = yc.max() + 1
    rel = mi_with(xd, yc, ncls)
    order = [int(np.argmax(rel))]; red = np.zeros(x.shape[1]); avail = np.ones(x.shape[1], bool); avail[order[0]] = False
    for t in range(1, k):
        red += mi_with(xd, xd[:, order[-1]], bins)
        m = red / t
        score = rel - m if mode == "MID" else rel / np.maximum(m, 1e-6)
        score = np.where(avail, score, -np.inf)
        j = int(np.argmax(score)); order.append(j); avail[j] = False
    return order


def sel_jmi_cmim(x, y, k, mode="JMI", bins=5):
    xd = discretize(x, bins); yc = np.unique(y, return_inverse=True)[1]; ncls = yc.max() + 1
    rel = mi_with(xd, yc, ncls)
    order = [int(np.argmax(rel))]; avail = np.ones(x.shape[1], bool); avail[order[0]] = False
    acc = np.zeros(x.shape[1]) if mode == "JMI" else np.full(x.shape[1], np.inf)
    for t in range(1, k):
        p = joint_counts(xd, xd[:, order[-1]], yc, bins, ncls)                            # p(a, b, c)
        if mode == "JMI":            # I((f, s); y) = H(f,s) + H(y) - H(f,s,y)
            v = ent(p.sum(3), (1, 2)) + ent(p.sum((1, 2)), (1,)) - ent(p, (1, 2, 3))
            acc += v
        else:                        # I(f; y | s) = H(f,s) + H(s,y) - H(s) - H(f,s,y)
            v = ent(p.sum(3), (1, 2)) + ent(p.sum(1), (1, 2)) - ent(p.sum((1, 3)), (1,)) - ent(p, (1, 2, 3))
            acc = np.minimum(acc, v)
        score = np.where(avail, acc, -np.inf)
        j = int(np.argmax(score)); order.append(j); avail[j] = False
    return order


def trace_stats(x, y):
    _, class_diff, total_scatter, one_dim = rr.compute_class_statistics(x.astype(np.float32), y)
    ts_t, cd_t = rr.prepare_trace_tensors(total_scatter, class_diff, device=DEV)
    return class_diff, total_scatter, one_dim, ts_t, cd_t


def sel_soft(x, y, k, lam=0.25, tau=0.95, budget=2, csfs_clusters=False, csfs_k=1):
    """Soft-CSFS (lam >= 0, leader clusters, budget) / Trace-SFS (lam = 0, budget = 0) / original CSFS."""
    class_diff, total_scatter, one_dim, ts_t, cd_t = trace_stats(x, y)
    abs_corr = rr.build_abs_feature_correlation(x.astype(np.float32))
    d = x.shape[1]; active = np.ones(d, bool); selected = []; counts = {}
    if csfs_clusters:                                         # original CSFS: long-dependency, automatic threshold
        n = x.shape[0]; centered = x - x.mean(axis=1, keepdims=True); total = centered @ centered.T / d
        total += np.eye(n) * 1e-8 * np.trace(total) / n; chol = np.linalg.cholesky(total)
        solve = lambda b: np.linalg.solve(chol.T, np.linalg.solve(chol, b))
        best_t = max(DEFAULT_THRESHOLDS, key=lambda t: clustering_trace(x, long_dependency_clusters(abs_corr, t), solve))
        labels = long_dependency_clusters(abs_corr, best_t)
    else:
        leader = rr.cluster_ids_from_corr(abs_corr, threshold=tau) if budget > 0 else None
    for _ in range(k):
        cand = np.flatnonzero(active)
        if cand.size == 0:
            break
        if not csfs_clusters and budget > 0:
            keep = np.asarray([counts.get(int(leader[c]), 0) < budget for c in cand], bool)
            if keep.any():
                cand = cand[keep]
        scores = rr.trace_scores_for_candidates(selected, cand, total_scatter, class_diff, ts_t, cd_t, one_dim, 256)
        if lam > 0:
            scores = rr.minmax_normalize(scores) - lam * rr.candidate_redundancy(abs_corr, cand, selected)
        if lam == 0 and budget == 0 and not csfs_clusters:     # Trace-SFS: tie rule of run_trace_sfs_plain.py
            j = int(cand[np.isclose(scores, scores.max(), atol=1e-12)].min())
        else:
            j = int(cand[np.lexsort((cand, -scores))[0]])
        selected.append(j)
        if csfs_clusters:                                     # close the cluster after csfs_k picks (k = 1: CSFS)
            counts[int(labels[j])] = counts.get(int(labels[j]), 0) + 1
            active[j] = False
            if counts[int(labels[j])] >= csfs_k:
                active[labels == labels[j]] = False
        else:
            active[j] = False
            if budget > 0:
                counts[int(leader[j])] = counts.get(int(leader[j]), 0) + 1
    return selected



# ----------------------------------------------------------------------------- 1-NN-aligned selectors
def _anchors(y, max_anchors=1500, seed=0):
    n = len(y)
    if n <= max_anchors:
        return np.arange(n)
    rng = np.random.default_rng(seed); out = []
    for c in np.unique(y):                                  # stratified subset of anchors
        idx = np.flatnonzero(y == c); kk = max(1, int(round(len(idx) * max_anchors / n)))
        out.append(rng.choice(idx, size=min(kk, len(idx)), replace=False))
    return np.sort(np.concatenate(out))


def sel_margin(x, y, k, lam=0.0, tau=0.95, budget=0, chunk=None, max_anchors=1500):
    """Margin-SFS: greedily add the feature that maximizes the mean relative 1-NN hypothesis margin
    r_i = (d_miss - d_hit) / (d_miss + d_hit) over the anchors (Euclidean, leave-one-out on the selection data).
    Optional Soft-CSFS-style redundancy penalty (lam) and cluster budget."""
    xt = torch.as_tensor(x, dtype=torch.float32, device=DEV); n, d = xt.shape
    A = torch.as_tensor(_anchors(y, max_anchors), device=DEV); na = len(A)
    yt = torch.as_tensor(y, device=DEV)
    hit = (yt[A][:, None] == yt[None, :]); hit[torch.arange(na, device=DEV), A] = False
    miss = (yt[A][:, None] != yt[None, :])
    big = torch.tensor(float("inf"), device=DEV)
    dist = torch.zeros(na, n, dtype=torch.float32, device=DEV)
    if chunk is None:
        chunk = max(1, int(6e7 // (na * n)))
    abs_corr = rr.build_abs_feature_correlation(x.astype(np.float32)) if (lam > 0 or budget > 0) else None
    leader = rr.cluster_ids_from_corr(abs_corr, threshold=tau) if budget > 0 else None
    active = np.ones(d, bool); selected, counts = [], {}
    for _ in range(k):
        cand = np.flatnonzero(active)
        if budget > 0:
            keep = np.asarray([counts.get(int(leader[c]), 0) < budget for c in cand], bool)
            if keep.any():
                cand = cand[keep]
        scores = np.empty(len(cand))
        for s in range(0, len(cand), chunk):
            cf = torch.as_tensor(cand[s:s + chunk], device=DEV)
            col_a = xt[A][:, cf].T[:, :, None]; col_n = xt[:, cf].T[:, None, :]          # (c, na, 1), (c, 1, n)
            dd = dist[None] + (col_a - col_n) ** 2                                       # (c, na, n)
            dh = torch.where(hit[None], dd, big).amin(2).sqrt(); dm = torch.where(miss[None], dd, big).amin(2).sqrt()
            r = (dm - dh) / (dm + dh + 1e-12)
            scores[s:s + len(cf)] = r.mean(1).cpu().numpy()
        if lam > 0 and selected:
            scores = rr.minmax_normalize(scores) - lam * rr.candidate_redundancy(abs_corr, cand, selected)
        j = int(cand[np.lexsort((cand, -scores))[0]]); selected.append(j); active[j] = False
        dist += (xt[A][:, j][:, None] - xt[:, j][None, :]) ** 2
        if budget > 0:
            counts[int(leader[j])] = counts.get(int(leader[j]), 0) + 1
    return selected


def sel_relief_soft(x, y, k, lam=0.25, tau=0.95, budget=2):
    """Soft-CSFS structure with ReliefF relevance instead of the trace criterion."""
    w = relieff_weights(x, y)
    abs_corr = rr.build_abs_feature_correlation(x.astype(np.float32))
    leader = rr.cluster_ids_from_corr(abs_corr, threshold=tau)
    active = np.ones(x.shape[1], bool); selected, counts = [], {}
    for _ in range(k):
        cand = np.flatnonzero(active)
        keep = np.asarray([counts.get(int(leader[c]), 0) < budget for c in cand], bool)
        if keep.any():
            cand = cand[keep]
        score = rr.minmax_normalize(w[cand]) - lam * rr.candidate_redundancy(abs_corr, cand, selected)
        j = int(cand[np.lexsort((cand, -score))[0]]); selected.append(j); active[j] = False
        counts[int(leader[j])] = counts.get(int(leader[j]), 0) + 1
    return selected


def ncfs_weights(x, y, lam=1e-3, iters=300, lr=0.05, max_anchors=1500, seed=0):
    """NCA feature weighting (Yang et al. 2012) with weighted squared Euclidean distance and L1 penalty:
    maximize mean_i sum_j p_ij [y_i = y_j] - lam * sum_k w_k, w = v^2, p_ij = softmax_j(-d_w(i, j))."""
    torch.manual_seed(seed)
    xt = torch.as_tensor(x, dtype=torch.float32, device=DEV); n, d = xt.shape
    yt = torch.as_tensor(y, device=DEV); A = torch.as_tensor(_anchors(y, max_anchors), device=DEV)
    same = (yt[A][:, None] == yt[None, :]).float(); eye = torch.zeros(len(A), n, device=DEV, dtype=torch.bool)
    eye[torch.arange(len(A), device=DEV), A] = True
    v = torch.full((d,), (1.0 / d) ** 0.5, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([v], lr=lr)
    x2 = xt ** 2
    for _ in range(iters):
        w = v ** 2
        dist = (x2[A] @ w)[:, None] + (x2 @ w)[None, :] - 2 * (xt[A] * w) @ xt.T
        logits = (-dist).masked_fill(eye, float("-inf"))
        p = torch.softmax(logits, dim=1)
        obj = (p * same).sum(1).mean() - lam * w.sum()
        opt.zero_grad(); (-obj).backward(); opt.step()
    return (v.detach() ** 2).cpu().numpy()

def select(method, x, y, k):
    if method == "random":
        return list(np.random.default_rng(0).permutation(x.shape[1])[:k])
    if method == "fisher":
        return sel_ranking(anova_f(x, y), k)
    if method == "relieff":
        return sel_ranking(relieff_weights(x, y), k)
    if method == "mrmr_fcq":
        return sel_mrmr_fcq(x, y, k)
    if method in ("mrmr_mid", "mrmr_miq"):
        return sel_mrmr_mi(x, y, k, mode="MID" if method == "mrmr_mid" else "MIQ")
    if method in ("jmi", "cmim"):
        return sel_jmi_cmim(x, y, k, mode=method.upper())
    if method == "extratrees":
        from sklearn.ensemble import ExtraTreesClassifier
        et = ExtraTreesClassifier(n_estimators=500, max_features="sqrt", n_jobs=8, random_state=0).fit(x, y)
        return sel_ranking(et.feature_importances_, k)
    if method == "trace":
        return sel_soft(x, y, k, lam=0.0, budget=0)
    if method == "csfs":
        return sel_soft(x, y, k, lam=0.0, csfs_clusters=True)
    if method.startswith("csfs_k"):                           # k-CSFS: up to k bins per long-dependency cluster
        return sel_soft(x, y, k, lam=0.0, csfs_clusters=True, csfs_k=int(method[6:]))
    if method.startswith("soft"):                              # soft or soft_l<lambda>
        lam = float(method.split("_l")[1]) if "_l" in method else 0.25
        return sel_soft(x, y, k, lam=lam)
    if method.startswith("margin"):                            # margin, margin_l<lambda>, margin_soft
        if method == "margin_soft":
            return sel_margin(x, y, k, lam=0.25, budget=2)
        lam = float(method.split("_l")[1]) if "_l" in method else 0.0
        return sel_margin(x, y, k, lam=lam)
    if method == "relief_soft":
        return sel_relief_soft(x, y, k)
    if method == "ncfs":
        return sel_ranking(ncfs_weights(x, y), k)
    raise ValueError(method)


# ----------------------------------------------------------------------------- driver
def run_one(dataset, protocol, method, k, out_dir: Path, bundle=None):
    out = out_dir / f"{dataset}_{protocol}_{method}.json"
    if out.exists():
        return json.loads(out.read_text())
    xtr, ytr, xte, yte = load(dataset, bundle)
    t0 = time.time()
    if protocol == "H":
        fit, val = rr.stratified_holdout_indices(ytr, val_fraction=0.2, seed=42)
        xf, xv = zscore(xtr[fit], xtr[val])
        order = [int(i) for i in select(method, xf, ytr[fit], k)]
        t_sel = time.time() - t0
        vc = holdout_curve(xf, ytr[fit], xv, ytr[val], order)
    else:
        (xs,) = zscore(xtr)
        order = [int(i) for i in select(method, xs, ytr, k)]
        t_sel = time.time() - t0
        vc = cv_curve(xs, ytr, order)
    tc = test_curve(xtr, ytr, xte, yte, order)
    n = int(np.argmax(vc)) + 1
    res = {"dataset": dataset, "protocol": protocol, "method": method, "order": order, "val_curve": vc, "test_curve": tc,
           "n_star": n, "val_at_n": 100 * vc[n - 1], "test_at_n": tc[n - 1], "best_test": max(tc),
           "best_test_n": int(np.argmax(tc)) + 1, "select_time_s": t_sel}
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--protocols", nargs="+", default=["H", "CV"])
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--out", default=str(ROOT / "reports/fs_benchmark"))
    args = ap.parse_args()
    for d in args.datasets:
        for p in args.protocols:
            for m in args.methods:
                r = run_one(d, p, m, args.k, Path(args.out))
                print(f"{d:5s} {p:2s} {m:10s} n*={r['n_star']:3d} val={r['val_at_n']:6.2f} test={r['test_at_n']:6.2f} "
                      f"(hindsight {r['best_test']:6.2f}@{r['best_test_n']}) sel {r['select_time_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
