#!/usr/bin/env python3
"""Original CSFS (Alimoussa et al., VISAPP 2021; thesis Sect. 3.5 / J. Imaging 2022), test-blind.

Faithful to the published algorithm:
  1. Long-dependency clustering: features are linked when |rho| >= t, and features that are
     directly or indirectly linked (connected components) form one cluster. The threshold t is
     chosen automatically among the candidate values by maximizing the clustering trace
     Tr(G_t) = trace((W_t + B_t)^-1 B_t), computed with the features as data points
     (thesis Eqs. 3.8-3.13).
  2. Clustering-based sequential forward selection: at each step the feature that maximizes the
     class-separability trace Tr(S u {f}) = trace((M_W + M_B)^-1 M_B) is selected, and every
     feature of its cluster is removed from the candidates (one feature per cluster).
  3. Dimension: the prefix length is chosen by 1-NN accuracy on a validation subset carved from
     the training partition (here the same stratified holdout as the other selectors of the paper;
     the thesis uses repeated K-fold). The test split is never used.

Outputs a progress.json compatible with scripts/evaluate_trace_test_curves.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import run_robust_csfs as rr

DEFAULT_THRESHOLDS = [0.75, 0.80, 0.85, 0.90, 0.95]


def long_dependency_clusters(abs_corr: np.ndarray, threshold: float) -> np.ndarray:
    """Connected components of the graph |rho| >= threshold (direct or chained dependency)."""
    adj = abs_corr >= threshold
    np.fill_diagonal(adj, False)
    _, labels = connected_components(csr_matrix(adj), directed=False)
    return labels.astype(np.int64)


def clustering_trace(x: np.ndarray, labels: np.ndarray, t_inv_solve) -> float:
    """Tr(G) = trace((W+B)^-1 B) with the D features as points in R^N (thesis Eq. 3.8).

    W + B equals the total scatter T of the features around their mean vector, so
    Tr(G) = (1/D) sum_a |G_a| (mu_a - mu)^T T^-1 (mu_a - mu).
    """
    n, d = x.shape
    mu = x.mean(axis=1)                                    # (N,) mean over all features
    k = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=k).astype(np.float64)
    sums = np.zeros((n, k), dtype=np.float64)
    np.add.at(sums.T, labels, x.T)                         # per-cluster sums of feature columns
    means = sums / sizes[None, :]
    diff = means - mu[:, None]                             # (N, k)
    y = t_inv_solve(diff)                                  # T^-1 diff
    return float((sizes * np.einsum("nk,nk->k", diff, y)).sum() / d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--result-root", required=True)
    ap.add_argument("--max-features", type=int, default=100)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--thresholds", type=float, nargs="*", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trace-batch-size", type=int, default=256)
    ap.add_argument("--one-nn-chunk", type=int, default=256)
    args = ap.parse_args()

    bundle_dir = Path(args.bundle)
    metadata, _, x_fit, y_fit, _, x_val, y_val, use_std = rr.load_selection_bundle(
        bundle_dir, "auto", val_fraction=args.val_fraction, split_seed=args.split_seed)
    x_fit = np.asarray(x_fit, dtype=np.float64)

    # ---- step 1: long-dependency clustering with automatic threshold ----------------------
    abs_corr = rr.build_abs_feature_correlation(x_fit.astype(np.float32))
    n, d = x_fit.shape
    centered = x_fit - x_fit.mean(axis=1, keepdims=True)
    total = centered @ centered.T / d
    total += np.eye(n) * 1e-8 * np.trace(total) / n
    chol = np.linalg.cholesky(total)
    t_inv_solve = lambda b: np.linalg.solve(chol.T, np.linalg.solve(chol, b))
    scan = []
    for t in args.thresholds:
        labels = long_dependency_clusters(abs_corr, t)
        scan.append({"threshold": float(t), "num_clusters": int(labels.max()) + 1,
                     "largest_cluster": int(np.bincount(labels).max()),
                     "trace": clustering_trace(x_fit, labels, t_inv_solve)})
    best = max(scan, key=lambda s: s["trace"])
    labels = long_dependency_clusters(abs_corr, best["threshold"])
    print(f"threshold scan: {[(s['threshold'], s['num_clusters'], round(s['trace'], 3)) for s in scan]} -> t={best['threshold']}")

    # ---- step 2: clustering-based SFS, one feature per cluster --------------------------------
    _, class_diff, total_scatter, one_dim_trace = rr.compute_class_statistics(x_fit.astype(np.float32), y_fit)
    ts_t, cd_t = rr.prepare_trace_tensors(total_scatter, class_diff, device=args.device)
    active = np.ones(d, dtype=bool)
    selected, step_trace, step_acc, step_times = [], [], [], []
    for _ in range(args.max_features):
        t0 = time.time()
        cand = np.flatnonzero(active)
        if cand.size == 0:
            break
        scores = rr.trace_scores_for_candidates(selected, cand, total_scatter, class_diff, ts_t, cd_t,
                                                one_dim_trace, args.trace_batch_size)
        pick = int(cand[np.lexsort((cand, -scores))[0]])
        selected.append(pick)
        step_trace.append(float(scores[np.searchsorted(cand, pick)]))
        active[labels == labels[pick]] = False                     # remove the whole cluster
        step_acc.append(float(rr.validation_acc(x_fit.astype(np.float32), y_fit, x_val, y_val, selected,
                                                args.one_nn_chunk, args.device)))
        step_times.append(time.time() - t0)

    out_dir = Path(args.result_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_idx = int(np.argmax(step_acc))
    payload = {
        "method": "csfs_original_test_blind",
        "bundle_dir": str(bundle_dir),
        "dataset": metadata.get("dataset", "unknown"),
        "metadata": metadata,
        "validation_protocol": "stratified_holdout",
        "val_fraction": args.val_fraction, "split_seed": args.split_seed,
        "use_standardize_for_selection": bool(use_std),
        "threshold_scan": scan, "chosen_threshold": best["threshold"],
        "num_clusters": int(labels.max()) + 1,
        "selected_features": selected, "step_trace": step_trace, "step_accuracies": step_acc,
        "step_times_sec": step_times, "best_accuracy": step_acc[best_idx], "best_n": best_idx + 1,
        "completed_steps": len(selected), "max_features": args.max_features,
    }
    (out_dir / "progress.json").write_text(json.dumps(payload, indent=1))
    print(f"selected {len(selected)} features; best validation {100*step_acc[best_idx]:.2f}% at n={best_idx+1}")


if __name__ == "__main__":
    main()
