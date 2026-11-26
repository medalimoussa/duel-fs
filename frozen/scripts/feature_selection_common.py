#!/usr/bin/env python3
"""
Shared utilities for post-hoc feature-selection experiments on saved bundles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


@dataclass
class ClusterScanResult:
    threshold: float
    clusters: list[np.ndarray]
    representatives: list[int]
    trace_score: float


def resolve_bundle(bundle: str | Path) -> Path:
    path = Path(bundle)
    if path.is_file():
        path = path.parent
    if not (path / "descriptors.npz").exists():
        raise FileNotFoundError(f"Missing descriptors.npz in {path}")
    if not (path / "metadata.json").exists():
        raise FileNotFoundError(f"Missing metadata.json in {path}")
    return path


def load_bundle(bundle_dir: Path):
    with open(bundle_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    data = np.load(bundle_dir / "descriptors.npz")
    x_train = np.asarray(data["train_descriptors"], dtype=np.float32)
    y_train = np.asarray(data["train_labels"], dtype=np.int64)
    x_test = np.asarray(data["test_descriptors"], dtype=np.float32)
    y_test = np.asarray(data["test_labels"], dtype=np.int64)
    return metadata, x_train, y_train, x_test, y_test


def stratified_holdout_indices(
    y: np.ndarray,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < float(val_fraction) < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    rng = np.random.default_rng(seed)
    train_idx_parts: list[np.ndarray] = []
    val_idx_parts: list[np.ndarray] = []

    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls).astype(np.int64, copy=False)
        if cls_idx.size == 0:
            continue
        cls_idx = cls_idx.copy()
        rng.shuffle(cls_idx)

        if cls_idx.size == 1:
            train_idx_parts.append(cls_idx)
            continue

        n_val = int(round(cls_idx.size * float(val_fraction)))
        n_val = max(1, min(cls_idx.size - 1, n_val))
        val_idx_parts.append(cls_idx[:n_val])
        train_idx_parts.append(cls_idx[n_val:])

    if not train_idx_parts or not val_idx_parts:
        raise ValueError("Could not build a non-empty stratified holdout split")

    train_idx = np.sort(np.concatenate(train_idx_parts))
    val_idx = np.sort(np.concatenate(val_idx_parts))
    return train_idx, val_idx


def output_dir_for_bundle(bundle_dir: Path, result_root: Path) -> Path:
    bundle_dir = bundle_dir.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    saved_root = (repo_root / "saved_descriptors").resolve()

    try:
        rel = bundle_dir.relative_to(saved_root)
    except ValueError:
        # Fallback for bundles outside the default saved_descriptors tree.
        rel = Path(bundle_dir.name)
    return result_root / rel


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def one_nn_accuracy(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    chunk_size: int = 256,
    device: str = "cpu",
) -> float:
    if device == "cuda":
        train_x_t = torch.as_tensor(train_x, dtype=torch.float32, device=device)
        test_x_t = torch.as_tensor(test_x, dtype=torch.float32, device=device)
        train_y_t = torch.as_tensor(train_y, device=device)
        test_y_t = torch.as_tensor(test_y, device=device)

        train_sq = (train_x_t * train_x_t).sum(dim=1)
        train_t = train_x_t.transpose(0, 1).contiguous()
        total = int(test_y_t.shape[0])
        correct = 0

        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            batch = test_x_t[start:end]
            batch_sq = (batch * batch).sum(dim=1, keepdim=True)
            dists = batch_sq + train_sq.unsqueeze(0) - 2.0 * (batch @ train_t)
            nn_idx = dists.argmin(dim=1)
            correct += int((train_y_t[nn_idx] == test_y_t[start:end]).sum().item())

        return correct / max(total, 1)

    train_x64 = train_x.astype(np.float64, copy=False)
    test_x64 = test_x.astype(np.float64, copy=False)
    train_sq = np.sum(train_x64 * train_x64, axis=1, dtype=np.float64)
    correct = 0
    total = len(test_y)
    max_label = int(train_y.max()) if len(train_y) else 0

    for start in range(0, len(test_x64), chunk_size):
        end = min(start + chunk_size, len(test_x64))
        batch = test_x64[start:end]
        batch_sq = np.sum(batch * batch, axis=1, dtype=np.float64)
        dists = batch_sq[:, None] + train_sq[None, :] - 2.0 * batch @ train_x64.T
        min_dists = dists.min(axis=1, keepdims=True)
        tie_mask = np.isclose(dists, min_dists, atol=1e-12, rtol=1e-9)
        tied_labels = np.where(tie_mask, train_y[None, :], max_label + 1)
        preds = tied_labels.min(axis=1)
        correct += int((preds == test_y[start:end]).sum())

    return correct / max(total, 1)


def compute_class_statistics(x_train: np.ndarray, y_train: np.ndarray):
    classes = np.unique(y_train)
    global_mean = x_train.mean(axis=0, dtype=np.float64)
    d = x_train.shape[1]
    total_scatter = np.zeros((d, d), dtype=np.float64)
    class_diff = []

    for cls in classes:
        x_cls = x_train[y_train == cls]
        mean_cls = x_cls.mean(axis=0, dtype=np.float64)
        diff = mean_cls - global_mean
        class_diff.append(diff)

        centered_global = x_cls.astype(np.float64) - global_mean
        total_scatter += centered_global.T @ centered_global / max(len(x_cls), 1)

    total_scatter /= max(len(classes), 1)
    class_diff_arr = np.stack(class_diff, axis=0).astype(np.float64, copy=False)
    total_diag = np.diag(total_scatter).copy()
    mb_diag = np.mean(class_diff_arr ** 2, axis=0)
    one_dim_trace = mb_diag / np.maximum(total_diag, 1e-12)

    return classes, class_diff_arr, total_scatter, one_dim_trace


def trace_criterion(indices: list[int] | np.ndarray, total_scatter: np.ndarray, class_diff: np.ndarray) -> float:
    if len(indices) == 0:
        return 0.0

    idx = np.asarray(indices, dtype=np.int32)
    st = np.asarray(total_scatter[np.ix_(idx, idx)], dtype=np.float64)
    st = 0.5 * (st + st.T)
    cd = np.asarray(class_diff[:, idx], dtype=np.float64)
    mb = (cd.T @ cd) / max(cd.shape[0], 1)
    st += np.eye(st.shape[0], dtype=np.float64) * 1e-9

    try:
        sol = np.linalg.solve(st, mb)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(st) @ mb
    return float(np.trace(sol))


def prepare_trace_tensors(
    total_scatter: np.ndarray,
    class_diff: np.ndarray,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(total_scatter, dtype=torch.float64, device=device),
        torch.as_tensor(class_diff, dtype=torch.float64, device=device),
    )


def batched_trace_scores(
    selected: list[int] | np.ndarray,
    candidates: list[int] | np.ndarray,
    total_scatter_t: torch.Tensor,
    class_diff_t: torch.Tensor,
    chunk_size: int = 256,
) -> np.ndarray:
    candidate_arr = np.asarray(candidates, dtype=np.int64)
    if candidate_arr.size == 0:
        return np.empty((0,), dtype=np.float64)

    selected_arr = np.asarray(selected, dtype=np.int64)
    if selected_arr.size == 0:
        total_diag = torch.diag(total_scatter_t)
        mb_diag = torch.mean(class_diff_t * class_diff_t, dim=0)
        scores = mb_diag[candidate_arr] / torch.clamp(total_diag[candidate_arr], min=1e-12)
        return scores.detach().cpu().numpy().astype(np.float64, copy=False)

    n_classes = max(int(class_diff_t.shape[0]), 1)
    eye_cache: dict[int, torch.Tensor] = {}
    all_scores: list[np.ndarray] = []

    selected_t = torch.as_tensor(selected_arr, dtype=torch.long, device=total_scatter_t.device)

    for start in range(0, candidate_arr.size, chunk_size):
        chunk = candidate_arr[start : start + chunk_size]
        cand_t = torch.as_tensor(chunk, dtype=torch.long, device=total_scatter_t.device)
        sel_expand = selected_t.unsqueeze(0).expand(cand_t.shape[0], -1)
        idx = torch.cat([sel_expand, cand_t.unsqueeze(1)], dim=1)

        st = total_scatter_t[idx.unsqueeze(2), idx.unsqueeze(1)]
        cd = class_diff_t[:, idx]
        cd = cd.permute(1, 0, 2).contiguous()
        mb = torch.matmul(cd.transpose(1, 2), cd) / float(n_classes)

        dim = int(idx.shape[1])
        eye = eye_cache.get(dim)
        if eye is None:
            eye = torch.eye(dim, dtype=torch.float64, device=total_scatter_t.device).unsqueeze(0)
            eye_cache[dim] = eye
        st = 0.5 * (st + st.transpose(1, 2)) + eye * 1e-9

        try:
            sol = torch.linalg.solve(st, mb)
        except RuntimeError:
            sol = torch.matmul(torch.linalg.pinv(st), mb)
        scores = torch.diagonal(sol, dim1=-2, dim2=-1).sum(dim=-1)
        all_scores.append(scores.detach().cpu().numpy().astype(np.float64, copy=False))

    return np.concatenate(all_scores, axis=0)


def prepare_mb_mw_tensors(
    mb_full: np.ndarray,
    mw_full: np.ndarray,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(mb_full, dtype=torch.float64, device=device),
        torch.as_tensor(mw_full, dtype=torch.float64, device=device),
    )


def batched_trace_scores_mb_mw(
    selected: list[int] | np.ndarray,
    candidates: list[int] | np.ndarray,
    mb_full_t: torch.Tensor,
    mw_full_t: torch.Tensor,
    chunk_size: int = 256,
) -> np.ndarray:
    candidate_arr = np.asarray(candidates, dtype=np.int64)
    if candidate_arr.size == 0:
        return np.empty((0,), dtype=np.float64)

    selected_arr = np.asarray(selected, dtype=np.int64)
    eye_cache: dict[int, torch.Tensor] = {}
    all_scores: list[np.ndarray] = []

    for start in range(0, candidate_arr.size, chunk_size):
        chunk = candidate_arr[start : start + chunk_size]
        if selected_arr.size:
            idx_np = np.concatenate(
                [np.repeat(selected_arr[None, :], len(chunk), axis=0), chunk[:, None]],
                axis=1,
            )
        else:
            idx_np = chunk[:, None]
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=mb_full_t.device)

        mb = mb_full_t[idx.unsqueeze(2), idx.unsqueeze(1)]
        mw = mw_full_t[idx.unsqueeze(2), idx.unsqueeze(1)]
        mat = 0.5 * ((mw + mb) + (mw + mb).transpose(1, 2))

        dim = int(idx.shape[1])
        eye = eye_cache.get(dim)
        if eye is None:
            eye = torch.eye(dim, dtype=torch.float64, device=mb_full_t.device).unsqueeze(0)
            eye_cache[dim] = eye
        mat = mat + eye * 1e-9

        try:
            sol = torch.linalg.solve(mat, mb)
        except RuntimeError:
            sol = torch.matmul(torch.linalg.pinv(mat), mb)
        scores = torch.diagonal(sol, dim1=-2, dim2=-1).sum(dim=-1)
        all_scores.append(scores.detach().cpu().numpy().astype(np.float64, copy=False))

    return np.concatenate(all_scores, axis=0)


def build_abs_feature_correlation(x_train: np.ndarray) -> np.ndarray:
    mean = x_train.mean(axis=0, dtype=np.float64)
    std = x_train.std(axis=0, dtype=np.float64)
    std[std < 1e-8] = 1.0
    x_norm = (x_train.astype(np.float64) - mean) / std
    denom = max(x_norm.shape[0] - 1, 1)
    corr = (x_norm.T @ x_norm) / float(denom)
    np.clip(corr, -1.0, 1.0, out=corr)
    np.abs(corr, out=corr)
    np.fill_diagonal(corr, 1.0)
    return corr


def _rank_average_ties(values: np.ndarray) -> np.ndarray:
    """Return average ranks (1-based) for a 1D array, handling ties."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)

    start = 0
    n = values.shape[0]
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def build_feature_similarity(
    x_train: np.ndarray,
    method: str = "pearson",
    absolute: bool = True,
) -> np.ndarray:
    """
    Build a feature-feature similarity matrix over descriptor columns.

    Args:
        x_train: (num_samples, num_features) training descriptors
        method: pearson | cosine | spearman
        absolute: if True, take absolute similarity before thresholding
    """
    x64 = x_train.astype(np.float64, copy=False)

    if method == "pearson":
        sim = build_abs_feature_correlation(x_train) if absolute else None
        if sim is None:
            mean = x64.mean(axis=0, dtype=np.float64)
            std = x64.std(axis=0, dtype=np.float64)
            std[std < 1e-8] = 1.0
            x_norm = (x64 - mean) / std
            denom = max(x_norm.shape[0] - 1, 1)
            sim = (x_norm.T @ x_norm) / float(denom)
            np.clip(sim, -1.0, 1.0, out=sim)
            np.fill_diagonal(sim, 1.0)
        return sim

    if method == "cosine":
        norms = np.linalg.norm(x64, axis=0)
        norms[norms < 1e-12] = 1.0
        sim = (x64.T @ x64) / np.outer(norms, norms)
        np.clip(sim, -1.0, 1.0, out=sim)
        if absolute:
            np.abs(sim, out=sim)
        np.fill_diagonal(sim, 1.0)
        return sim

    if method == "spearman":
        ranked = np.empty_like(x64, dtype=np.float64)
        for col in range(x64.shape[1]):
            ranked[:, col] = _rank_average_ties(x64[:, col])
        mean = ranked.mean(axis=0, dtype=np.float64)
        std = ranked.std(axis=0, dtype=np.float64)
        std[std < 1e-8] = 1.0
        ranked_norm = (ranked - mean) / std
        denom = max(ranked_norm.shape[0] - 1, 1)
        sim = (ranked_norm.T @ ranked_norm) / float(denom)
        np.clip(sim, -1.0, 1.0, out=sim)
        if absolute:
            np.abs(sim, out=sim)
        np.fill_diagonal(sim, 1.0)
        return sim

    raise ValueError(f"Unsupported similarity method: {method}")


def clusters_from_abs_correlation(abs_corr: np.ndarray, threshold: float) -> list[np.ndarray]:
    adjacency = abs_corr >= threshold
    np.fill_diagonal(adjacency, True)

    n = adjacency.shape[0]
    visited = np.zeros(n, dtype=bool)
    clusters: list[np.ndarray] = []

    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        cluster = []
        while stack:
            node = stack.pop()
            cluster.append(node)
            neighbors = np.flatnonzero(adjacency[node] & ~visited)
            if neighbors.size:
                visited[neighbors] = True
                stack.extend(neighbors.tolist())
        clusters.append(np.asarray(sorted(cluster), dtype=np.int32))

    return clusters


def choose_cluster_representatives(clusters: list[np.ndarray], one_dim_trace: np.ndarray) -> list[int]:
    reps = []
    for cluster in clusters:
        cluster_scores = one_dim_trace[cluster]
        best_pos = int(cluster_scores.argmax())
        best_score = float(cluster_scores[best_pos])
        tied = cluster[np.isclose(cluster_scores, best_score, atol=1e-12)]
        reps.append(int(tied.min()))
    return reps


def scan_thresholds(
    abs_corr: np.ndarray,
    thresholds: list[float],
    one_dim_trace: np.ndarray,
    total_scatter: np.ndarray,
    class_diff: np.ndarray,
) -> tuple[ClusterScanResult, list[dict]]:
    scans = []
    best: ClusterScanResult | None = None

    for threshold in thresholds:
        clusters = clusters_from_abs_correlation(abs_corr, threshold)
        representatives = choose_cluster_representatives(clusters, one_dim_trace)
        score = trace_criterion(representatives, total_scatter, class_diff)
        scans.append(
            {
                "threshold": float(threshold),
                "num_clusters": len(clusters),
                "num_representatives": len(representatives),
                "trace_score": float(score),
            }
        )
        candidate = ClusterScanResult(
            threshold=float(threshold),
            clusters=clusters,
            representatives=representatives,
            trace_score=float(score),
        )
        if best is None or score > best.trace_score + 1e-12 or (
            abs(score - best.trace_score) <= 1e-12 and threshold > best.threshold
        ):
            best = candidate

    assert best is not None
    return best, scans


def build_cluster_lookup(clusters: list[np.ndarray], feature_dim: int) -> np.ndarray:
    cluster_by_feature = np.full(feature_dim, -1, dtype=np.int32)
    for cluster_id, cluster in enumerate(clusters):
        cluster_by_feature[cluster] = cluster_id
    return cluster_by_feature


def cluster_stats_payload(best_threshold: float, clusters: list[np.ndarray]) -> dict:
    cluster_sizes = np.asarray([len(c) for c in clusters], dtype=np.int32)
    uniq_sizes, counts = np.unique(cluster_sizes, return_counts=True)
    top_sizes = sorted((int(v) for v in cluster_sizes.tolist()), reverse=True)[:25]
    return {
        "best_threshold": float(best_threshold),
        "cluster_count": int(len(clusters)),
        "cluster_sizes": [int(v) for v in cluster_sizes.tolist()],
        "top_cluster_sizes": top_sizes,
        "size_histogram": {
            "cluster_size": [int(v) for v in uniq_sizes.tolist()],
            "count": [int(v) for v in counts.tolist()],
        },
    }


def graph_stats_payload(threshold: float, adjacency: np.ndarray) -> dict:
    """
    Summarize an undirected adjacency graph with the diagonal expected to be False.
    """
    if adjacency.dtype != np.bool_:
        adjacency = adjacency.astype(bool, copy=False)
    degrees = adjacency.sum(axis=1, dtype=np.int64)
    uniq_deg, counts = np.unique(degrees, return_counts=True)
    edge_count = int(degrees.sum() // 2)
    top_degrees = sorted((int(v) for v in degrees.tolist()), reverse=True)[:25]
    return {
        "threshold": float(threshold),
        "num_nodes": int(adjacency.shape[0]),
        "num_edges": edge_count,
        "mean_degree": float(degrees.mean()) if degrees.size else 0.0,
        "max_degree": int(degrees.max()) if degrees.size else 0,
        "isolated_count": int((degrees == 0).sum()),
        "degrees": [int(v) for v in degrees.tolist()],
        "top_degrees": top_degrees,
        "degree_histogram": {
            "degree": [int(v) for v in uniq_deg.tolist()],
            "count": [int(v) for v in counts.tolist()],
        },
    }


def save_threshold_scan_plot(output_dir: Path, threshold_scan: list[dict], title: str) -> None:
    if not threshold_scan:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    xs = [item["threshold"] for item in threshold_scan]
    ys = [item["trace_score"] for item in threshold_scan]
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, marker="o", linewidth=1.6)
    plt.xlabel("Correlation Threshold")
    plt.ylabel("Trace Score")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "threshold_scan.png", dpi=180)
    plt.close()


def save_cluster_hist_plot(output_dir: Path, cluster_sizes: list[int], title: str) -> None:
    if not cluster_sizes:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    uniq_sizes, counts = np.unique(np.asarray(cluster_sizes, dtype=np.int32), return_counts=True)
    plt.figure(figsize=(8, 5))
    plt.bar(uniq_sizes, counts, width=0.8, align="center")
    plt.xlabel("Cluster Size")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "cluster_size_histogram.png", dpi=180)
    plt.close()


def save_degree_hist_plot(
    output_dir: Path,
    degrees: list[int] | np.ndarray,
    title: str,
    filename: str = "degree_histogram.png",
) -> None:
    if len(degrees) == 0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    deg_arr = np.asarray(degrees, dtype=np.int32)
    uniq_deg, counts = np.unique(deg_arr, return_counts=True)
    plt.figure(figsize=(8, 5))
    plt.bar(uniq_deg, counts, width=0.8, align="center")
    plt.xlabel("Graph Degree")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180)
    plt.close()


def save_accuracy_curve(
    output_dir: Path,
    accuracies: list[float],
    baseline_acc: float,
    title: str,
    filename: str = "one_nn_curve.png",
) -> None:
    if not accuracies:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    xs = np.arange(1, len(accuracies) + 1)
    ys = np.asarray(accuracies, dtype=np.float64) * 100.0
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, marker="o", linewidth=1.6, label="Subset 1-NN")
    plt.axhline(baseline_acc * 100.0, linestyle="--", linewidth=1.2, color="tab:red", label="Raw full 1-NN")
    plt.xlabel("Selected Features")
    plt.ylabel("1-NN Accuracy (%)")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180)
    plt.close()


def save_trace_curve(output_dir: Path, step_trace: list[float], title: str, filename: str = "trace_curve.png") -> None:
    if not step_trace:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    xs = np.arange(1, len(step_trace) + 1)
    ys = np.asarray(step_trace, dtype=np.float64)
    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, marker="o", linewidth=1.6)
    plt.xlabel("Selected Features")
    plt.ylabel("Trace")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180)
    plt.close()


def save_combined_curves(
    output_dir: Path,
    step_trace: list[float],
    step_accuracies: list[float],
    baseline_acc: float,
    trace_title: str,
    acc_title: str,
    filename: str = "combined_curves.png",
) -> None:
    if not step_trace and not step_accuracies:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    if step_trace:
        xs_trace = np.arange(1, len(step_trace) + 1)
        axes[0].plot(xs_trace, np.asarray(step_trace, dtype=np.float64), marker="o", linewidth=1.6)
    axes[0].set_title(trace_title)
    axes[0].set_xlabel("Selected Features")
    axes[0].set_ylabel("Trace")
    axes[0].grid(True, alpha=0.25)

    if step_accuracies:
        xs_acc = np.arange(1, len(step_accuracies) + 1)
        acc_y = np.asarray(step_accuracies, dtype=np.float64) * 100.0
        axes[1].plot(xs_acc, acc_y, marker="o", linewidth=1.6, label="Subset 1-NN")
        axes[1].axhline(baseline_acc * 100.0, linestyle="--", linewidth=1.2, color="tab:red", label="Raw full 1-NN")
        axes[1].legend()
    axes[1].set_title(acc_title)
    axes[1].set_xlabel("Selected Features")
    axes[1].set_ylabel("1-NN Accuracy (%)")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180)
    plt.close(fig)
