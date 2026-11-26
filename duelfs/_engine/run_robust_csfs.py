#!/usr/bin/env python3
"""Robust CSFS variants for paper-facing feature-selection experiments.

The goal is to keep the speed/redundancy-control motivation of CSFS while
reducing the validation overfitting we observed with hard cluster deletion.

Variants:
  - soft: trace score with a soft redundancy penalty instead of hard deletion.
  - cv: trace-shortlisted candidates scored by stratified CV 1-NN.
  - hard: original hard-cluster CSFS with leave-one-out 1-NN step scoring.
  - trace_repair: soft trace-CSFS followed by periodic local cluster repair.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch

from .feature_selection_common import (
    build_abs_feature_correlation,
    compute_class_statistics,
    one_nn_accuracy,
    output_dir_for_bundle,
    prepare_trace_tensors,
    resolve_bundle,
    save_accuracy_curve,
    save_combined_curves,
    save_json,
    save_trace_curve,
    stratified_holdout_indices,
    trace_criterion,
    batched_trace_scores,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run robust CSFS variants on saved descriptor bundles.")
    parser.add_argument("--bundle", action="append", required=True)
    parser.add_argument("--mode", choices=("soft", "cv", "hard", "trace_repair"), required=True)
    parser.add_argument("--result-root", default="robust_csfs_results")
    parser.add_argument("--max-features", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--standardize", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trace-batch-size", type=int, default=256)
    parser.add_argument("--one-nn-chunk", type=int, default=256)
    parser.add_argument("--redundancy-lambda", type=float, default=0.25)
    parser.add_argument("--cluster-budget", type=int, default=2)
    parser.add_argument("--cluster-threshold", type=float, default=0.95)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-shortlist", type=int, default=96)
    parser.add_argument("--cv-std-beta", type=float, default=0.5)
    parser.add_argument("--loo-batch-size", type=int, default=8)
    parser.add_argument("--repair-every", type=int, default=5)
    parser.add_argument("--repair-candidates", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_selection_bundle(bundle_dir: Path, standardize_mode: str, val_fraction: float, split_seed: int):
    with open(bundle_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    data = np.load(bundle_dir / "descriptors.npz")

    x_all_raw = np.asarray(data["train_descriptors"], dtype=np.float32)
    y_all = np.asarray(data["train_labels"], dtype=np.int64)
    train_idx, val_idx = stratified_holdout_indices(y_all, val_fraction=val_fraction, seed=split_seed)
    x_fit_raw = x_all_raw[train_idx]
    y_fit = y_all[train_idx]
    x_val_raw = x_all_raw[val_idx]
    y_val = y_all[val_idx]

    use_standardize = bool(metadata.get("standardize_for_1nn", False))
    if standardize_mode == "on":
        use_standardize = True
    elif standardize_mode == "off":
        use_standardize = False

    if use_standardize:
        mean = x_fit_raw.mean(axis=0, dtype=np.float64)
        std = x_fit_raw.std(axis=0, dtype=np.float64)
        std[std < 1e-8] = 1.0
        x_fit = ((x_fit_raw - mean) / std).astype(np.float32, copy=False)
        x_val = ((x_val_raw - mean) / std).astype(np.float32, copy=False)
    else:
        x_fit = x_fit_raw
        x_val = x_val_raw

    return metadata, x_fit_raw, x_fit, y_fit, x_val_raw, x_val, y_val, use_standardize


def stratified_kfold_indices(y: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    fold_parts: list[list[np.ndarray]] = [[] for _ in range(n_folds)]
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls).astype(np.int64, copy=False).copy()
        rng.shuffle(idx)
        splits = np.array_split(idx, n_folds)
        for fold_id, split in enumerate(splits):
            if split.size:
                fold_parts[fold_id].append(split)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(y), dtype=np.int64)
    for fold_id in range(n_folds):
        if not fold_parts[fold_id]:
            continue
        val_idx = np.sort(np.concatenate(fold_parts[fold_id]))
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[val_idx] = False
        train_idx = all_idx[train_mask]
        if train_idx.size and val_idx.size:
            folds.append((train_idx, val_idx))
    return folds


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi <= lo + 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values.astype(np.float64, copy=False) - lo) / (hi - lo)


def cluster_ids_from_corr(abs_corr: np.ndarray, threshold: float) -> np.ndarray:
    """Greedy representative clusters used only for budgets/repair pools."""
    n_features = abs_corr.shape[0]
    assigned = np.full(n_features, -1, dtype=np.int64)
    order = np.argsort(-np.diag(abs_corr))  # stable full range, effectively 0..n after tie sort
    cluster_id = 0
    for feat in order.tolist():
        if assigned[feat] >= 0:
            continue
        members = np.flatnonzero((abs_corr[feat] >= threshold) & (assigned < 0))
        if members.size == 0:
            members = np.asarray([feat], dtype=np.int64)
        assigned[members] = cluster_id
        cluster_id += 1
    return assigned


def candidate_redundancy(abs_corr: np.ndarray, candidates: np.ndarray, selected: list[int]) -> np.ndarray:
    if not selected:
        return np.zeros(candidates.shape[0], dtype=np.float64)
    return np.max(abs_corr[np.ix_(candidates, np.asarray(selected, dtype=np.int64))], axis=1)


def trace_scores_for_candidates(
    selected: list[int],
    candidates: np.ndarray,
    total_scatter: np.ndarray,
    class_diff: np.ndarray,
    total_scatter_t: torch.Tensor,
    class_diff_t: torch.Tensor,
    one_dim_trace: np.ndarray,
    trace_batch_size: int,
) -> np.ndarray:
    if not selected:
        return one_dim_trace[candidates].astype(np.float64, copy=False)
    return batched_trace_scores(
        selected,
        candidates,
        total_scatter_t,
        class_diff_t,
        chunk_size=trace_batch_size,
    )


def validation_acc(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    selected: list[int],
    chunk_size: int,
    device: str,
) -> float:
    if not selected:
        return 0.0
    cols = np.asarray(selected, dtype=np.int64)
    return one_nn_accuracy(x_fit[:, cols], y_fit, x_val[:, cols], y_val, chunk_size=chunk_size, device=device)


def prepare_cv_state(x_fit: np.ndarray, y_fit: np.ndarray, n_folds: int, seed: int, device: str):
    folds = stratified_kfold_indices(y_fit, n_folds=n_folds, seed=seed)
    state = []
    for train_idx, val_idx in folds:
        x_tr = torch.as_tensor(x_fit[train_idx], dtype=torch.float32, device=device)
        y_tr = torch.as_tensor(y_fit[train_idx], dtype=torch.long, device=device)
        x_va = torch.as_tensor(x_fit[val_idx], dtype=torch.float32, device=device)
        y_va = torch.as_tensor(y_fit[val_idx], dtype=torch.long, device=device)
        current = torch.zeros((x_va.shape[0], x_tr.shape[0]), dtype=torch.float32, device=device)
        state.append({"x_tr": x_tr, "y_tr": y_tr, "x_va": x_va, "y_va": y_va, "current": current})
    return state


def update_cv_state(cv_state: list[dict], feature: int) -> None:
    for fold in cv_state:
        diff_sq = (fold["x_va"][:, feature : feature + 1] - fold["x_tr"][:, feature : feature + 1].T).pow(2)
        fold["current"] += diff_sq


def cv_candidate_scores(cv_state: list[dict], candidates: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    if candidates.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    all_fold_scores = []
    for fold in cv_state:
        fold_scores = []
        y_val_row = fold["y_va"].unsqueeze(0)
        for start in range(0, candidates.size, batch_size):
            chunk = candidates[start : start + batch_size]
            idx = torch.as_tensor(chunk, dtype=torch.long, device=fold["x_tr"].device)
            val_feats = fold["x_va"][:, idx].transpose(0, 1).contiguous()
            train_feats = fold["x_tr"][:, idx].transpose(0, 1).contiguous()
            diff_sq = (val_feats.unsqueeze(2) - train_feats.unsqueeze(1)).pow(2)
            total_dists = diff_sq + fold["current"].unsqueeze(0)
            nn_idx = total_dists.argmin(dim=2)
            preds = fold["y_tr"][nn_idx]
            accs = (preds == y_val_row).float().mean(dim=1)
            fold_scores.append(accs.detach().cpu().numpy().astype(np.float64, copy=False))
        all_fold_scores.append(np.concatenate(fold_scores, axis=0))

    scores = np.stack(all_fold_scores, axis=0)
    return scores.mean(axis=0), scores.std(axis=0)


def prepare_loo_state(x_fit: np.ndarray, y_fit: np.ndarray, device: str) -> dict:
    x_t = torch.as_tensor(x_fit, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_fit, dtype=torch.long, device=device)
    n = int(x_t.shape[0])
    current = torch.zeros((n, n), dtype=torch.float32, device=device)
    eye = torch.eye(n, dtype=torch.bool, device=device)
    return {"x": x_t, "y": y_t, "current": current, "eye": eye}


def update_loo_state(loo_state: dict, feature: int) -> None:
    col = loo_state["x"][:, feature : feature + 1]
    diff_sq = (col - col.transpose(0, 1)).pow(2)
    loo_state["current"] += diff_sq


def loo_candidate_scores(loo_state: dict, candidates: np.ndarray, batch_size: int) -> np.ndarray:
    if candidates.size == 0:
        return np.empty((0,), dtype=np.float64)

    all_scores = []
    y_row = loo_state["y"].unsqueeze(0)
    eye = loo_state["eye"].unsqueeze(0)

    for start in range(0, candidates.size, batch_size):
        chunk = candidates[start : start + batch_size]
        idx = torch.as_tensor(chunk, dtype=torch.long, device=loo_state["x"].device)
        feats = loo_state["x"][:, idx].transpose(0, 1).contiguous()
        diff_sq = (feats.unsqueeze(2) - feats.unsqueeze(1)).pow(2)
        total_dists = diff_sq + loo_state["current"].unsqueeze(0)
        total_dists = total_dists.masked_fill(eye, float("inf"))
        nn_idx = total_dists.argmin(dim=2)
        preds = loo_state["y"][nn_idx]
        accs = (preds == y_row).float().mean(dim=1)
        all_scores.append(accs.detach().cpu().numpy().astype(np.float64, copy=False))

    return np.concatenate(all_scores, axis=0)


def repair_selected(
    selected: list[int],
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    abs_corr: np.ndarray,
    used: np.ndarray,
    repair_candidates: int,
    one_nn_chunk: int,
    device: str,
) -> tuple[list[int], float, list[dict]]:
    if not selected:
        return selected, 0.0, []

    current_selected = list(selected)
    best_acc = validation_acc(x_fit, y_fit, x_val, y_val, current_selected, one_nn_chunk, device)
    repairs: list[dict] = []

    for pos, old_feat in enumerate(list(current_selected)):
        corr_order = np.argsort(-abs_corr[old_feat])
        pool = []
        for cand in corr_order.tolist():
            if cand == old_feat:
                continue
            if cand in current_selected:
                continue
            pool.append(int(cand))
            if len(pool) >= repair_candidates:
                break

        best_local_feat = old_feat
        best_local_acc = best_acc
        for cand in pool:
            trial = list(current_selected)
            trial[pos] = cand
            acc = validation_acc(x_fit, y_fit, x_val, y_val, trial, one_nn_chunk, device)
            if acc > best_local_acc + 1e-12 or (
                abs(acc - best_local_acc) <= 1e-12 and cand < best_local_feat
            ):
                best_local_acc = float(acc)
                best_local_feat = int(cand)

        if best_local_feat != old_feat:
            used[old_feat] = False
            used[best_local_feat] = True
            current_selected[pos] = best_local_feat
            repairs.append(
                {
                    "position": int(pos),
                    "old_feature": int(old_feat),
                    "new_feature": int(best_local_feat),
                    "validation_1nn": float(best_local_acc),
                }
            )
            best_acc = best_local_acc

    return current_selected, float(best_acc), repairs


def payload(
    *,
    mode: str,
    bundle_dir: Path,
    metadata: dict,
    raw_full_1nn: float,
    working_full_1nn: float,
    selected: list[int],
    step_scores: list[float],
    step_accuracies: list[float],
    step_times: list[float],
    step_details: list[dict],
    max_features: int,
    val_fraction: float,
    split_seed: int,
    use_standardize: bool,
    extra: dict,
) -> dict:
    best_idx = int(np.argmax(step_accuracies)) if step_accuracies else -1
    return {
        "method": f"robust_csfs_{mode}",
        "evaluation_note": (
            "Robust CSFS variant on a stratified validation holdout carved from the saved "
            "training descriptors. The saved test split is not used during selection."
        ),
        "bundle_dir": str(bundle_dir),
        "dataset": metadata.get("dataset", "unknown"),
        "metadata": metadata,
        "validation_protocol": "stratified_holdout",
        "val_fraction": float(val_fraction),
        "split_seed": int(split_seed),
        "use_standardize_for_selection": bool(use_standardize),
        "raw_full_1nn_acc": float(raw_full_1nn),
        "working_full_1nn_acc": float(working_full_1nn),
        "selected_features": [int(v) for v in selected],
        "step_trace": [float(v) for v in step_scores],
        "step_accuracies": [float(v) for v in step_accuracies],
        "step_times_sec": [float(v) for v in step_times],
        "step_details": step_details,
        "best_accuracy": None if best_idx < 0 else float(step_accuracies[best_idx]),
        "best_n": None if best_idx < 0 else int(best_idx + 1),
        "completed_steps": int(len(selected)),
        "max_features": int(max_features),
        **extra,
    }


def run_bundle(args: argparse.Namespace, bundle_dir: Path) -> Path:
    result_root = Path(args.result_root)
    output_dir = output_dir_for_bundle(bundle_dir, result_root) / args.mode
    progress_path = output_dir / "progress.json"
    summary_path = output_dir / "summary.json"

    metadata, x_fit_raw, x_fit, y_fit, x_val_raw, x_val, y_val, use_standardize = load_selection_bundle(
        bundle_dir, args.standardize, val_fraction=args.val_fraction, split_seed=args.split_seed
    )
    raw_full_1nn = one_nn_accuracy(
        x_fit_raw, y_fit, x_val_raw, y_val, chunk_size=args.one_nn_chunk, device=args.device
    )
    working_full_1nn = one_nn_accuracy(
        x_fit, y_fit, x_val, y_val, chunk_size=args.one_nn_chunk, device=args.device
    )

    _, class_diff, total_scatter, one_dim_trace = compute_class_statistics(x_fit, y_fit)
    total_scatter_t, class_diff_t = prepare_trace_tensors(total_scatter, class_diff, device=args.device)
    abs_corr = build_abs_feature_correlation(x_fit)
    cluster_ids = cluster_ids_from_corr(abs_corr, threshold=args.cluster_threshold)

    selected: list[int] = []
    step_scores: list[float] = []
    step_accuracies: list[float] = []
    step_times: list[float] = []
    step_details: list[dict] = []
    if args.resume and progress_path.exists():
        prev = json.loads(progress_path.read_text(encoding="utf-8"))
        selected = list(prev.get("selected_features", []))
        step_scores = list(prev.get("step_trace", []))
        step_accuracies = list(prev.get("step_accuracies", []))
        step_times = list(prev.get("step_times_sec", []))
        step_details = list(prev.get("step_details", []))

    used = np.zeros(x_fit.shape[1], dtype=bool)
    cluster_counts: dict[int, int] = {}
    for feat in selected:
        used[int(feat)] = True
        cid = int(cluster_ids[int(feat)])
        cluster_counts[cid] = cluster_counts.get(cid, 0) + 1

    cv_state = None
    if args.mode == "cv":
        cv_state = prepare_cv_state(x_fit, y_fit, n_folds=args.cv_folds, seed=args.split_seed + 1000, device=args.device)
        for feat in selected:
            update_cv_state(cv_state, int(feat))
    loo_state = None
    if args.mode == "hard":
        loo_state = prepare_loo_state(x_fit, y_fit, device=args.device)
        for feat in selected:
            update_loo_state(loo_state, int(feat))

    print()
    print("=" * 80)
    print(f"Robust CSFS mode={args.mode} bundle: {bundle_dir}")
    print(f"Dataset: {metadata.get('dataset', 'unknown')}")
    print(f"Fit/Val: {tuple(x_fit.shape)} / {tuple(x_val.shape)}")
    print(f"Device: {args.device}")
    print(f"Raw validation 1-NN: {raw_full_1nn:.2%}")
    print(f"Working validation 1-NN: {working_full_1nn:.2%}")
    print(f"Resumed steps: {len(selected)}")
    print("=" * 80)

    extra = {
        "redundancy_lambda": float(args.redundancy_lambda),
        "cluster_budget": int(args.cluster_budget),
        "cluster_threshold": float(args.cluster_threshold),
        "cv_folds": int(args.cv_folds) if args.mode == "cv" else None,
        "cv_shortlist": int(args.cv_shortlist) if args.mode == "cv" else None,
        "cv_std_beta": float(args.cv_std_beta) if args.mode == "cv" else None,
        "loo_batch_size": int(args.loo_batch_size) if args.mode == "hard" else None,
        "repair_every": int(args.repair_every) if args.mode == "trace_repair" else None,
        "repair_candidates": int(args.repair_candidates) if args.mode == "trace_repair" else None,
    }

    for step in range(len(selected), min(args.max_features, x_fit.shape[1])):
        step_start = time.time()
        candidates = np.flatnonzero(~used)
        if candidates.size == 0:
            break

        if args.cluster_budget > 0:
            keep = np.asarray(
                [cluster_counts.get(int(cluster_ids[int(c)]), 0) < args.cluster_budget for c in candidates],
                dtype=bool,
            )
            budget_candidates = candidates[keep]
            if budget_candidates.size:
                candidates = budget_candidates

        trace_scores = trace_scores_for_candidates(
            selected,
            candidates,
            total_scatter,
            class_diff,
            total_scatter_t,
            class_diff_t,
            one_dim_trace,
            args.trace_batch_size,
        )
        redundancy = candidate_redundancy(abs_corr, candidates, selected)
        base_score = minmax_normalize(trace_scores) - float(args.redundancy_lambda) * redundancy

        if args.mode == "cv":
            shortlist_n = min(int(args.cv_shortlist), candidates.size)
            shortlist_order = np.lexsort((candidates, -base_score))[:shortlist_n]
            shortlist = candidates[shortlist_order]
            cv_mean, cv_std = cv_candidate_scores(cv_state, shortlist, batch_size=args.trace_batch_size)
            final_score = cv_mean - float(args.cv_std_beta) * cv_std
            best_local = int(np.lexsort((shortlist, -final_score))[0])
            best_feat = int(shortlist[best_local])
            best_score = float(final_score[best_local])
            detail_score = {
                "cv_mean": float(cv_mean[best_local]),
                "cv_std": float(cv_std[best_local]),
                "shortlist_size": int(shortlist_n),
            }
        elif args.mode == "hard":
            loo_scores = loo_candidate_scores(loo_state, candidates, batch_size=args.loo_batch_size)
            best_local = int(np.lexsort((candidates, -loo_scores))[0])
            best_feat = int(candidates[best_local])
            best_score = float(loo_scores[best_local])
            detail_score = {
                "loo_train_1nn": float(loo_scores[best_local]),
                "candidate_count": int(candidates.size),
            }
        else:
            best_local = int(np.lexsort((candidates, -base_score))[0])
            best_feat = int(candidates[best_local])
            best_score = float(base_score[best_local])
            detail_score = {
                "trace_score": float(trace_scores[best_local]),
                "redundancy": float(redundancy[best_local]),
            }

        selected.append(best_feat)
        used[best_feat] = True
        cid = int(cluster_ids[best_feat])
        cluster_counts[cid] = cluster_counts.get(cid, 0) + 1
        if cv_state is not None:
            update_cv_state(cv_state, best_feat)
        if loo_state is not None:
            update_loo_state(loo_state, best_feat)

        repairs: list[dict] = []
        if args.mode == "trace_repair" and args.repair_every > 0 and len(selected) % args.repair_every == 0:
            selected, repaired_acc, repairs = repair_selected(
                selected,
                x_fit,
                y_fit,
                x_val,
                y_val,
                abs_corr,
                used,
                repair_candidates=args.repair_candidates,
                one_nn_chunk=args.one_nn_chunk,
                device=args.device,
            )
            cluster_counts = {}
            used[:] = False
            for feat in selected:
                used[int(feat)] = True
                rcid = int(cluster_ids[int(feat)])
                cluster_counts[rcid] = cluster_counts.get(rcid, 0) + 1
            acc = repaired_acc
        else:
            acc = validation_acc(x_fit, y_fit, x_val, y_val, selected, args.one_nn_chunk, args.device)

        if args.mode in {"soft", "trace_repair"}:
            # For trace-style variants, keep the real trace of the selected prefix for plots.
            try:
                prefix_trace = trace_criterion(selected, total_scatter, class_diff)
            except Exception:
                prefix_trace = best_score
        else:
            prefix_trace = best_score

        step_scores.append(float(prefix_trace))
        step_accuracies.append(float(acc))
        step_time = float(time.time() - step_start)
        step_times.append(step_time)
        step_details.append(
            {
                "step": int(len(selected)),
                "selected_feature": int(best_feat),
                "cluster_id": int(cid),
                "cluster_count_after": int(cluster_counts.get(cid, 0)),
                "validation_1nn": float(acc),
                "selection_score": float(best_score),
                "repairs": repairs,
                "elapsed_sec": step_time,
                **detail_score,
            }
        )

        current = payload(
            mode=args.mode,
            bundle_dir=bundle_dir,
            metadata=metadata,
            raw_full_1nn=raw_full_1nn,
            working_full_1nn=working_full_1nn,
            selected=selected,
            step_scores=step_scores,
            step_accuracies=step_accuracies,
            step_times=step_times,
            step_details=step_details,
            max_features=args.max_features,
            val_fraction=args.val_fraction,
            split_seed=args.split_seed,
            use_standardize=use_standardize,
            extra=extra,
        )
        save_json(progress_path, current)
        save_trace_curve(output_dir, step_scores, f"Robust CSFS {args.mode} Score Curve")
        save_accuracy_curve(output_dir, step_accuracies, working_full_1nn, f"Robust CSFS {args.mode} Validation 1-NN")
        save_combined_curves(
            output_dir,
            step_scores,
            step_accuracies,
            working_full_1nn,
            f"Robust CSFS {args.mode} Score Curve",
            f"Robust CSFS {args.mode} Validation 1-NN",
        )

        print(
            f"Step {len(selected):02d}/{args.max_features:02d} | "
            f"added {best_feat:4d} | val {acc:.2%} | score {best_score:.4f} | "
            f"best {current['best_accuracy']:.2%} @ {current['best_n']:02d} | "
            f"repairs {len(repairs):2d} | time {step_time:.1f}s"
        )

    final = payload(
        mode=args.mode,
        bundle_dir=bundle_dir,
        metadata=metadata,
        raw_full_1nn=raw_full_1nn,
        working_full_1nn=working_full_1nn,
        selected=selected,
        step_scores=step_scores,
        step_accuracies=step_accuracies,
        step_times=step_times,
        step_details=step_details,
        max_features=args.max_features,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        use_standardize=use_standardize,
        extra=extra,
    )
    save_json(summary_path, final)
    print(f"Completed steps: {len(selected)}")
    if final["best_accuracy"] is not None:
        print(f"Best validation 1-NN: {final['best_accuracy']:.2%} @ {final['best_n']} features")
    print(f"Saved to: {output_dir}")
    return output_dir


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        args.device = "cpu"
    for bundle in args.bundle:
        run_bundle(args, resolve_bundle(bundle))


if __name__ == "__main__":
    main()
