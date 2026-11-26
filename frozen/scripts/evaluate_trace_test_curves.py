#!/usr/bin/env python3
"""
Evaluate selector prefixes on the untouched test split and plot curves.

This reads a running/finished selector progress.json, then evaluates each selected-feature
prefix on the saved official train/test descriptor bundle. The test split is only used
for post-hoc analysis and is not used by the search itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")


def standardize_from_train(train_x: np.ndarray, test_x: np.ndarray, eps: float = 1e-8):
    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.maximum(std, eps)
    return (train_x - mean) / std, (test_x - mean) / std


def one_nn_euclidean(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    chunk_size: int = 256,
    device: str = "cpu",
) -> float:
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

    return 100.0 * correct / max(total, 1)


def load_progress(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_prefix_curve(
    progress_path: Path,
    device: str = "cpu",
    primary_step_source: str = "validation",
) -> dict:
    progress = load_progress(progress_path)
    bundle_dir = ROOT / progress["bundle_dir"]
    data = np.load(bundle_dir / "descriptors.npz")

    train_x = data["train_descriptors"].astype(np.float32)
    train_y = data["train_labels"]
    test_x = data["test_descriptors"].astype(np.float32)
    test_y = data["test_labels"]

    selected = progress["selected_features"]
    step_val = [100.0 * float(v) for v in progress["step_accuracies"]]
    step_score = [float(v) for v in progress.get("step_trace", [])]
    if step_score and len(step_score) != len(selected):
        raise ValueError(
            f"{progress_path}: step_trace length {len(step_score)} does not match "
            f"selected_features length {len(selected)}"
        )
    step_test_std = []
    step_test_raw = []

    for k in range(1, len(selected) + 1):
        cols = selected[:k]
        train_sub = train_x[:, cols]
        test_sub = test_x[:, cols]
        train_std, test_std = standardize_from_train(train_sub, test_sub)
        step_test_std.append(
            one_nn_euclidean(train_std, train_y, test_std, test_y, device=device)
        )
        step_test_raw.append(
            one_nn_euclidean(train_sub, train_y, test_sub, test_y, device=device)
        )

    best_val_idx = int(np.argmax(step_val))
    best_test_idx = int(np.argmax(step_test_std))
    best_trace_idx = int(np.argmax(step_score)) if step_score else None

    if primary_step_source == "validation":
        primary_idx = best_val_idx
    elif primary_step_source == "trace":
        if best_trace_idx is None:
            raise ValueError(
                f"{progress_path}: requested primary_step_source='trace' but no step_trace "
                "was recorded in the selector progress."
            )
        primary_idx = best_trace_idx
    else:
        raise ValueError(f"Unsupported primary_step_source: {primary_step_source}")

    result = {
        "progress_path": str(progress_path),
        "bundle_dir": str(bundle_dir),
        "run_name": progress["metadata"]["run_name"],
        "descriptor_dim": int(progress["metadata"]["descriptor_dim"]),
        "completed_steps": int(progress["completed_steps"]),
        "steps": list(range(1, len(selected) + 1)),
        "selected_features": selected,
        "step_score": step_score,
        "validation_holdout_acc": step_val,
        "test_acc_standardized": step_test_std,
        "test_acc_raw": step_test_raw,
        "best_validation_step": best_val_idx + 1,
        "best_validation_acc": step_val[best_val_idx],
        "test_acc_standardized_at_best_validation_step": step_test_std[best_val_idx],
        "test_acc_raw_at_best_validation_step": step_test_raw[best_val_idx],
        "best_test_step_standardized": best_test_idx + 1,
        "best_test_acc_standardized": step_test_std[best_test_idx],
        "primary_step_source": primary_step_source,
        "primary_step": primary_idx + 1,
        "primary_validation_acc": step_val[primary_idx],
        "primary_test_acc_standardized": step_test_std[primary_idx],
        "primary_test_acc_raw": step_test_raw[primary_idx],
        "best_test_note": (
            "Diagnostic only: the best test prefix is selected post-hoc on the untouched test split. "
            "For paper-facing numbers, use test_acc_standardized_at_best_validation_step."
        ),
    }
    if best_trace_idx is not None:
        result.update(
            {
                "best_trace_step": best_trace_idx + 1,
                "best_trace_score": step_score[best_trace_idx],
                "validation_acc_at_best_trace_step": step_val[best_trace_idx],
                "test_acc_standardized_at_best_trace_step": step_test_std[best_trace_idx],
                "test_acc_raw_at_best_trace_step": step_test_raw[best_trace_idx],
            }
        )
    return result


def plot_curves(curves: list[dict], output_png: Path) -> None:
    fig, axes = plt.subplots(len(curves), 1, figsize=(11, 4.5 * len(curves)), sharex=False)
    if len(curves) == 1:
        axes = [axes]

    for ax, curve in zip(axes, curves):
        steps = curve["steps"]
        ax.plot(steps, curve["validation_holdout_acc"], label="Val holdout 1-NN", linewidth=2.0)
        ax.plot(steps, curve["test_acc_standardized"], label="Test 1-NN (std)", linewidth=2.0)
        ax.plot(steps, curve["test_acc_raw"], label="Test 1-NN (raw)", linewidth=1.4, alpha=0.8)
        ax.axvline(curve["best_validation_step"], color="tab:blue", linestyle="--", alpha=0.5)
        ax.axvline(curve["best_test_step_standardized"], color="tab:orange", linestyle="--", alpha=0.5)
        ax.set_title(
            f"{curve['run_name']} | dim={curve['descriptor_dim']} | steps={curve['completed_steps']}"
        )
        ax.set_xlabel("Trace step / selected features")
        ax.set_ylabel("1-NN accuracy (%)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate untouched-test accuracy per selector step.")
    parser.add_argument(
        "--progress",
        nargs="+",
        required=True,
        help="One or more trace progress.json files.",
    )
    parser.add_argument("--output-json", required=True, help="Where to write the combined JSON report.")
    parser.add_argument("--output-png", required=True, help="Where to write the comparison plot.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--primary-step-source",
        default="validation",
        choices=["validation", "trace"],
        help=(
            "Which selector step should be treated as the primary reported stop rule. "
            "'validation' is the paper-safe holdout-1NN choice; 'trace' uses the best step_trace score."
        ),
    )
    args = parser.parse_args()

    curves = [evaluate_prefix_curve(
                ROOT / p if not Path(p).is_absolute() else Path(p),
                device=args.device,
                primary_step_source=args.primary_step_source,
              )
              for p in args.progress]

    output_json = ROOT / args.output_json if not Path(args.output_json).is_absolute() else Path(args.output_json)
    output_png = ROOT / args.output_png if not Path(args.output_png).is_absolute() else Path(args.output_png)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"runs": curves}, indent=2), encoding="utf-8")
    plot_curves(curves, output_png)

    print(f"Wrote {output_json}")
    print(f"Wrote {output_png}")
    for curve in curves:
        print(
            f"{curve['run_name']}: "
            f"best val {curve['best_validation_acc']:.2f}% @ step {curve['best_validation_step']} | "
            f"test@best-val(std) {curve['test_acc_standardized_at_best_validation_step']:.2f}% | "
            f"primary({curve['primary_step_source']}) step {curve['primary_step']} -> "
            f"{curve['primary_test_acc_standardized']:.2f}% | "
            f"diagnostic best test(std) {curve['best_test_acc_standardized']:.2f}% @ step {curve['best_test_step_standardized']}"
        )
        if "best_trace_step" in curve:
            print(
                f"  best trace step {curve['best_trace_step']} "
                f"(score {curve['best_trace_score']:.6f}) -> "
                f"test@best-trace(std) {curve['test_acc_standardized_at_best_trace_step']:.2f}%"
            )


if __name__ == "__main__":
    main()
