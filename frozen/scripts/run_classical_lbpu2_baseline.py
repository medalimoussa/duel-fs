#!/usr/bin/env python3
"""Classical multi-scale LBP^u2 baseline under the paper's 1-NN protocol.

This script provides the external anchor used in the v3 paper tables:
multi-scale uniform LBP on grayscale with the standard scale tuple
LBP^u2_{8,1 + 8,2 + 16,2}, followed by train-stat standardization and
Euclidean 1-NN on the untouched test split.

It supports:
  - split-file datasets used by the main controlled experiments, and
  - the KTH-TIPS2 sample protocol used in the paper (default: sample_a test).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from feature_selection_common import one_nn_accuracy
from utils.kthtips2_loader import KTHTIPS2Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run classical multi-scale LBP^u2 baseline.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--train-split")
    parser.add_argument("--test-split")
    parser.add_argument("--image-dir", default="")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--kth-test-sample", default="sample_a")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--save-descriptors")
    return parser.parse_args()


def parse_split_lines(split_path: Path) -> list[tuple[str, int]]:
    lines = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []
    if len(lines[0].split()) == 1 and lines[0].split()[0].isdigit():
        lines = lines[1:]
    items: list[tuple[str, int]] = []
    for line in lines:
        rel, label = line.rsplit(maxsplit=1)
        items.append((rel, int(label)))
    return items


def resolve_image_path(data_dir: Path, image_dir: str, rel_path: str) -> Path:
    direct = data_dir / rel_path
    if direct.exists():
        return direct
    if image_dir:
        via_image_dir = data_dir / image_dir / rel_path
        if via_image_dir.exists():
            return via_image_dir
        via_image_dir_name = data_dir / image_dir / Path(rel_path).name
        if via_image_dir_name.exists():
            return via_image_dir_name
    fallback = data_dir / "images" / Path(rel_path).name
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Could not resolve image path for '{rel_path}' under {data_dir}")


def load_rgb_image(path: Path, image_size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def extract_multiscale_lbpu2(image_rgb: np.ndarray) -> np.ndarray:
    gray = 0.299 * image_rgb[:, :, 0] + 0.587 * image_rgb[:, :, 1] + 0.114 * image_rgb[:, :, 2]
    gray_u8 = np.clip(np.round(gray * 255.0), 0, 255).astype(np.uint8)
    parts = []
    for p, r in ((8, 1.0), (8, 2.0), (16, 2.0)):
        lbp = local_binary_pattern(gray_u8, p, r, method="uniform")
        bins = p + 2
        hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins), density=False)
        hist = hist.astype(np.float32, copy=False)
        hist /= float(hist.sum() + 1e-7)
        parts.append(hist)
    return np.concatenate(parts, axis=0)


def extract_split_descriptors(
    data_dir: Path,
    items: list[tuple[str, int]],
    image_dir: str,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    descriptors = []
    labels = []
    for rel_path, label in items:
        image_path = resolve_image_path(data_dir, image_dir, rel_path)
        image = load_rgb_image(image_path, image_size=image_size)
        descriptors.append(extract_multiscale_lbpu2(image))
        labels.append(label)
    return np.asarray(descriptors, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def extract_kth_descriptors(
    root_dir: Path,
    test_sample: str,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_dataset = KTHTIPS2Dataset(
        root_dir=root_dir,
        test_sample=test_sample,
        image_size=image_size,
        pixel_range=(0, 1),
        validation_split=0.0,
        is_validation=False,
    )
    from utils.kthtips2_loader import KTHTIPS2TestDataset

    test_dataset = KTHTIPS2TestDataset(
        root_dir=root_dir,
        test_sample=test_sample,
        image_size=image_size,
        pixel_range=(0, 1),
    )

    def collect(dataset):
        descs = []
        labels = []
        for idx in range(len(dataset)):
            image_t, label = dataset[idx]
            image = image_t.permute(1, 2, 0).numpy()
            descs.append(extract_multiscale_lbpu2(image))
            labels.append(int(label))
        return np.asarray(descs, dtype=np.float32), np.asarray(labels, dtype=np.int64)

    train_x, train_y = collect(train_dataset)
    test_x, test_y = collect(test_dataset)
    return train_x, train_y, test_x, test_y


def standardize_from_train(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, dtype=np.float64)
    std = train_x.std(axis=0, dtype=np.float64)
    std[std < 1e-8] = 1.0
    return (
        ((train_x - mean) / std).astype(np.float32, copy=False),
        ((test_x - mean) / std).astype(np.float32, copy=False),
    )


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    if "kth" in args.dataset_name.lower():
        train_x, train_y, test_x, test_y = extract_kth_descriptors(
            data_dir, test_sample=args.kth_test_sample, image_size=args.image_size
        )
    else:
        if not args.train_split or not args.test_split:
            raise ValueError("train/test split files are required for non-KTH datasets")
        train_items = parse_split_lines(data_dir / args.train_split)
        test_items = parse_split_lines(data_dir / args.test_split)
        train_x, train_y = extract_split_descriptors(
            data_dir, train_items, image_dir=args.image_dir, image_size=args.image_size
        )
        test_x, test_y = extract_split_descriptors(
            data_dir, test_items, image_dir=args.image_dir, image_size=args.image_size
        )

    train_x_std, test_x_std = standardize_from_train(train_x, test_x)
    raw_acc = 100.0 * one_nn_accuracy(
        train_x, train_y, test_x, test_y, chunk_size=args.chunk_size, device=args.device
    )
    std_acc = 100.0 * one_nn_accuracy(
        train_x_std, train_y, test_x_std, test_y, chunk_size=args.chunk_size, device=args.device
    )

    if args.save_descriptors:
        save_dir = Path(args.save_descriptors)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_dir / "descriptors.npz",
            train_descriptors=train_x,
            train_labels=train_y,
            test_descriptors=test_x,
            test_labels=test_y,
        )
        metadata = {
            "dataset": args.dataset_name,
            "descriptor_family": "classical_lbpu2_8_1__8_2__16_2",
            "descriptor_dim": int(train_x.shape[1]),
            "train_shape": list(train_x.shape),
            "test_shape": list(test_x.shape),
            "standardize_for_1nn": True,
        }
        (save_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    result = {
        "dataset": args.dataset_name,
        "descriptor_family": "classical_lbpu2_8_1__8_2__16_2",
        "train_shape": list(train_x.shape),
        "test_shape": list(test_x.shape),
        "descriptor_dim": int(train_x.shape[1]),
        "raw_1nn_acc": float(raw_acc),
        "standardized_1nn_acc": float(std_acc),
        "image_size": int(args.image_size),
        "scales": [{"P": 8, "R": 1.0}, {"P": 8, "R": 2.0}, {"P": 16, "R": 2.0}],
        "protocol_note": "Classical grayscale multi-scale LBP^u2 under train-stat z-score + Euclidean 1-NN.",
    }

    result_path = Path(args.result_json)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
