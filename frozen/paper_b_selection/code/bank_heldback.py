#!/usr/bin/env python3
"""Paper B, held-back colour-texture datasets (memo 22): the same descriptor bank as bank_classical.py (10 handcrafted
families = 13,011 dimensions, and frozen ResNet-50 = 2,048), for the two datasets not yet described: STex and ALOT.
Outex TC13 and NewBarkTex are already in results/bank (TC13.npz, NB.npz).

Images are read exactly as in Paper A's loader (scripts/run_classical_lbpu2_baseline.load_rgb_image: RGB, bilinear
resize to 128 x 128, rounded to 8 bits) and described by the FAMILIES of bank_classical.py, unchanged.
  STEX  datasets/Stex, the LISIC split 000 (alternating tiles: 3,808 / 3,808; 476 classes; 128 x 128 tiles)
  ALOT  datasets/ALOT (Hugging Face "mcimpoi/alot"), its split files: train 20,000 / test 5,000 (the "dev" and "test"
        parts together); 250 classes; images resized to 128 x 128 like every other dataset of the bank
Output: results/bank/<NAME>.npz (train and test matrices per family + labels + file names) and the bundles
<NAME>_classical / _deep / _all (descriptors.npz), in the format of bank_classical.py.
Usage: bank_heldback.py [--datasets STEX ALOT] [--limit N]   (--limit: smoke test on the first N images of each split,
writes nothing to results/bank)"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import bank_classical as B  # noqa: E402

_spec = importlib.util.spec_from_file_location("clbase", ROOT / "scripts/run_classical_lbpu2_baseline.py")
clbase = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clbase)
CACHE = ROOT / "paper_b_selection/heldback/cache"


def pairs_of(path):
    """(file, label) pairs of a split file: one pair per line, or all pairs on one line after a count (STex)."""
    tok = Path(path).read_text(encoding="utf-8").split()
    if len(tok) % 2 == 1 and tok[0].isdigit():
        n, tok = int(tok[0]), tok[1:]
        assert len(tok) == 2 * n, f"{path}: count {n} but {len(tok) // 2} pairs"
    return [(tok[i], int(tok[i + 1])) for i in range(0, len(tok), 2)]


SPLITS = {
    "STEX": (ROOT / "datasets/Stex", "000/train.txt", "000/test.txt", "images"),
    "ALOT": (ROOT / "datasets/ALOT", "splits/train.txt", "splits/test.txt", ""),
}


def load(name, limit=None):
    """uint8 RGB images (N, 128, 128, 3), labels and file names of both splits (cached unless limited)."""
    cf = CACHE / f"{name}.npz"
    if limit is None and cf.exists():
        z = np.load(cf)
        return z["xtr"], z["ytr"], z["xte"], z["yte"], z["ftr"], z["fte"]
    data_dir, trs, tes, idir = SPLITS[name]
    out = []
    for split in (trs, tes):
        items = pairs_of(data_dir / split)[:limit]
        xs = [np.round(clbase.load_rgb_image(clbase.resolve_image_path(data_dir, idir, rel), 128) * 255.0).astype(np.uint8)
              for rel, _ in items]
        out += [np.stack(xs), np.asarray([y for _, y in items], np.int64), np.asarray([rel for rel, _ in items])]
    xtr, ytr, ftr, xte, yte, fte = out
    if limit is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cf, xtr=xtr, ytr=ytr, xte=xte, yte=yte, ftr=ftr, fte=fte)
    return xtr, ytr, xte, yte, ftr, fte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["STEX", "ALOT"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    for d in a.datasets:
        t0 = time.time()
        xtr, ytr, xte, yte, ftr, fte = load(d, a.limit)
        print(f"{d}: {len(ytr)} train / {len(yte)} test images, {len(np.unique(ytr))} classes (loaded in {time.time() - t0:.0f} s)",
              flush=True)
        store = {"ytr": ytr, "yte": yte, "ftr": ftr, "fte": fte}
        for name, fn in B.FAMILIES.items():
            t1 = time.time()
            store[f"xtr_{name}"], store[f"xte_{name}"] = fn(xtr), fn(xte)
            print(f"{d:5s} {name:8s} dims {store[f'xtr_{name}'].shape[1]:5d} ({time.time() - t1:.0f} s)", flush=True)
        if a.limit is not None:
            dims = sum(store[f"xtr_{f}"].shape[1] for f in B.HANDCRAFTED)
            print(f"{d}: smoke test only (--limit {a.limit}): classical {dims} dimensions; nothing written", flush=True)
            continue
        np.savez_compressed(B.OUT / f"{d}.npz", **store)
        for variant, fams in (("classical", B.HANDCRAFTED), ("deep", ["ResNet50"]), ("all", B.HANDCRAFTED + ["ResNet50"])):
            b = B.OUT / f"{d}_{variant}"
            b.mkdir(exist_ok=True)
            np.savez(b / "descriptors.npz",
                     train_descriptors=np.concatenate([store[f"xtr_{f}"] for f in fams], 1).astype(np.float64), train_labels=ytr,
                     test_descriptors=np.concatenate([store[f"xte_{f}"] for f in fams], 1).astype(np.float64), test_labels=yte)
        print(f"{d}: done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
