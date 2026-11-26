#!/usr/bin/env python3
"""Memo 22: bundles of the held-back datasets, in one format. No selector and no classifier is run here: this only
formats the data, fixes the splits, and writes a manifest with checksums. Run it from this folder (tools/), never from
the raw/ folder of downloaded files.

Numerical (10; scikit-feature .mat files in ../raw/<name>/, GLA-BRA-180 from the authors' PhD archive copy):
  X, y (classes renumbered 0..C-1), 5 replicates: stratified 50/50 TRAIN / TEST splits (seed 100 + r); no groups.
Colour texture (from results/bank, the bank of bank_classical.py / bank_heldback.py), one bundle per descriptor set as
in the development test bed (classical = 10 handcrafted families, 13,011; lbp = LBP riu2 alone, 114; resnet = 2,048):
  the official split as the single replicate (TC13 000, NewBarkTex 000, STex 000, ALOT train / dev+test).
  Groups (whole groups stay in one CV fold inside TRAIN): NewBarkTex = the source image (4 consecutive tiles);
  TC13, STex, ALOT have one source image per class or no group information: no groups.
Output: ../data/<name>.npz and ../data/MANIFEST.json. Usage: make_bundles.py [names...]"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
HB = HERE.parent
PB = HB.parent
ROOT = PB.parent
RAW, OUT = HB / "raw", HB / "data"
BANK = PB / "results/bank"
FAMS = ["LBP", "CLBP", "LTP", "OCLBP", "LPQ", "BSIF", "MRELBP", "GLCM", "Gabor", "Color"]
DESC = {"classical": FAMS, "lbp": ["LBP"], "resnet": ["ResNet50"]}
NUMERICAL = {"gisette": "gisette", "Prostate_GE": "Prostate_GE", "SMK_CAN_187": "SMK_CAN_187", "CLL_SUB_111": "CLL_SUB_111",
             "GLA-BRA-180": "GLA-BRA-180", "warpPIE10P": "warpPIE10P", "Carcinom": "Carcinom", "Yale": "Yale",
             "COIL20": "COIL20", "ORL": "ORL"}
TEXTURE = {"TC13": "datasets/Outex/000/train.txt", "NB": "datasets/NewBarkTex/000/train.txt", "STEX": None, "ALOT": None}
N_REPS_NUM = 5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stratified_halves(y, seed):
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        tr[idx[:len(idx) // 2]] = True
    return np.flatnonzero(tr), np.flatnonzero(~tr)


def numerical(name):
    f = RAW / name / f"{NUMERICAL[name]}.mat"
    m = loadmat(f)
    X = np.asarray(m["X"], np.float64)
    _, y = np.unique(np.asarray(m["Y"]).ravel(), return_inverse=True)
    out = {"X": X, "y": y.astype(np.int64), "n_reps": np.array(N_REPS_NUM)}
    for r in range(N_REPS_NUM):
        out[f"tr_{r}"], out[f"te_{r}"] = stratified_halves(y, 100 + r)
    np.savez_compressed(OUT / f"{name}.npz", **out)
    return {"kind": "numerical", "source": str(f.relative_to(ROOT)), "sha256": sha256(f), "shape": list(X.shape),
            "classes": int(y.max() + 1), "class_sizes": [int(v) for v in np.bincount(y)], "replicates": N_REPS_NUM,
            "split": "stratified 50/50, seed 100 + r", "groups": None}


def texture(name):
    f = BANK / f"{name}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    ytr, yte = z["ytr"].astype(np.int64), z["yte"].astype(np.int64)
    y = np.concatenate([ytr, yte])
    groups = None
    if name == "NB":                                    # the 4 tiles of a source image are consecutive files
        names = [ln.split()[0] for ln in (ROOT / TEXTURE["NB"]).read_text().splitlines()[1:] if ln.strip()]
        assert len(names) == len(ytr), "NewBarkTex: split file and bank differ"
        gtr = np.array([int(Path(s).stem) // 4 for s in names])
        for g in np.unique(gtr):                         # one class per source image
            assert len(np.unique(ytr[gtr == g])) == 1
        groups = np.concatenate([gtr, -1 - np.arange(len(yte))])   # TEST rows: no group needed (never in CV)
    info = {}
    for desc, fams in DESC.items():
        X = np.vstack([np.concatenate([z[f"xtr_{k}"] for k in fams], 1), np.concatenate([z[f"xte_{k}"] for k in fams], 1)])
        fam = np.concatenate([[k] * z[f"xtr_{k}"].shape[1] for k in fams])
        out = {"X": X.astype(np.float64), "y": y, "fam": fam, "n_reps": np.array(1),
               "tr_0": np.arange(len(ytr)), "te_0": len(ytr) + np.arange(len(yte))}
        if groups is not None:
            out["groups"] = groups
        np.savez_compressed(OUT / f"{name}_{desc}.npz", **out)
        info[desc] = list(X.shape)
    return {"kind": "texture", "source": str(f.relative_to(ROOT)), "sha256": sha256(f), "shapes": info,
            "classes": int(y.max() + 1), "train": int(len(ytr)), "test": int(len(yte)), "replicates": 1,
            "split": "official", "groups": "source image (4 tiles)" if groups is not None else None}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf = OUT / "MANIFEST.json"
    man = json.loads(mf.read_text()) if mf.exists() else {}
    names = sys.argv[1:] or list(NUMERICAL) + list(TEXTURE)
    for n in names:
        info = numerical(n) if n in NUMERICAL else texture(n)
        if info is None:
            print(f"{n}: bank not computed yet, skipped")
            continue
        man[n] = info
        print(n, {k: v for k, v in info.items() if k in ("shape", "shapes", "classes", "train", "test", "replicates", "groups")})
    mf.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
