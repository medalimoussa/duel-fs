#!/usr/bin/env python3
"""Rethink 2026-11: development datasets and their TRAIN / A / B replicates (protocol: 00_protocol_2026-11-10.md).

load(cfg) returns a dict:
  X (n, d) float64 raw features, y (n,) labels 0..C-1, groups (n,) or None, fam (d,) family name per feature,
  reps: list of (train_idx, a_idx, b_idx). Groups are never shared between the three parts.
Image configs are "<SET>:<descriptor>" with SET in KTH, KATHER, USP and descriptor in classical (13,011 dims), lbp (114),
resnet (2,048). Numerical configs: mfeat, isolet, har, madelon, lung, tox171 (files of rethink/data)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ.get("DUELFS_DEV_ROOT", "DUELFS_DEV_ROOT-is-not-set"))
PB = ROOT / "paper_b_selection"
FAMS = ["LBP", "CLBP", "LTP", "OCLBP", "LPQ", "BSIF", "MRELBP", "GLCM", "Gabor", "Color"]
DESC = {"classical": FAMS, "lbp": ["LBP"], "resnet": ["ResNet50"]}
IMAGE_SETS = ("KTH", "KATHER", "USP")
TABULAR = ("mfeat", "isolet", "har", "madelon", "lung", "tox171")
N_REPS = {"KTH": 4, "KATHER": 5, "USP": 3, "mfeat": 3, "isolet": 3, "har": 3, "madelon": 3, "lung": 5, "tox171": 5}
ALL_CONFIGS = [f"{s}:{d}" for s in IMAGE_SETS for d in DESC] + list(TABULAR)


def _cat(z, prefix, fams):
    x = np.concatenate([z[f"{prefix}{f}"] for f in fams], 1).astype(np.float64)
    fam = np.concatenate([[f] * z[f"{prefix}{f}"].shape[1] for f in fams])
    return x, fam


def _stratified3(y, seed, frac=(0.5, 0.25, 0.25)):
    """Stratified TRAIN / A / B row split; every class keeps at least one TRAIN row."""
    rng = np.random.default_rng(seed)
    part = np.zeros(len(y), np.int64)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr = max(1, int(round(frac[0] * len(idx))))
        n_a = int(round((len(idx) - n_tr) * frac[1] / (frac[1] + frac[2])))
        part[idx[n_tr:n_tr + n_a]] = 1
        part[idx[n_tr + n_a:]] = 2
    return [np.flatnonzero(part == k) for k in range(3)]


def _group3(groups, seed, frac=(0.6, 0.2, 0.2)):
    """Random split of whole groups into TRAIN / A / B."""
    rng = np.random.default_rng(seed)
    g = rng.permutation(np.unique(groups))
    n_tr = int(round(frac[0] * len(g)))
    n_a = int(round((len(g) - n_tr) / 2))
    sets = [g[:n_tr], g[n_tr:n_tr + n_a], g[n_tr + n_a:]]
    return [np.flatnonzero(np.isin(groups, s)) for s in sets]


def load(cfg):
    name, _, desc = cfg.partition(":")
    out = {"cfg": cfg, "name": name}
    if name == "KTH":
        z = np.load(PB / "results/bank/KTH.npz")
        xtr, fam = _cat(z, "xtr_", DESC[desc])
        xte, _ = _cat(z, "xte_", DESC[desc])
        g = np.load(PB / "kth_ranking_check/kth_train_groups.npz")["groups"]
        groups = np.concatenate([g + 1, np.zeros(len(z["yte"]), np.int64)])            # 0 = sample a, 1-3 = b, c, d
        out.update(X=np.vstack([xtr, xte]), y=np.concatenate([z["ytr"], z["yte"]]).astype(np.int64), groups=groups, fam=fam)
        out["reps"] = [(np.flatnonzero((groups != r) & (groups != (r + 1) % 4)), np.flatnonzero(groups == r),
                        np.flatnonzero(groups == (r + 1) % 4)) for r in range(4)]
        out["fold_of"] = groups                                                        # CV folds inside TRAIN = physical samples
    elif name == "KATHER":
        z = np.load(PB / "pilot_c1/banks/kather_clean.npz")
        x, fam = _cat(z, "x_", DESC[desc])
        slide = z["slide"].astype(np.int64)
        pair = (slide - 1) // 2
        out.update(X=x, y=z["y"].astype(np.int64), groups=slide, fam=fam)
        out["reps"] = [(np.flatnonzero((pair != r) & (pair != (r + 1) % 5)), np.flatnonzero(pair == r),
                        np.flatnonzero(pair == (r + 1) % 5)) for r in range(5)]
        out["fold_of"] = pair                                                          # CV folds inside TRAIN = slide pairs
    elif name == "USP":
        z = np.load(PB / "results/bank/USP.npz")
        xtr, fam = _cat(z, "xtr_", DESC[desc])
        xte, _ = _cat(z, "xte_", DESC[desc])
        ytr, yte = z["ytr"].astype(np.int64), z["yte"].astype(np.int64)
        out.update(X=np.vstack([xtr, xte]), y=np.concatenate([ytr, yte]), groups=None, fam=fam)
        reps = []
        for r in range(3):
            rng = np.random.default_rng(100 + r)
            half = np.zeros(len(yte), bool)
            for c in np.unique(yte):
                idx = rng.permutation(np.flatnonzero(yte == c))
                half[idx[:len(idx) // 2]] = True
            reps.append((np.arange(len(ytr)), len(ytr) + np.flatnonzero(half), len(ytr) + np.flatnonzero(~half)))
        out["reps"] = reps
        out["fold_of"] = None
    elif name in TABULAR:
        z = np.load(PB / f"rethink/data/{name}.npz", allow_pickle=False)
        x, y = z["X"].astype(np.float64), z["y"].astype(np.int64)
        groups = z["groups"].astype(np.int64) if "groups" in z.files else None
        fam = z["fam"] if "fam" in z.files else np.array(["all"] * x.shape[1])
        out.update(X=x, y=y, groups=groups, fam=fam)
        if groups is None:
            out["reps"] = [tuple(_stratified3(y, 200 + r)) for r in range(N_REPS[name])]
        else:
            out["reps"] = [tuple(_group3(groups, 200 + r)) for r in range(N_REPS[name])]
        out["fold_of"] = None
    else:
        raise ValueError(cfg)
    return out


def cv_folds(D, train, seed=0, k=5):
    """Fold id of every TRAIN row: (group folds, random folds). Group folds are whole groups (at most k folds); without
    groups both are the same stratified random folds."""
    y = D["y"][train]
    rng = np.random.default_rng(seed)
    rnd = np.zeros(len(train), np.int64)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        rnd[idx] = np.arange(len(idx)) % k
    if D["groups"] is None:
        return rnd, rnd
    unit = D["fold_of"][train] if D.get("fold_of") is not None else D["groups"][train]
    ids = np.unique(unit)
    if len(ids) <= k:
        grp = np.searchsorted(ids, unit)
    else:
        grp = (rng.permutation(len(ids)) % k)[np.searchsorted(ids, unit)]
    return grp, rnd
