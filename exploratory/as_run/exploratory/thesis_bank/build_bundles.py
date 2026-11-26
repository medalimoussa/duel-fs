#!/usr/bin/env python3
"""The thesis bank (PLAN.md, part C): bundles built from the features extracted for the thesis of M. Alimoussa (2021-2022).

Source (read-only): <repo>/Combinaison/Results/<dataset>/Data/X{train,test}_Combinedn_c_11.csv = the 19,695 features of
the hybrid descriptor of Alimoussa et al. (J. Imaging 2022): co-occurrence (RSCCM, Haralick) and LBP (EOCLBP) features in
five colour spaces, written by Combinaison/Code/Combining_and_classification_percolorspace.m.
Labels: the rows are ordered by class with the same number of images per class (checked against the label files that
exist: Combinaison/Results/NewBarkTex/Data/Y*.csv and Code PhD/FS/Code/<dataset>/Ytrain.csv).

Check before use: the thesis code saved the accuracy of the 1-NN on all the features, before and after standardisation
(Results/<dataset>/KNN/B_Combined_11.csv and A_Combined11.csv; MATLAB fitcknn, Euclidean distance; standardisation
with the TRAIN mean and population standard deviation; columns that become NaN removed). verify() recomputes both.

Writes thesis_hb/data/<BUNDLE>.npz in the format of the registered bundles (X = TRAIN rows then TEST rows, 32-bit
floats, non-finite values set to 0; y from 0; tr_0, te_0; n_reps = 1) and thesis_bank/verify.log."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "Combinaison" / "Results"
OUT = HERE.parent / "thesis_hb" / "data"
# bundle name -> (folder, images per class in TRAIN and in TEST)
SETS = {"TC13_thesis": ("outex", 10), "NB_thesis": ("NewBarkTex", 136), "STEX_thesis": ("Stex", 8),
        "USP_thesis": ("USPtex", 6), "PARQUET_thesis": ("Paquet", 3), "NB2_thesis": ("NewBarkTex2", 34)}
LOG = []


def say(msg):
    print(msg, flush=True)
    LOG.append(msg)


def read(f):
    return pd.read_csv(f, header=None, dtype=np.float64, na_values=["NaN", "Inf", "-Inf"], float_precision="high").to_numpy()


def knn_l2(xtr, ytr, xte, yte):
    """1-NN, Euclidean distance, first minimum (64-bit)."""
    d2 = (xte ** 2).sum(1)[:, None] + (xtr ** 2).sum(1)[None, :] - 2 * xte @ xtr.T
    return float((ytr[np.argmin(d2, 1)] == yte).mean()) * 100


def verify(name, folder, xtr, xte, y):
    """Recomputes the two accuracies saved by the thesis code. xtr, xte: as read (non-finite kept as nan)."""
    b_saved = float(open(SRC / folder / "KNN" / "B_Combined_11.csv").read().strip())
    a_saved = float(open(SRC / folder / "KNN" / "A_Combined11.csv").read().strip())
    bad = int((~np.isfinite(xtr)).sum()), int((~np.isfinite(xte)).sum())
    t, s = np.nan_to_num(xtr, nan=0.0), np.nan_to_num(xte, nan=0.0)
    b = knn_l2(t, y, s, y)
    m, sd = t.mean(0), t.std(0)
    keep = sd > 0
    a = knn_l2((t[:, keep] - m[keep]) / sd[keep], y, (s[:, keep] - m[keep]) / sd[keep], y)
    ok = abs(b - b_saved) < 0.011 and abs(a - a_saved) < 0.011
    say(f"{name:15s} rows {xtr.shape[0]}/{xte.shape[0]} features {xtr.shape[1]} classes {len(np.unique(y))} | non-finite train/test {bad[0]}/{bad[1]} | "
        f"constant TRAIN columns {int((~keep).sum())} | raw: {b:.2f} (saved {b_saved}) | standardised: {a:.2f} (saved {a_saved}) | "
        f"{'REPRODUCED' if ok else 'DIFFERENT'}")
    return ok


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:]
    for name, (folder, per) in SETS.items():
        if only and name not in only:
            continue
        t0 = time.time()
        xtr = read(SRC / folder / "Data" / "Xtrain_Combinedn_c_11.csv")
        xte = read(SRC / folder / "Data" / "Xtest_Combinedn_c_11.csv")
        assert xtr.shape == xte.shape and xtr.shape[1] == 19695 and xtr.shape[0] % per == 0, (name, xtr.shape, xte.shape)
        y = np.repeat(np.arange(xtr.shape[0] // per), per)
        ok = verify(name, folder, xtr, xte, y)
        X = np.nan_to_num(np.concatenate([xtr, xte]), nan=0.0).astype(np.float32)
        n = len(y)
        np.savez(OUT / f"{name}.npz", X=X, y=np.concatenate([y, y]).astype(np.int64), tr_0=np.arange(n), te_0=np.arange(n, 2 * n),
                 n_reps=np.array(1), reproduced=np.array(ok))
        say(f"   written {name}.npz ({time.time() - t0:.0f} s)")
    (HERE / "verify.log").write_text("\n".join(LOG) + "\n")
