#!/usr/bin/env python3
"""Redundancy of the thesis bank and, for comparison, of the three registered banks of Outex-TC13 (descriptive; PLAN.md,
record of 2026-11-20 22:10). On the TRAIN part, z-scored: constant columns; columns equal to an earlier column; groups
= connected components of |Pearson correlation| >= 0.95 among the non-constant columns (the clusters of CSFS).
Writes THESIS_BANK_REDUNDANCY.txt."""
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

X = Path(__file__).resolve().parent.parent
SETS = [("thesis_hb/data/TC13_thesis.npz", "Outex-TC13, thesis bank"), ("thesis_hb/data/NB_thesis.npz", "NewBarkTex, thesis bank"),
        ("thesis_hb/data/NB2_thesis.npz", "NewBarkTex2, thesis bank"), ("thesis_hb/data/USP_thesis.npz", "USPtex, thesis bank"),
        ("thesis_hb/data/STEX_thesis.npz", "STex, thesis bank"), ("thesis_hb/data/PARQUET_thesis.npz", "Parquet, thesis bank"),
        ("../heldback/data/TC13_classical.npz", "Outex-TC13, handcrafted bank"), ("../heldback/data/TC13_resnet.npz", "Outex-TC13, ResNet-50 bank"),
        ("../heldback/data/TC13_lbp.npz", "Outex-TC13, LBP bank")]
out = ["Redundancy on the TRAIN part (z-scored). dup = columns equal to an earlier column; groups = connected components of |rho| >= 0.95",
       f"{'bank':30s} {'d':>6s} {'const':>6s} {'dup':>6s} {'groups':>7s} {'groups/d':>9s} {'largest':>8s} {'in groups of 2+':>16s}"]
for f, title in SETS:
    z = np.load(X / f)
    x = z["X"][z["tr_0"]].astype(np.float64)
    d = x.shape[1]
    sd = x.std(0)
    ok = sd > 1e-8
    xs = (x[:, ok] - x[:, ok].mean(0)) / sd[ok]
    _, first = np.unique(np.ascontiguousarray(x[:, ok].T), axis=0, return_index=True)
    dup = int(ok.sum() - len(first))
    c = np.abs((xs.T.astype(np.float32) @ xs.astype(np.float32)) / len(xs))
    adj = c >= 0.95
    np.fill_diagonal(adj, False)
    k, lab = connected_components(csr_matrix(adj), directed=False)
    size = np.bincount(lab)
    out.append(f"{title:30s} {d:6d} {int((~ok).sum()):6d} {dup:6d} {k:7d} {k / ok.sum():9.3f} {int(size.max()):8d} {100 * float((size[lab] >= 2).mean()):15.1f}%")
    print(out[-1], flush=True)
    del c, adj
(X / "THESIS_BANK_REDUNDANCY.txt").write_text("\n".join(out) + "\n")
