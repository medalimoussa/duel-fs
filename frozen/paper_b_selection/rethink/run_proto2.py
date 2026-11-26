#!/usr/bin/env python3
"""Rethink 2026-11, second prototype pass (development data only, TRAIN only): closed-form pairwise error criteria matched
to a DISTANCE readout on standardized features (1-NN, nearest mean). No cross-validation, no whitening.

For a class pair (i, j) and a feature set S, with delta = mu_i - mu_j and Sigma the within-class covariance (both
restricted to S, in the standardized units the readout uses):
  N = ||delta||^2          the expected excess of an other-class squared distance over a same-class one
  Q = delta' Sigma delta   the noise along the direction of the means
  F = ||Sigma||_F^2        the noise of a squared distance itself (it grows with every feature, relevant or not, and faster
                           when the features' within-class variations are correlated)
  ephi: z = N / (2 sqrt(Q))              error of the Euclidean nearest-mean rule for Gaussian classes, Phi(-z)
  tphi: z = N / sqrt(12 F + 8 Q)         probability that a random other-class point is nearer than a random same-class
                                         point (x, x' ~ class i; x'' ~ class j; normal approximation of
                                         ||x - x''||^2 - ||x - x'||^2, whose mean is N and variance 12 F + 8 Q)
The criterion is the mean over class pairs of Phi(-kappa z): lower is better. Unlike Pillai's trace it can rise when a
feature is added, so it has a minimum along the path.

Orders go to proto2.npz (hist_<name>: the criterion after each step; stop_<name>: its minimum) and their curves on A and B
to proto2_eval.npz, in the format of run_proto.py.

Usage: run_proto2.py --cfg KTH:classical --rep 0"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engines as E  # noqa: E402
import run_rethink as RR  # noqa: E402
import run_proto as RP  # noqa: E402

DEV, F64 = E.DEV, torch.float64


class PairSweep:
    """Incremental state of N, Q (per class pair) and F for the selected set, and, for every candidate f at once,
    v[pair, f] = sum_{s in S} Sigma_fs delta_s and q[f] = sum_{s in S} Sigma_fs^2, so that adding f gives
    N + delta_f^2,  Q + 2 delta_f v_f + delta_f^2 Sigma_ff,  F + 2 q_f + Sigma_ff^2."""

    def __init__(self, x, y, chunk_bytes=4e8):
        X = E.t64(x)
        n, d = X.shape
        y = np.asarray(y)
        C = int(y.max()) + 1
        yt = torch.as_tensor(y, device=DEV)
        oh = torch.zeros(n, C, dtype=F64, device=DEV)
        oh[torch.arange(n, device=DEV), yt] = 1.0
        M = (oh.T @ X) / oh.sum(0)[:, None]
        self.Xc = X - M[yt]
        self.dof = float(max(n - C, 1))
        self.sig = (self.Xc ** 2).sum(0) / self.dof
        iu, ju = torch.triu_indices(C, C, 1, device=DEV)
        self.delta = M[iu] - M[ju]                                               # (pairs, d)
        self.P, self.d = self.delta.shape
        self.N = torch.zeros(self.P, dtype=F64, device=DEV)
        self.Q = torch.zeros(self.P, dtype=F64, device=DEV)
        self.F = 0.0
        self.v = torch.zeros(self.P, d, dtype=F64, device=DEV)
        self.q = torch.zeros(d, dtype=F64, device=DEV)
        self.mask = self.sig < 1e-10                                             # constant features never enter
        self.selected = []
        self.step = max(1, int(chunk_bytes / (self.P * 8 * 5)))

    @staticmethod
    def _z(kind, N, Q, F):
        if kind == "ephi":
            return N / (2.0 * Q.clamp_min(0).sqrt()).clamp_min(1e-12)
        return N / (12.0 * F + 8.0 * Q.clamp_min(0)).sqrt().clamp_min(1e-12)

    def value(self, kind, kappa=1.0):
        """The criterion of the selected set."""
        F = torch.as_tensor(self.F, dtype=F64, device=DEV)
        return float(torch.special.ndtr(-kappa * self._z(kind, self.N, self.Q, F)).mean())

    def values(self, kind, kappa=1.0):
        """The criterion after adding each candidate (lower is better); +inf for selected and constant features."""
        out = torch.empty(self.d, dtype=F64, device=DEV)
        for s in range(0, self.d, self.step):
            f = slice(s, min(s + self.step, self.d))
            dl = self.delta[:, f]
            d2 = dl ** 2
            Nn = self.N[:, None] + d2
            Qn = self.Q[:, None] + 2.0 * dl * self.v[:, f] + d2 * self.sig[f][None, :]
            Fn = (self.F + 2.0 * self.q[f] + self.sig[f] ** 2)[None, :]
            out[f] = torch.special.ndtr(-kappa * self._z(kind, Nn, Qn, Fn)).mean(0)
        out[self.mask] = float("inf")
        return out

    def add(self, j):
        j = int(j)
        c = (self.Xc.T @ self.Xc[:, j]) / self.dof                               # column j of Sigma
        dj = self.delta[:, j].clone()
        self.Q += 2.0 * dj * self.v[:, j] + dj ** 2 * self.sig[j]
        self.N += dj ** 2
        self.F += float(2.0 * self.q[j] + self.sig[j] ** 2)
        self.v += dj[:, None] * c[None, :]
        self.q += c ** 2
        self.mask[j] = True
        self.selected.append(j)


def greedy_pair(sw, kind, k, kappa=1.0):
    order, hist = [], []
    for _ in range(k):
        val = sw.values(kind, kappa)
        j = int(torch.argmin(val))
        if not np.isfinite(float(val[j])):
            break
        sw.add(j)
        order.append(j)
        hist.append(float(val[j]))
    return order, np.array(hist)


VARIANTS = {"g_ephi": ("ephi", 1.0), "g_tphi": ("tphi", 1.0), "g_tphi3": ("tphi", 3.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--rep", type=int, required=True)
    a = ap.parse_args()
    R = RR.Rep(a.cfg, a.rep)
    fo, fe = R.dir / "proto2.npz", R.dir / "proto2_eval.npz"
    orders = dict(np.load(fo)) if fo.exists() else {}
    have = dict(np.load(fe)) if fe.exists() else {}
    for name, (kind, kappa) in VARIANTS.items():
        if name in orders:
            continue
        t0 = time.time()
        sw = PairSweep(R.xt, R.yt)
        o, h = greedy_pair(sw, kind, R.Ks, kappa)
        orders[name] = np.asarray(o, np.int64); orders["hist_" + name] = h
        orders["stop_" + name] = np.array(int(np.argmin(h)) + 1)
        RR.log(R, f"proto2 {name}: {len(o)} features, criterion {h[0]:.4f} -> {h[-1]:.4f}, minimum at n = {int(orders['stop_' + name])} ({time.time() - t0:.0f} s)")
        del sw
        E.free()
    orders["code"] = np.array(RR.code_hash())
    np.savez(fo, **orders)
    for name, o in orders.items():
        if name.startswith(("stop_", "hist_")) or name == "code" or f"cur_{name}" in have:
            continue
        cur = RP.evaluate(R, name, o, have)
        RR.log(R, f"proto2 eval {name}: nn A/B {cur[0, -1] * 100:.1f}/{cur[1, -1] * 100:.1f}, ridge LDA A/B {cur[2, -1] * 100:.1f}/{cur[3, -1] * 100:.1f} at n = {len(o)}")
    np.savez_compressed(fe, **have)


if __name__ == "__main__":
    main()
