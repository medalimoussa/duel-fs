#!/usr/bin/env python3
"""Paper B tournament (2026-11-12): the swappable parts of Soft-CSFS, compared on the development test bed.

Rules (memo 15_tournament_menu.md): a selector sees TRAIN only; every decision of the tournament is read on test part A with
the L1 1-NN (z-scored features); part B is NOT read by this file. All scores are statistics of TRAIN (filters): no
classifier is run during selection. Only original features are selected (no merged features).

A variant is a dict of parts, see DEFAULT. Results: out/<config>/r<rep>/<variant>.npz with the selected sets at 5, 10, 20,
40 and 60 features and their accuracy on A.

Usage:  tourney.py run   <variant> [...] [--cfg KTH:lbp ...]      (variants may be shell-style patterns, e.g. 'r1_*')
        tourney.py board <variant> [...] [--ref ref_soft] [--by]  ('--by' adds the per-dataset scores)
        tourney.py list
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import digamma, polygamma
from scipy.stats import norm, rankdata, wilcoxon

HERE = Path(__file__).resolve().parent
PB = HERE.parent
for p in (PB / "rethink", PB / "code"):
    pass
from . import data as DATA  # noqa: E402
from . import engines as E  # noqa: E402
from . import fsb  # noqa: E402
from . import run_rethink as RR  # noqa: E402
from .l1_readout import l1_acc  # noqa: E402
from .run_proto2 import PairSweep  # noqa: E402

DEV, F64 = E.DEV, torch.float64
GPU_CAP = float(os.environ.get("TOURNEY_GPU_CAP", 2.4e9))     # bytes this process may take on the GPU; the rest stays free
                                                               # for the other jobs of the machine
if DEV == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP / torch.cuda.get_device_properties(0).total_memory))
OUT = DATA.PB / "tournament" / "out"
NS = (5, 10, 20, 40, 60)
KMAX = 60

DEFAULT = dict(
    score="pair",      # pair (evidence per class pair) | trace (Pillai gain, SFS) | tphi (distance form) | ref (stored order)
    view="lin",        # lin (class means, pooled variance) | het (class means and class variances / correlations)
    nu0=10.0,          # het: weight of the pooled covariance, in rows (class share = (n_c - 1) / (n_c - 1 + nu0)); "eb" = estimated
    cond="set",        # how a candidate is judged against the selected features:
                       #   alone | set | min1 | mean1 | mm1 | blend | gmean | minas | min1s | blend1
                       #   rankas: the ranks of the candidates under 'alone' and under 'set' are added (rank fusion)
                       #   dist: the distance form of memo 14 (error of a nearest-neighbour triplet; every added feature
                       #         also adds distance noise, so a gain can be negative)
                       #   edc: the separation of a classifier that compares PLAIN distances to the class means (memo 19,
                       #        item A): D_E = (sum of squared mean differences)^2 / (delta' Sigma delta), Sigma = pooled
                       #        within-class covariance, not shrunk; no constant, no matrix inverse
                       #   het view only: hx (mean part: min over the selected; covariance part: mean over the selected),
                       #   hxs (covariance part: second-order sum), hxm (covariance part: best partner), hx3,
                       #   hxi / hxia / hxis: class means + class-dependent CORRELATION with a selected partner only
                       #   (best partner / mean / sum); the class variances alone are not counted as evidence
    mean="het",        # het view, hx* rules: metric of the class-mean part: het (covariance of the two classes) | lin (pooled)
    inter="none",      # partner term added to any rule: what the candidate shows TOGETHER with one selected feature through
                       #   a correlation that differs between the two classes: none | max (best partner) | mean | sum
    ikappa=1.0,        # the partner term counts beyond ikappa x its expected value under equal class correlations
    itol=False,        # the partner term is multiplied by the share of the candidate that the selected set does not explain
    alpha=0.5,         # weight of 'alone' in blend / blend1
    gamma=0.0,         # shrinkage of the within-class correlations towards 0 in 'set' (0 = none, 1 = features alone);
                       #   "lw" = the analytic intensity of Schaefer & Strimmer (2005) for the correlation matrix
    nn=0,              # 'set' restricted, for every candidate, to its nn most correlated selected features (0 = all of them)
    xform="none",      # transform of the features seen by the selector only: none | rank (normal scores of the ranks)
    sat="phi",         # saturation per class pair: phi | jm | none | log (geometric mean of the pair distances)
    agg="mean",        # mean over pairs | class (per class: 1 - prod over rivals of (1 - pair error))
    q=1.0,             # power on the pair errors before the mean (q > 1 stresses the confused pairs)
    est="plug",        # plug (in-sample) | unb (unbiased: cross products over group folds, or the analytic correction)
                       #   | minf (grouped data: the class difference of the group fold where it is smallest)
    red="none",        # redundancy device on the candidate scores: none | soft | mult1 | multR
    lam=0.25,          # weight of the correlation penalty in 'soft'
    power=1.0,         # exponent of the diversity factor in mult1 / multR
    corr="total",      # correlation used by soft / mult1: total | within
    tol=0.0,           # candidates explained at more than 1 - tol by the selected set are excluded (0 = off)
    clus=None,         # (tau, cap): leader clusters of |rho| >= tau, at most cap features per cluster
    norm=False,        # min-max the scores over the candidates before the redundancy device (Soft-CSFS does)
    search="fwd",      # fwd | sffs | lr
    l=2, r=1,          # plus-l minus-r
    ridge=1e-3,
    mix=1.0,           # score "jmc" (jm.py): weight of the pooled matrix in each class covariance (1 = pooled only)
    ps_mode="cons",    # search "ps" (pairstart.py): cons = the better own gain + partner term; sum = both own gains
    ps_check="none",   # search "ps": "cv" = a pair is started only if the cross-validated 1-NN on TRAIN prefers it
    ps_screen="exact", # search "ps": exact = every feature pair scored (P d^2); fast = closed-form pre-screen, exact score
                       #   on the 10,000 best pairs only (memo 19, item C)
    skip="abs",        # which class pairs are left out of the sums, for speed:
                       #   abs: a pair beyond DSAT is skipped for good (the tournament; when every pair is beyond DSAT all
                       #        scores are 0 and the list is completed in index order: finding I1 of the review of memo 16)
                       #   rel: a pair is skipped only while its error is below SKIP_REL x the largest pair error, and the
                       #        partner sums are kept up to date on every pair (v1: the method exactly as it is written)
)


# ----------------------------------------------------------------------------- statistics of TRAIN
def trigamma_inv(x):
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(60):
        tri = float(polygamma(1, y))
        dif = tri * (1.0 - tri / x) / float(polygamma(2, y))
        y += dif
        if -dif / y < 1e-10:
            break
    return y


def eb_nu0(vraw, pooled, nu):
    """Prior degrees of freedom of the class variances around the pooled variance: method of moments on the log
    variances (Smyth 2004). inf = the classes share one variance as far as the data can tell."""
    okc = nu >= 2
    if int(okc.sum()) < 2:
        return float("inf")
    v, n = vraw[okc], nu[okc].cpu().numpy()
    okf = (pooled > 1e-8) & (v.min(0).values > 1e-12)
    if int(okf.sum()) < 1:
        return float("inf")
    z = torch.log(v[:, okf]).cpu().numpy() - digamma(n / 2)[:, None] + np.log(n / 2)[:, None]
    t = float(z.var(0, ddof=1).mean() - polygamma(1, n / 2).mean())
    return float("inf") if t <= 1e-6 else 2.0 * trigamma_inv(t)


class Stats:
    """Class means, pooled and per-class within variances, class means per fold. x is z-scored with TRAIN statistics."""

    def __init__(self, x, y, fold=None, grouped=False, ridge=1e-3):
        X = E.t64(x)
        n, d = X.shape
        y = np.asarray(y)
        self.C = C = int(y.max()) + 1
        self.yt = torch.as_tensor(y, device=DEV)
        self.oh = E._onehot(y, C)
        self.nc = self.oh.sum(0)
        self.M = (self.oh.T @ X) / self.nc[:, None]
        self.X, self.Xc = X, X - self.M[self.yt]
        self.n, self.d, self.ridge, self.grouped = n, d, ridge, grouped
        self.dof = float(max(n - C, 1))
        self.raw = (self.Xc ** 2).sum(0) / self.dof
        self.dead = self.raw < 1e-10
        self.sig = self.raw + ridge
        self.iu, self.ju = torch.triu_indices(C, C, 1, device=DEV)
        self.P = int(len(self.iu))
        self.qn = (1.0 / self.nc)[self.iu] + (1.0 / self.nc)[self.ju]
        self.MF = self.pres = None
        if fold is not None and grouped:                       # class means per group fold, for the cross products
            ids, inv = np.unique(np.asarray(fold), return_inverse=True)
            cell = E._onehot(inv * C + y, len(ids) * C)        # (n, folds * C)
            cnt = cell.sum(0).reshape(len(ids), C)
            self.MF = ((cell.T @ X).reshape(len(ids), C, d)) / cnt.clamp_min(1)[:, :, None]
            self.pres = cnt > 0
        self._V = None
        self.nu0 = None

    def het(self, nu0=None):
        """Per-class variances, shrunk towards the pooled variance with the prior weight nu0 (rows; "eb" = estimated)."""
        if self._V is None:
            nu = (self.nc - 1).clamp_min(0)
            vraw = (self.oh.T @ self.Xc ** 2) / nu.clamp_min(1)[:, None]
            self.nu0 = eb_nu0(vraw, self.raw, nu) if nu0 in (None, "eb") else float(nu0)
            self.lamc = torch.ones_like(nu) if not np.isfinite(self.nu0) else self.nu0 / (self.nu0 + nu)
            self.nu = nu
            self._V = (1 - self.lamc)[:, None] * vraw + self.lamc[:, None] * self.raw[None, :] + self.ridge
        return self._V

    def sub(self, cols):
        """The same statistics restricted to a few features (used to re-evaluate a selected set after a removal)."""
        o = object.__new__(Stats)
        o.__dict__.update({k: v for k, v in self.__dict__.items() if not k.startswith("_")})
        idx = torch.as_tensor(np.asarray(cols, np.int64), device=DEV)
        for k in ("X", "Xc", "M", "raw", "dead", "sig"):
            setattr(o, k, getattr(self, k)[..., idx])
        o.MF = None if self.MF is None else self.MF[:, :, idx]
        o.d = len(cols)
        o._V = None
        if hasattr(self, "_lw"):
            o._lw = self._lw
        return o

    def lw(self):
        """Analytic shrinkage intensity of the pooled within-class correlation matrix towards the identity
        (Schaefer & Strimmer 2005): sum of the estimated variances of the correlations / sum of their squares."""
        if not hasattr(self, "_lw"):
            ok = ~self.dead
            xs = self.Xc[:, ok] / self.raw[ok].sqrt()
            n = self.dof
            a = float((xs ** 2).sum(1).pow(2).sum() - (xs ** 4).sum())                 # sum_k sum_{i != j} w_kij^2
            g = xs @ xs.T
            b = float((g ** 2).sum()) / n ** 2 - float(((xs ** 2).sum(0) / n).pow(2).sum())   # sum_{i != j} mean_k(w_kij)^2
            num = n / (n - 1) ** 3 * (a - n * b)
            den = (n / (n - 1)) ** 2 * b
            self._lw = float(min(1.0, max(0.0, num / max(den, 1e-300))))
        return self._lw

    def class_corr(self, s, nu0):
        """Correlation of every feature with feature s inside each class (C, d), shrunk towards the pooled within-class
        correlation with the weight nu0 (rows). Also the per-class variance factor of a correlation difference."""
        if not hasattr(self, "_vraw"):
            self.nu_c = (self.nc - 1).clamp_min(0)
            self._vraw = (self.oh.T @ self.Xc ** 2) / self.nu_c.clamp_min(1)[:, None]
        nu = self.nu_c
        k = (self.oh.T @ (self.Xc * self.Xc[:, s:s + 1])) / nu.clamp_min(1)[:, None]
        den = (self._vraw * self._vraw[:, s:s + 1]).sqrt()
        rw = ((self.Xc.T @ self.Xc[:, s]) / self.dof) / (self.raw * self.raw[s]).sqrt().clamp_min(1e-12)
        lam = (torch.ones_like(nu) if not np.isfinite(nu0) else nu0 / (nu0 + nu).clamp_min(1e-9)) if nu0 > 0 else torch.zeros_like(nu)
        lam = torch.where(nu < 2, torch.ones_like(lam), lam)                    # a class with fewer than 3 rows: pooled value
        r = torch.where(den > 1e-12, k / den.clamp_min(1e-12), rw[None, :].expand_as(k))
        R = ((1 - lam)[:, None] * r + lam[:, None] * rw[None, :]).clamp(-0.999, 0.999)
        R[:, s] = 0.0
        return R, (1 - lam) ** 2 / nu.clamp_min(1)

    def het_col(self, s, pooled_col):
        """Per-class covariance of every feature with feature s (same shrinkage); the entry of s itself is its variance."""
        V = self.het()
        k = (self.oh.T @ (self.Xc * self.Xc[:, s:s + 1])) / self.nu.clamp_min(1)[:, None]
        K = (1 - self.lamc)[:, None] * k + self.lamc[:, None] * pooled_col[None, :]
        K[:, s] = V[:, s]
        return K


class Resid:
    """Every feature regressed on the selected set S inside the classes (pooled within-class covariance W, ridge on the
    diagonal; gamma shrinks the off-diagonal part). Direct form: recomputed from S, so features can also be removed."""

    def __init__(self, st, gamma=0.0, nn=0):
        self.st, self.gamma, self.nn, self.S, self.cols = st, (st.lw() if gamma == "lw" else gamma), nn, [], {}
        self.refresh()

    def col(self, j):
        if j not in self.cols:
            c = (self.st.Xc.T @ self.st.Xc[:, j]) / self.st.dof * (1.0 - self.gamma)
            c[j] = self.st.sig[j]
            self.cols[j] = c
        return self.cols[j]

    def refresh(self):
        st = self.st
        if not self.S:
            self.v, self.RM, self.RMF, self.A, self.Winv = st.sig.clone(), st.M, st.MF, None, None
            return
        Cs = torch.stack([self.col(j) for j in self.S])                     # (k, d)
        if 0 < self.nn < len(self.S):
            return self._refresh_nn(Cs)
        self.Winv = torch.linalg.inv(Cs[:, self.S])
        self.A = self.Winv @ Cs
        self.v = (st.sig - (Cs * self.A).sum(0)).clamp_min(1e-12)
        self.RM = st.M - st.M[:, self.S] @ self.A
        self.RMF = None if st.MF is None else st.MF - st.MF[:, :, self.S] @ self.A

    def _refresh_nn(self, Cs):
        """Each candidate is regressed on its nn most correlated selected features only (within-class correlation)."""
        st, m = self.st, self.nn
        S = torch.tensor(self.S, device=DEV)
        rho = Cs.abs() / (st.sig[S][:, None] * st.sig[None, :]).sqrt()
        nb = torch.topk(rho, m, dim=0).indices                               # (m, d): positions in S
        Wss = Cs[:, self.S]
        Wnn = Wss[nb.T[:, :, None], nb.T[:, None, :]]                        # (d, m, m)
        c = torch.gather(Cs, 0, nb).T                                        # (d, m)
        b = torch.linalg.solve(Wnn, c[:, :, None])[:, :, 0]                  # (d, m)
        self.v = (st.sig - (c * b).sum(1)).clamp_min(1e-12)
        Ms = st.M[:, self.S]                                                 # (C, k)
        self.RM = st.M - (Ms[:, nb.T] * b[None, :, :]).sum(2)                # (C, d)
        self.RMF = None if st.MF is None else st.MF - (st.MF[:, :, self.S][:, :, nb.T] * b[None, None, :, :]).sum(3)
        self.A = self.Winv = None

    def tolerance(self):
        """Share of the within-class variance of every feature that the selected set does NOT explain (1 - R^2)."""
        return (self.v / self.st.sig).clamp(0, 1)


def psi(D, sat, exact=False):
    """Error left on a class pair whose accumulated squared distance is D.
    exact: the normal tail through erfc (torch.special.ndtr returns 0 below about -8.3, that is D > 275)."""
    if sat == "phi":
        if exact:
            return 0.5 * torch.special.erfc(D.clamp_min(0).sqrt() * 0.35355339059327373)
        return torch.special.ndtr(-0.5 * D.clamp_min(0).sqrt())
    if sat == "jm":
        return 0.5 * torch.exp(-D.clamp_min(0) / 8)
    if sat == "none":
        return -D / 8
    if sat == "log":
        return -torch.log1p(D.clamp_min(0))
    raise ValueError(sat)


DSAT = 150.0     # a class pair beyond this accumulated squared distance is separated (pair error < 1e-9) and is skipped
SKIP_REL = 1e-9  # skip="rel": a pair is skipped while its error is below this share of the largest pair error


class Pair:
    """Evidence per class pair. D[p] = squared distance accumulated on pair p by the selected features; a candidate f
    brings a gain g[p, f] that depends on the conditioning rule; its score is the decrease of the mean pair error.
    The kernels take pp, a tensor of pair indices."""

    def __init__(self, st, sp):
        self.st, self.sp, self.d = st, sp, st.d
        c = sp["cond"]
        self.need_set = c in ("set", "blend", "gmean", "minas", "min1s", "rankas") or sp["red"] == "multR" or sp["tol"] > 0 or sp["itol"]
        self.inter = c in ("hxi", "hxia", "hxis")
        self.parts = c in ("hx", "hxs", "hxm", "hx3") or self.inter
        self.need_run = c in ("min1", "mean1", "min1s", "blend1", "mm1") or self.parts
        self.run_min = c in ("min1", "min1s", "mm1") or self.parts
        self.linmean = self.parts and sp["mean"] == "lin"
        assert not self.parts or sp["view"] == "het"
        self.unb = sp["est"] == "unb"
        self.minf = sp["est"] == "minf" and st.MF is not None
        self.cross = (self.unb or self.minf) and st.MF is not None
        if sp["view"] == "het":
            st._V = None
            st.het(sp["nu0"])
        self.all = torch.arange(st.P, device=DEV)
        self.res = Resid(st, sp["gamma"], sp["nn"])
        self.reset([])

    # ------------------------------------------------------------------ state
    def reset(self, order):
        st, c = self.st, self.sp["cond"]
        self.res.S = []
        self.res.refresh()
        self.order, self.incs, self.act_at, self._dw = [], [], [], (None,)
        self.D = torch.zeros(st.P, dtype=F64, device=DEV)
        self.active = self.all
        self.mask = st.dead.clone()
        self.run = self.run2 = self.run3 = None
        full = lambda v: torch.full((st.P, st.d), v, dtype=torch.float32, device=DEV)          # noqa: E731
        if self.need_run:
            self.run = full(float("inf") if self.run_min else 0.0)       # strongest redundancy (min) or sum over the selected
            if c in ("mm1", "hxm", "hx3"):
                self.run2 = full(-float("inf"))                          # best partner (max)
            elif self.inter:
                self.run2 = full(0.0)                                    # interaction with the partners: max or sum, >= 0
            elif self.parts:
                self.run2 = full(0.0)                                    # sum of the covariance parts
            if c == "hx3":
                self.run3 = full(float("inf"))                           # strongest redundancy of the covariance part
        self.dN = torch.zeros(st.P, dtype=F64, device=DEV)               # distance form: |delta|^2, delta' Sigma delta,
        self.dQ = torch.zeros(st.P, dtype=F64, device=DEV)               # |Sigma_SS|_F^2, sum of squared covariances with S
        self.dF, self.dq = 0.0, torch.zeros(st.d, dtype=F64, device=DEV)
        self.dC = torch.zeros(0, st.d, dtype=F64, device=DEV)            # covariance rows of the selected features (k, d)
        self.dDS = torch.zeros(st.P, 0, dtype=F64, device=DEV)           # class differences on the selected features (P, k)
        if c == "edc":                                                   # edc: per pair N = |delta_S|^2, Q = delta_S' Sigma delta_S;
            self.eN = torch.zeros(st.P, dtype=F64, device=DEV)           # eW (C, d) = M_S Sigma_S. (class means on the selected
            self.eQ = torch.zeros(st.P, dtype=F64, device=DEV)           # features times their covariance rows), so that
            self.eW = torch.zeros(st.C, st.d, dtype=F64, device=DEV)     # delta_S' Sigma_S,f = eW[i, f] - eW[j, f]
        self.runI = None                                                 # partner term: max or sum over the selected
        if self.sp["inter"] != "none":                                   # (half precision on the largest configuration)
            self.runI = torch.zeros((st.P, st.d), dtype=torch.float16 if st.P * st.d > 1e8 else torch.float32, device=DEV)
        for j in order:
            self.add(j)

    def _chunks(self, pp, width=None):
        w = self.st.d if width is None else width
        e = 1 if not self.cross else self.st.MF.shape[0]
        budget = 1.6e7 if self.st.P * self.st.d < 5e7 else 4e6       # elements per temporary; small on the largest configuration
        step = max(1, int(budget // (w * e)))
        return [pp[a:a + step] for a in range(0, len(pp), step)]

    def add(self, j):
        j = int(j)
        st, c = self.st, self.sp["cond"]
        jt = torch.tensor([j], device=DEV)
        inc = torch.cat([self.gains(pp, jt)[:, 0] for pp in self._chunks(self.all, 1)])
        if c == "dist":
            cj = (st.Xc.T @ st.Xc[:, j]) / st.dof
            dj = st.M[st.iu, j] - st.M[st.ju, j]
            self.dQ = self.dQ + 2 * dj * (self.dDS @ self.dC[:, j]) + dj ** 2 * st.raw[j]
            self.dN = self.dN + dj ** 2
            self.dF += float(2 * self.dq[j] + st.raw[j] ** 2)
            self.dq = self.dq + cj ** 2
            self.dC = torch.cat([self.dC, cj[None, :]])
            self.dDS = torch.cat([self.dDS, dj[:, None]], 1)
        if c == "edc":                                                   # state after adding j (inc was computed before)
            dj = st.M[st.iu, j] - st.M[st.ju, j]
            uj = self.eW[st.iu, j] - self.eW[st.ju, j]
            self.eQ = self.eQ + 2 * dj * uj + dj ** 2 * st.sig[j]
            self.eN = self.eN + dj ** 2
            cj = (st.Xc.T @ st.Xc[:, j]) / st.dof
            cj[j] = st.sig[j]
            self.eW = self.eW + st.M[:, j:j + 1] * cj[None, :]
        self.D = self.D + inc
        self.incs.append(inc)
        self.order.append(j)
        self.mask[j] = True
        rel = self.sp["skip"] == "rel"
        if self.sp["sat"] in ("phi", "jm"):
            if rel:
                e = psi(self.D, self.sp["sat"], True)
                self.active = torch.nonzero(e >= SKIP_REL * e.max())[:, 0]
            else:
                self.active = torch.nonzero(self.D <= DSAT)[:, 0]
        if self.need_set:
            self.res.S.append(j)
            self.res.refresh()
        if self.need_run:
            ctx = self._one_ctx(j)
            for pp in self._chunks(self.active):
                if self.parts:
                    g, cv = self._one(pp, ctx, parts=True)
                    if self.inter:                             # what the pair (f, s) shows beyond the two features alone
                        cv = (cv - self._alone(pp, None, parts=True)[1]).clamp_min(0)
                    g, cv = g.to(torch.float32), cv.to(torch.float32)
                    self.run[pp] = torch.minimum(self.run[pp], g)
                    if self.inter:
                        self.run2[pp] = torch.maximum(self.run2[pp], cv) if c == "hxi" else self.run2[pp] + cv
                        continue
                    self.run2[pp] = torch.maximum(self.run2[pp], cv) if c in ("hxm", "hx3") else self.run2[pp] + cv
                    if c == "hx3":
                        self.run3[pp] = torch.minimum(self.run3[pp], cv)
                    continue
                g = self._one(pp, ctx).to(torch.float32)
                self.run[pp] = torch.minimum(self.run[pp], g) if self.run_min else self.run[pp] + g
                if c == "mm1":
                    self.run2[pp] = torch.maximum(self.run2[pp], g)
        self.act_at.append(self.active)
        if self.runI is not None:
            R, w = st.class_corr(j, self.sp["nu0"])
            for pp in self._chunks(self.all if rel else self.active):   # rel: a skipped pair can come back, keep its sums exact
                t = self._inter(pp, R, w).to(self.runI.dtype)
                self.runI[pp] = torch.maximum(self.runI[pp], t) if self.sp["inter"] == "max" else self.runI[pp] + t
        if DEV == "cuda" and st.P * st.d > 5e7:
            torch.cuda.empty_cache()

    def _partner_within(self, S):
        """Partner terms between the selected features themselves: t[a, b, p] for the features S[a], S[b] (float32)."""
        st, sp = self.st, self.sp
        k = len(S)
        idx = torch.tensor(S, device=DEV)
        XS = st.Xc[:, idx]
        nu = (st.nc - 1).clamp_min(0)
        K = torch.einsum("nc,ni,nj->cij", st.oh, XS, XS) / nu.clamp_min(1)[:, None, None]
        v = torch.diagonal(K, dim1=1, dim2=2)
        den = (v[:, :, None] * v[:, None, :]).sqrt()
        rw = ((XS.T @ XS) / st.dof) / (st.raw[idx][:, None] * st.raw[idx][None, :]).sqrt().clamp_min(1e-12)
        nu0 = sp["nu0"]
        lam = (torch.ones_like(nu) if not np.isfinite(nu0) else nu0 / (nu0 + nu).clamp_min(1e-9)) if nu0 > 0 else torch.zeros_like(nu)
        lam = torch.where(nu < 2, torch.ones_like(lam), lam)
        r = torch.where(den > 1e-12, K / den.clamp_min(1e-12), rw[None].expand_as(K))
        R = ((1 - lam)[:, None, None] * r + lam[:, None, None] * rw[None]).clamp(-0.999, 0.999)
        R[:, torch.arange(k), torch.arange(k)] = 0.0
        w = (1 - lam) ** 2 / nu.clamp_min(1)
        out = torch.empty(k, k, st.P, dtype=torch.float32, device=DEV)
        step = max(1, int(4e6 // (k * k)))
        for a in range(0, st.P, step):
            i, j = st.iu[a:a + step], st.ju[a:a + step]
            ri, rj = R[i], R[j]
            rb = 0.5 * (ri + rj)
            t = 4 * torch.log1p(-rb ** 2) - 2 * torch.log1p(-ri ** 2) - 2 * torch.log1p(-rj ** 2)
            if sp["ikappa"] > 0:
                t = t - sp["ikappa"] * (1 + rb ** 2) * (w[i] + w[j])[:, None, None]
            out[:, :, a:a + step] = t.clamp_min(0).permute(1, 2, 0).to(torch.float32)
        return out

    def _inter(self, pp, R, w):
        """Divergence between the two classes of a pair in their correlation between each feature and the new selected
        feature (Bhattacharyya form, in the same unit as the squared distances), beyond what chance produces."""
        st = self.st
        i, j = st.iu[pp], st.ju[pp]
        ri, rj = R[i], R[j]
        rb = 0.5 * (ri + rj)
        t = 4 * torch.log1p(-rb ** 2) - 2 * torch.log1p(-ri ** 2) - 2 * torch.log1p(-rj ** 2)
        if self.sp["ikappa"] > 0:
            t = t - self.sp["ikappa"] * (1 + rb ** 2) * (w[i] + w[j])[:, None]
        return t.clamp_min(0)

    # ------------------------------------------------------------------ squared class differences (plug-in or unbiased)
    def _sq(self, pp, Mx, MFx, f):
        st = self.st
        i, j = st.iu[pp], st.ju[pp]
        Mf = Mx if f is None else Mx[:, f]
        if not self.cross:
            return (Mf[i] - Mf[j]) ** 2
        MFf = MFx if f is None else MFx[:, :, f]
        pe = (st.pres[:, i] & st.pres[:, j]).to(F64)                                   # (folds, m)
        dle = (MFf[:, i] - MFf[:, j]) * pe[:, :, None]
        mc = pe.sum(0)
        if self.minf:                                   # worst group fold, among the folds that hold both classes
            d2 = dle ** 2 + (1 - pe[:, :, None]) * 1e30
            out = d2.min(0).values
            out[mc < 1] = ((Mf[i] - Mf[j]) ** 2)[mc < 1]
            return out
        out = (dle.sum(0) ** 2 - (dle ** 2).sum(0)) / (mc * (mc - 1)).clamp_min(1)[:, None]
        few = mc < 2                                                                   # pair seen in fewer than 2 folds
        if bool(few.any()):
            out[few] = ((Mf[i] - Mf[j]) ** 2)[few]
        return out

    def _corr(self, g, pp):
        return g - self.st.qn[pp, None] if (self.unb and self.st.MF is None) else g

    # ------------------------------------------------------------------ gains (pairs x features)
    def _alone(self, pp, f, parts=False):
        st = self.st
        if self.sp["view"] == "het":
            i, j = st.iu[pp], st.ju[pp]
            V = st.het()
            Vf, Mf = (V, st.M) if f is None else (V[:, f], st.M[:, f])
            vi, vj = Vf[i], Vf[j]
            vb = 0.5 * (vi + vj)
            mp, cp = (Mf[i] - Mf[j]) ** 2 / vb, 4 * torch.log(vb) - 2 * torch.log(vi) - 2 * torch.log(vj)
            if self.linmean:
                mp = self._corr(self._sq(pp, st.M, st.MF, f) / (st.sig if f is None else st.sig[f])[None, :], pp)
            return (mp, cp) if parts else mp + cp
        sig = st.sig if f is None else st.sig[f]
        return self._corr(self._sq(pp, st.M, st.MF, f) / sig[None, :], pp)

    def _set(self, pp, f):
        v = self.res.v if f is None else self.res.v[f]
        return self._corr(self._sq(pp, self.res.RM, self.res.RMF, f) / v[None, :], pp)

    def _one_ctx(self, s):
        st = self.st
        c = (st.Xc.T @ st.Xc[:, s]) / st.dof
        c[s] = st.sig[s]
        ctx = {"s": s, "c": c}
        if self.sp["view"] == "het":
            ctx["K"] = st.het_col(s, c)
            if not self.linmean:
                return ctx
        beta = c / st.sig[s]
        ctx["vs"] = (st.sig - c * beta).clamp_min(1e-12)
        ctx["Ms"] = st.M - st.M[:, s:s + 1] * beta[None, :]
        ctx["MFs"] = None if st.MF is None else st.MF - st.MF[:, :, s:s + 1] * beta[None, None, :]
        return ctx

    def _one(self, pp, ctx, f=None, parts=False):
        """Gain of every feature for the pairs pp when it joins the single selected feature s."""
        st = self.st
        s = ctx["s"]
        if self.sp["view"] != "het":
            vs = ctx["vs"] if f is None else ctx["vs"][f]
            return self._corr(self._sq(pp, ctx["Ms"], ctx["MFs"], f) / vs[None, :], pp)
        i, j = st.iu[pp], st.ju[pp]
        V, K = st.het(), ctx["K"]
        Vf, Kf, Mf = (V, K, st.M) if f is None else (V[:, f], K[:, f], st.M[:, f])
        ai, aj = V[i, s][:, None], V[j, s][:, None]
        bi, bj, ki, kj = Vf[i], Vf[j], Kf[i], Kf[j]
        ab, bb, kb = 0.5 * (ai + aj), 0.5 * (bi + bj), 0.5 * (ki + kj)
        det_b = (ab * bb - kb ** 2).clamp_min(1e-9 * ab * bb)
        det_i = (ai * bi - ki ** 2).clamp_min(1e-9 * ai * bi)
        det_j = (aj * bj - kj ** 2).clamp_min(1e-9 * aj * bj)
        ds = (st.M[i, s] - st.M[j, s])[:, None]
        df = Mf[i] - Mf[j]
        mp = ((ds ** 2 * bb - 2 * ds * df * kb + df ** 2 * ab) / det_b - ds ** 2 / ab).clamp_min(0)       # class means
        cp = (4 * torch.log(det_b) - 2 * torch.log(det_i) - 2 * torch.log(det_j)
              - (4 * torch.log(ab) - 2 * torch.log(ai) - 2 * torch.log(aj))).clamp_min(0)                       # class covariances
        if self.linmean:
            vs = ctx["vs"] if f is None else ctx["vs"][f]
            mp = self._corr(self._sq(pp, ctx["Ms"], ctx["MFs"], f) / vs[None, :], pp)
        return (mp, cp) if parts else mp + cp

    def _dist(self, pp, f):
        """Distance form: 4 z^2 after adding each feature minus 4 z^2 now, z = N / sqrt(12 F + 8 Q) (memo 14, g_tphi)."""
        st = self.st
        i, j = st.iu[pp], st.ju[pp]
        Mf, raw, q = (st.M, st.raw, self.dq) if f is None else (st.M[:, f], st.raw[f], self.dq[f])
        dl = Mf[i] - Mf[j]
        Nn = self.dN[pp, None] + dl ** 2
        Qn = self.dQ[pp, None] + dl ** 2 * raw[None, :]
        if self.dC.shape[0]:
            Qn = Qn + 2 * dl * (self.dDS[pp] @ (self.dC if f is None else self.dC[:, f]))
        zn = Nn / (12 * (self.dF + 2 * q + raw ** 2)[None, :] + 8 * Qn.clamp_min(0)).sqrt().clamp_min(1e-12)
        z0 = self.dN[pp] / (12 * self.dF + 8 * self.dQ[pp].clamp_min(0)).sqrt().clamp_min(1e-12)
        return 4 * zn ** 2 - 4 * (z0 ** 2)[:, None]

    def _edc(self, pp, f):
        """Plain-distance classifier (memo 19, item A): D_E(S + f) - D_E(S) on the pairs pp, D_E = N^2 / Q."""
        st = self.st
        i, j = st.iu[pp], st.ju[pp]
        Mf, Wf, sig = (st.M, self.eW, st.sig) if f is None else (st.M[:, f], self.eW[:, f], st.sig[f])
        dl = Mf[i] - Mf[j]
        u = Wf[i] - Wf[j]
        N, Q = self.eN[pp, None], self.eQ[pp, None]
        Nn = N + dl ** 2
        Qn = Q + 2 * dl * u + dl ** 2 * sig[None, :]
        cur = torch.where(Q > 0, N ** 2 / Q.clamp_min(1e-300), torch.zeros_like(Q))
        new = torch.where(Qn > 0, Nn ** 2 / Qn.clamp_min(1e-300), torch.zeros_like(Qn))
        return new - cur

    @staticmethod
    def _pick(mat, pp, f):
        return (mat[pp] if f is None else mat[pp[:, None], f[None, :]]).to(F64)

    def gains(self, pp, f=None):
        g = self._gains(pp, f)
        if self.runI is not None and self.order:
            t = self._pick(self.runI, pp, f)
            if self.sp["itol"]:
                tol = self.res.tolerance()
                t = t * (tol if f is None else tol[f])[None, :]
            g = g + (t / len(self.order) if self.sp["inter"] == "mean" else t)
        return g

    def _gains(self, pp, f=None):
        sp = self.sp
        c = sp["cond"]
        k = len(self.order)
        if self.inter and not k:
            return self._alone(pp, f, parts=True)[0]
        if c == "dist":
            return self._dist(pp, f)
        if c == "edc":
            return self._edc(pp, f)
        if c == "alone" or not k:
            return self._alone(pp, f)
        if c in ("set", "rankas"):                  # rankas accumulates the whole-set gain of the feature it takes
            return self._set(pp, f)
        if c == "min1":
            return self._pick(self.run, pp, f)
        if c == "mean1":
            return self._pick(self.run, pp, f) / k
        if c == "min1s":
            return torch.minimum(self._pick(self.run, pp, f), self._set(pp, f))
        if self.parts:                       # het view, class means and class covariances handled apart
            m, r2 = self._pick(self.run, pp, f), self._pick(self.run2, pp, f)
            if self.inter:
                return m + (r2 / k if c == "hxia" else r2)
            if c == "hx":                    # covariance part: mean over the selected features
                return m + r2 / k
            if c == "hxm":                   # covariance part: best partner
                return m + r2
            cp = self._alone(pp, f, parts=True)[1]
            if c == "hx3":                   # covariance part: alone + strongest redundancy + best partner
                return m + torch.minimum(self._pick(self.run3, pp, f), cp) + torch.maximum(r2, cp) - cp
            return m + (cp + r2 - k * cp).clamp_min(0)             # hxs: alone + the sum of the pairwise corrections
        al = self._alone(pp, f)
        if c == "mm1":                       # alone + strongest redundancy + best partner
            return torch.minimum(self._pick(self.run, pp, f), al) + torch.maximum(self._pick(self.run2, pp, f), al) - al
        if c == "blend1":
            return sp["alpha"] * al + (1 - sp["alpha"]) * self._pick(self.run, pp, f) / k
        st_ = self._set(pp, f)
        if c == "blend":
            return sp["alpha"] * al + (1 - sp["alpha"]) * st_
        if c == "gmean":
            return (al.clamp_min(0) * st_.clamp_min(0)).sqrt()
        if c == "minas":
            return torch.minimum(al, st_)
        raise ValueError(c)

    # ------------------------------------------------------------------ criterion and candidate scores
    def _class_err(self, e):
        st = self.st
        acc = torch.zeros(st.C, dtype=F64, device=DEV)
        l = torch.log1p(-e)
        acc.index_add_(0, st.iu, l)
        acc.index_add_(0, st.ju, l)
        return 1 - torch.exp(acc)

    def J(self, D=None):
        """Current criterion (lower is better)."""
        sp = self.sp
        e = psi(self.D if D is None else D, sp["sat"], sp["skip"] == "rel")
        if sp["agg"] == "class":
            return float(self._class_err(e).mean())
        return float((e ** sp["q"]).mean()) if sp["q"] != 1 else float(e.mean())

    def scores(self):
        """Decrease of the criterion for every candidate (numpy, -inf for the features that cannot be taken)."""
        if self.sp["cond"] == "rankas" and self.order:
            out = np.zeros(self.d)
            for rule in ("alone", "set"):
                self.sp = {**self.sp, "cond": rule}
                s = self._scores()
                self.sp = {**self.sp, "cond": "rankas"}
                out += np.argsort(np.argsort(s, kind="stable"), kind="stable")
            out[self.mask.cpu().numpy()] = -np.inf
            return out
        return self._scores()

    def _scores(self):
        st, sp = self.st, self.sp
        q, cls = sp["q"], sp["agg"] == "class"
        base = psi(self.D, sp["sat"], sp["skip"] == "rel")
        out = torch.zeros(st.d, dtype=F64, device=DEV)
        acc = torch.zeros(st.C, st.d, dtype=F64, device=DEV) if cls else None
        for pp in self._chunks(self.active):
            new = psi(self.D[pp, None] + self.gains(pp), sp["sat"], sp["skip"] == "rel")
            if cls:
                l = torch.log1p(-new)
                acc.index_add_(0, st.iu[pp], l)
                acc.index_add_(0, st.ju[pp], l)
            elif q != 1:
                out += (base[pp, None] ** q - new ** q).sum(0)
            else:
                out += (base[pp, None] - new).sum(0)
            del new
        if cls:
            l = torch.log1p(-base)
            l[self.active] = 0.0                               # the separated pairs keep their (negligible) error
            rest = torch.zeros(st.C, dtype=F64, device=DEV)
            rest.index_add_(0, st.iu, l)
            rest.index_add_(0, st.ju, l)
            out = (self._class_err(base)[:, None] - (1 - torch.exp(acc + rest[:, None]))).mean(0)
        else:
            out = out / st.P
        out[self.mask] = -float("inf")
        return out.cpu().numpy()

    def can_remove(self):
        sp = self.sp
        return sp["cond"] == "set" and not sp["nn"] and sp["inter"] in ("mean", "sum") and sp["est"] == "plug" and not sp["itol"] and sp["skip"] == "abs"

    def remove(self, r):
        """Take the r-th selected feature out again, without replaying the others (rules with the fast removal)."""
        st = self.st
        if self._dw[0] != tuple(self.order):
            self.J_without()
        Dw = self._dw[1][r]
        j = self.order.pop(r)
        self.incs.pop(r)
        act = self.act_at.pop(r)
        self.res.S = list(self.order)
        self.res.refresh()
        self.mask[j] = bool(st.dead[j])
        R, w = st.class_corr(j, self.sp["nu0"])
        for pp in self._chunks(act):                          # the pairs that received its partner terms give them back
            self.runI[pp] = self.runI[pp] - self._inter(pp, R, w).to(self.runI.dtype)
        self.D = Dw.clone()
        self.active = torch.nonzero(self.D <= DSAT)[:, 0]
        self._dw = (None,)

    def J_without(self):
        """Criterion after removing each member of the selected set (k values); closed forms for 'set' and 'alone'."""
        st, sp = self.st, self.sp
        k = len(self.order)
        if sp["cond"] == "alone" and sp["inter"] == "none":
            Dw = self.D[None, :] - torch.stack(self.incs)
        elif sp["cond"] == "set" and not sp["nn"] and sp["inter"] == "none" and not self.minf:
            S, W = self.order, self.res.Winv
            dg = torch.diagonal(W)
            if self.cross:
                pe = (st.pres[:, st.iu] & st.pres[:, st.ju]).to(F64)                   # (folds, P)
                u = ((st.MF[:, st.iu][:, :, S] - st.MF[:, st.ju][:, :, S]) * pe[:, :, None]) @ W      # (folds, P, k)
                mc = pe.sum(0)
                cr = (u.sum(0) ** 2 - (u ** 2).sum(0)) / (mc * (mc - 1)).clamp_min(1)[:, None]
                few = mc < 2
                if bool(few.any()):
                    cr[few] = (((st.M[st.iu][:, S] - st.M[st.ju][:, S]) @ W) ** 2)[few]
                Dw = self.D[None, :] - (cr / dg[None, :]).T
            else:
                u = (st.M[st.iu][:, S] - st.M[st.ju][:, S]) @ W                       # (P, k)
                Dw = self.D[None, :] - (u ** 2 / dg[None, :]).T
                if self.unb:
                    Dw = Dw + st.qn[None, :]
        elif sp["cond"] == "set" and not sp["nn"] and sp["inter"] in ("mean", "sum") and sp["est"] == "plug" and not sp["itol"]:
            S, W = self.order, self.res.Winv                   # class-mean part in closed form, partner part from the pairs inside S
            MS = st.M[:, S]
            dS = MS[st.iu] - MS[st.ju]
            u = dS @ W
            Dw = (u * dS).sum(1)[None, :] - (u ** 2 / torch.diagonal(W)[None, :]).T
            Tm = self._partner_within(S)                                        # (k, k, P)
            C = (Tm * torch.triu(torch.ones(k, k, device=DEV), 1)[:, :, None]).sum(0).to(F64)    # C[t] = sum over s < t
            t_ = torch.arange(k, device=DEV)
            npred = torch.where(t_[None, :] < t_[:, None], t_[None, :], t_[None, :] - 1).to(F64)   # predecessors of t without r
            wt = torch.where((npred > 0) & (t_[None, :] != t_[:, None]), 1 / npred.clamp_min(1) if sp["inter"] == "mean" else torch.ones_like(npred),
                             torch.zeros_like(npred))                            # (r, t)
            after = (t_[None, :] > t_[:, None]).to(F64)
            Dw = Dw + wt @ C - torch.einsum("rt,rtp->rp", (wt * after).to(Tm.dtype), Tm).to(F64)
            self._dw = (tuple(self.order), Dw)
        else:                                  # any other rule: replay the remaining order on the selected features only
            if sp["gamma"] == "lw":
                st.lw()
            mini = Pair(st.sub(self.order), {**sp, "red": "none", "tol": 0.0})
            out = []
            for r in range(k):
                mini.reset([t for t in range(k) if t != r])
                out.append(mini.J())
            return np.array(out)
        return np.array([self.J(Dw[r]) for r in range(k)])


class TraceScorer:
    """Gain of Pillai's trace (SFS, CSFS, Soft-CSFS)."""

    def __init__(self, x, y):
        self.sw = fsb.TraceSweep(x, y)
        self.d = x.shape[1]
        self.order = self.sw.selected

    def scores(self):
        return self.sw.gains()

    def add(self, j):
        self.sw.add(int(j))


class TphiScorer:
    """Pairwise error, distance form (memo 14, g_tphi)."""

    def __init__(self, x, y):
        self.sw = PairSweep(x, y)
        self.d = x.shape[1]
        self.order = self.sw.selected

    def scores(self):
        v = -self.sw.values("tphi", 1.0)
        v[~torch.isfinite(v)] = -float("inf")
        return v.cpu().numpy()

    def add(self, j):
        self.sw.add(int(j))


# ----------------------------------------------------------------------------- searches
def _argmax_low(v, cand):
    return int(cand[np.lexsort((cand, -v))[0]])


def forward(sc, K, sp, x=None, absc=None, lab=None, res=None):
    """Greedy forward search with the redundancy device and the cluster cap of the variant."""
    d = sc.d
    red = np.zeros(d)
    taken = np.zeros(d, bool)
    count = None if lab is None else np.zeros(int(lab.max()) + 1, np.int64)
    cap = None if sp["clus"] is None else sp["clus"][1]
    xz = None
    if sp["red"] in ("soft", "mult1") and absc is None and sp["corr"] == "total":
        xz = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
    for _ in range(K):
        s = sc.scores()
        ok = np.isfinite(s) & ~taken
        if count is not None:
            ok &= count[lab] < cap
        if sp["tol"] > 0 and res.S:
            ok &= res.tolerance().cpu().numpy() >= sp["tol"]
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            break
        v = s[cand]
        if sp["norm"]:
            v = fsb.minmax(v)
        if sp["red"] == "soft":
            v = v - sp["lam"] * red[cand]
        elif sp["red"] == "mult1":
            v = np.where(v > 0, v * (1 - red[cand] ** 2) ** sp["power"], v)
        elif sp["red"] == "multR":
            v = np.where(v > 0, v * res.tolerance().cpu().numpy()[cand] ** sp["power"], v)
        j = _argmax_low(v, cand)
        sc.add(j)
        taken[j] = True
        if count is not None:
            count[lab[j]] += 1
        if res is not None and res is not getattr(sc, "res", None):
            res.S.append(j)
            res.refresh()
        if sp["red"] in ("soft", "mult1"):
            if sp["corr"] == "within":
                c = res.col(j) if res is not None else None
                col = (c.abs() / (res.st.sig * res.st.sig[j]).sqrt()).clamp(max=1).cpu().numpy()
            elif absc is not None:
                col = absc[:, j]
            else:
                col = ((xz.T @ xz[:, j]).abs() / xz.shape[0]).clamp(max=1).cpu().numpy()
            red = np.maximum(red, col)
    return [int(j) for j in sc.order]


def floating(sc, K, mode="sffs", l=2, r=1, max_steps=None):
    """Floating searches on the set criterion sc.J() (lower is better). Returns {size: (J, set)}.
    sffs: after each addition, members are removed as long as that beats the best set known at the smaller size
    (Pudil et al. 1994). lr: add l, remove r, repeat. The number of additions is bounded (max_steps, 8 K by default);
    if the bound is reached the set is completed by plain forward steps, so every size up to K is delivered."""
    best = {}
    sc.reset([])

    def better(j, ref):                                     # a real decrease, beyond the rounding of the stored states
        return j < ref - (1e-9 + 1e-5 * abs(ref))

    def note():
        k, j = len(sc.order), sc.J()
        if k and (k not in best or better(j, best[k][0])):
            best[k] = (j, list(sc.order))

    def drop(r):
        if sc.can_remove():
            sc.remove(r)
        else:
            o = list(sc.order)
            o.pop(r)
            sc.reset(o)

    def add_one():
        s = sc.scores()
        j = int(np.argmax(s))
        if not np.isfinite(s[j]):
            return False
        sc.add(j)
        note()
        return True

    steps, max_steps = 0, max_steps or 8 * K
    while len(sc.order) < K and steps < max_steps:
        steps += 1
        if mode == "lr":
            for _ in range(l):
                if len(sc.order) < K + r and not add_one():
                    break
            for _ in range(r):
                if len(sc.order) <= 1:
                    break
                jw = sc.J_without()
                drop(int(np.argmin(jw)))
                note()
            continue
        if not add_one():
            break
        while len(sc.order) > 2:
            jw = sc.J_without()
            k = len(sc.order)
            rr = int(np.argmin(jw))
            if rr == k - 1 or not better(jw[rr], best[k - 1][0]):       # the last added is the least useful, or no progress
                break
            drop(rr)
            note()
    while len(sc.order) < K and add_one():                  # step budget used up: finish with plain forward steps
        pass
    return best


# ----------------------------------------------------------------------------- variants
V = {}


def reg(name, **kw):
    bad = set(kw) - set(DEFAULT) - {"ref"}
    assert not bad, bad
    V[name] = {**DEFAULT, **kw}


REFS = ("random", "fisher", "relieff", "mrmr_mid", "jmi", "cmim", "trace", "csfs", "soft", "cvg_nn", "gms_nn", "hyb20_nn",
        "g_phi", "g_tphi")
for _r in REFS:
    reg(f"ref_{_r}", score="ref", ref=_r)

# reproductions inside the engine (checks) and the Soft-CSFS parts
reg("sfs", score="trace")
reg("softcsfs", score="trace", norm=True, red="soft", clus=(0.95, 2))
reg("p_set")                                                    # = g_phi
reg("tphi", score="tphi")                                       # = g_tphi
reg("p_dist", cond="dist")                                      # = g_tphi inside the engine
reg("i_p_dist", cond="dist", inter="max")

# round 1: the conditioning rule of the pairwise score (greedy forward, nothing else)
reg("p_alone", cond="alone")
reg("p_min1", cond="min1")
reg("p_mean1", cond="mean1")
reg("p_mm1", cond="mm1")
reg("p_min1s", cond="min1s")
reg("p_blend25", cond="blend", alpha=0.25)
reg("p_blend50", cond="blend", alpha=0.5)
reg("p_blend75", cond="blend", alpha=0.75)
reg("p_gmean", cond="gmean")
reg("p_minas", cond="minas")
reg("p_blend1", cond="blend1", alpha=0.5)
reg("p_shr25", gamma=0.25)
reg("p_shr50", gamma=0.5)
reg("p_shr75", gamma=0.75)
reg("p_shrlw", gamma="lw")
# round 1b: class variances and class correlations (het view)
reg("h_alone", view="het", cond="alone")
reg("h_min1", view="het", cond="min1")
reg("h_mean1", view="het", cond="mean1")
reg("h_mm1", view="het", cond="mm1")
# round 1c: unbiased estimates
reg("p_set_u", est="unb")
reg("p_min1_u", cond="min1", est="unb")
reg("p_mean1_u", cond="mean1", est="unb")
reg("p_blend50_u", cond="blend", est="unb")
# round 1d: saturation and aggregation
reg("p_set_jm", sat="jm")
reg("p_set_none", sat="none")
reg("p_set_q2", q=2.0)
reg("p_set_cls", agg="class")
reg("p_min1_jm", cond="min1", sat="jm")
reg("p_min1_q2", cond="min1", q=2.0)
reg("p_min1_cls", cond="min1", agg="class")



# round 2: redundancy devices and clusters, on several scores
def devices(prefix, **base):
    for tau, cap in ((0.95, 1), (0.95, 2), (0.9, 1), (0.8, 1), (0.8, 2), (0.7, 1)):
        reg(f"{prefix}_c{int(tau * 100)}x{cap}", **base, clus=(tau, cap))              # cluster cap alone
    reg(f"{prefix}_soft", **base, norm=True, red="soft")                               # - 0.25 max|rho| on min-max scores
    reg(f"{prefix}_softw", **base, norm=True, red="soft", corr="within")               # same with the within-class correlation
    reg(f"{prefix}_soft50", **base, norm=True, red="soft", lam=0.5)
    reg(f"{prefix}_m1", **base, red="mult1")                                           # score x (1 - max rho^2)
    reg(f"{prefix}_m1w", **base, red="mult1", corr="within")
    reg(f"{prefix}_mR", **base, red="multR")                                           # score x (1 - R^2 on the selected set)
    reg(f"{prefix}_mR2", **base, red="multR", power=2.0)
    for t in (10, 30, 50):
        reg(f"{prefix}_tol{t}", **base, tol=t / 100)                                   # exclusion when 1 - R^2 < t %


devices("t", score="trace")                 # around SFS / Soft-CSFS ("softcsfs" = t with soft + c95x2)
devices("pa", cond="alone")                 # around the pairwise score without conditioning

# round 3: searches on the whole-set pairwise criterion
for _n, _kw in (("p_set", {}), ("p_set_u", dict(est="unb")), ("p_shr50", dict(gamma=0.5))):
    reg(f"fl_{_n}_sffs", **_kw, search="sffs")
    reg(f"fl_{_n}_l2r1", **_kw, search="lr", l=2, r=1)
    reg(f"fl_{_n}_l3r1", **_kw, search="lr", l=3, r=1)
    reg(f"fl_{_n}_l3r2", **_kw, search="lr", l=3, r=2)


# round 1e: conditioning on the few most correlated selected features; rank transform for the selector
for _m in (1, 2, 3, 5, 10):
    reg(f"p_nn{_m}", nn=_m)
reg("p_set_rk", xform="rank")
reg("p_min1_rk", cond="min1", xform="rank")
reg("p_alone_rk", cond="alone", xform="rank")
reg("h_mean1_rk", view="het", cond="mean1", xform="rank")
reg("sfs_rk", score="trace", xform="rank")
reg("tphi_rk", score="tphi", xform="rank")

# round 1f: het view with the two parts handled apart (class means: strongest redundancy; class covariances: partners)
reg("h_hx", view="het", cond="hx")
reg("h_hxs", view="het", cond="hxs")
reg("h_hxm", view="het", cond="hxm")
reg("h_hx3", view="het", cond="hx3")
reg("h_hxi", view="het", cond="hxi")
reg("h_hxia", view="het", cond="hxia")
reg("h_hxis", view="het", cond="hxis")
reg("l_hxi", view="het", cond="hxi", mean="lin")
reg("l_hxia", view="het", cond="hxia", mean="lin")
reg("l_hxis", view="het", cond="hxis", mean="lin")
for _v in (0, 3, 30, 100, "eb"):                       # weight of the pooled covariance in the class covariances
    reg(f"nu{_v}_h_hxm", view="het", cond="hxm", nu0=_v)
    reg(f"nu{_v}_h_mean1", view="het", cond="mean1", nu0=_v)

# round 1g: the partner term (class-dependent correlation with one selected feature) on top of the rules of round 1
for _n, _kw in (("p_alone", dict(cond="alone")), ("p_min1", dict(cond="min1")), ("p_set", {}), ("p_shr50", dict(gamma=0.5)),
                ("p_minas", dict(cond="minas")), ("p_blend50", dict(cond="blend"))):
    reg(f"i_{_n}", **_kw, inter="max")
for _n, _kw in (("p_min1", dict(cond="min1")), ("p_shr50", dict(gamma=0.5))):
    reg(f"ia_{_n}", **_kw, inter="mean")
    reg(f"is_{_n}", **_kw, inter="sum")
    reg(f"ik0_{_n}", **_kw, inter="max", ikappa=0.0)
    reg(f"ik3_{_n}", **_kw, inter="max", ikappa=3.0)
    reg(f"in0_{_n}", **_kw, inter="max", nu0=0.0)
    reg(f"in30_{_n}", **_kw, inter="max", nu0=30.0)

# round 4: nuisance (the place of S(f)): class differences that hold in every group fold
reg("p_set_minf", est="minf")
reg("p_shr50_u", gamma=0.5, est="unb")
reg("p_shr50_minf", gamma=0.5, est="minf")
reg("p_min1_minf", cond="min1", est="minf")


# round 5: one-part changes around an assembled rule
def family(prefix, **base):
    reg(prefix, **base)
    alt = dict(
        g0=dict(gamma=0.0), g25=dict(gamma=0.25), g50=dict(gamma=0.5), g75=dict(gamma=0.75), glw=dict(gamma="lw"),
        jm=dict(sat="jm"), nosat=dict(sat="none"), cls=dict(agg="class"), q2=dict(q=2.0),
        unb=dict(est="unb"), minf=dict(est="minf"),
        nointer=dict(inter="none"), imax=dict(inter="max"), imean=dict(inter="mean"), isum=dict(inter="sum"), itol=dict(itol=True),
        ik0=dict(ikappa=0.0), ik3=dict(ikappa=3.0), nu0=dict(nu0=0.0), nu30=dict(nu0=30.0),
        rk=dict(xform="rank"),
        c95x1=dict(clus=(0.95, 1)), c95x2=dict(clus=(0.95, 2)), c80x2=dict(clus=(0.8, 2)),
        soft=dict(norm=True, red="soft"), m1=dict(red="mult1"), mR=dict(red="multR"), tol10=dict(tol=0.1), tol30=dict(tol=0.3),
        sffs=dict(search="sffs"), l2r1=dict(search="lr", l=2, r=1), l3r1=dict(search="lr", l=3, r=1),
    )
    full = {**DEFAULT, **base}
    for k, kw in alt.items():
        if all(full.get(a) == b for a, b in kw.items()):
            continue                                            # the base itself
        reg(f"fl_{prefix}_{k}" if "search" in kw else f"{prefix}_{k}", **{**base, **kw})


# base after rounds 1 and 1g: whole set with half-shrunk correlations + partner term averaged over the selected features
family("b", gamma=0.5, inter="mean")
for _n, _kw in (("p_gmean", dict(cond="gmean")), ("p_minas", dict(cond="minas")), ("p_alone", dict(cond="alone")), ("p_nn1", dict(nn=1)),
                ("p_blend75", dict(cond="blend", alpha=0.75)), ("p_mean1", dict(cond="mean1")), ("p_dist", dict(cond="dist"))):
    reg(f"ia_{_n}", **_kw, inter="mean")

# round 6: remaining ideas of the menu
reg("p_rankas", cond="rankas")                                   # rank fusion of 'alone' and 'set'
reg("ia_p_rankas", cond="rankas", inter="mean")
reg("b_log", gamma=0.5, inter="mean", sat="log")                 # geometric mean of the pair distances
reg("b_q4", gamma=0.5, inter="mean", q=4.0)                      # soft worst pair

# v1 (frozen 2026-11-14): the assembled method b, computed exactly (skip="rel"). Same selections as b except where every
# class pair passed DSAT before the end of the list (lung). Reference implementation in plain numpy: ref_v1.py.
V1 = dict(gamma=0.5, inter="mean", skip="rel")
reg("v1", **V1)
reg("v1_csfs", **V1, clus=(0.95, 1))                                 # the three rules + the CSFS rule (1 per cluster)
reg("v1_softcsfs", **V1, norm=True, red="soft", clus=(0.95, 2))      # the three rules + both devices of Soft-CSFS
reg("v1_softpen", **V1, norm=True, red="soft")                       # the three rules + the penalty of Soft-CSFS alone

# v2a (memo 18, hybrid.py): v1 gains, accounts of the class pairs read from the cross-validated L1 1-NN on TRAIN
reg("v2a", **{**V1, "score": "paircv"})
reg("v2b0", **{**V1, "search": "ps", "ps_mode": "sum"})         # v1 + pair start, both own gains counted (first try)
reg("v2b", **{**V1, "search": "ps", "ps_mode": "cons"})         # v1 + pair start, the better own gain only
reg("v2c", **{**V1, "search": "ps", "ps_mode": "cons", "ps_check": "cv"})   # + the classifier arbitrates each pair start
reg("v2ab", **{**V1, "score": "paircv", "search": "ps"})        # both

# memo 19, item A: class-mean part matched to a plain-distance classifier (no correlation constant)
reg("v1_edc", cond="edc", inter="mean", skip="rel")             # + the partner term of v1, unchanged
reg("edc_np", cond="edc", skip="rel")                           # without the partner term (compare with p_shr50)

# memo 19, item C: v2c with the fast pair screen (must give the lists of v2c). This is DUEL's list (memo 20).
reg("v2c_fast", **{**V1, "search": "ps", "ps_mode": "cons", "ps_check": "cv", "ps_screen": "fast"})

# competitors (memo 17, section 13): forward selection on the mean pairwise Jeffries-Matusita distance
reg("jm_pool", sat="jm", skip="rel")                          # one pooled covariance (homoscedastic JM)
reg("jm_pool_lw", sat="jm", gamma="lw", skip="rel")           # pooled, shrunk by the analytic intensity
reg("jm_pool_s50", sat="jm", gamma=0.5, skip="rel")           # pooled, off-diagonal halved (= v1 without the partner term)
for _m in (0.0, 0.5, 0.75, 0.9):                              # class covariances mixed with the pooled one (jm.py)
    for _g, _t in ((0.0, ""), ("lw", "_lw"), (0.5, "_s50")):
        reg(f"jm_c{int(_m * 100)}{_t}", score="jmc", mix=_m, gamma=_g, sat="jm")


# ----------------------------------------------------------------------------- running a variant on a replicate
class Ctx:
    """One replicate, with the pieces shared by the variants."""

    def __init__(self, cfg, rep):
        self.R = RR.Rep(cfg, rep)
        self.dir = OUT / cfg.replace(":", "_") / f"r{rep}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._st, self._absc, self._lab, self._ev, self._x = {}, None, {}, None, {}

    def xsel(self, xform):
        """TRAIN features as the selector sees them."""
        if xform == "none":
            return self.R.xt
        if xform not in self._x:
            r = rankdata(self.R.xt, axis=0)
            z = norm.ppf(r / (len(r) + 1.0))
            sd = z.std(0)
            self._x[xform] = (z - z.mean(0)) / np.where(sd < 1e-8, 1.0, sd)
        return self._x[xform]

    def stats(self, ridge, xform="none"):
        if (ridge, xform) not in self._st:
            R = self.R
            self._st[(ridge, xform)] = Stats(self.xsel(xform), R.yt, fold=R.fold_g, grouped=R.grouped, ridge=ridge)
        return self._st[(ridge, xform)]

    def absc(self):
        """|Pearson correlation| between the TRAIN features (float32, d x d), as fsb.abs_corr but computed by blocks of
        columns so that the GPU memory stays small."""
        if self._absc is None:
            xt = torch.as_tensor(np.asarray(self.R.xt, np.float64), device=DEV)
            xt = xt - xt.mean(0)
            sd = xt.pow(2).mean(0).sqrt()
            ok = sd > 1e-12
            xt[:, ok] = xt[:, ok] / sd[ok]
            xt[:, ~ok] = 0.0
            d = xt.shape[1]
            out = np.empty((d, d), np.float32)
            for a in range(0, d, 1024):
                out[a:a + 1024] = (xt[:, a:a + 1024].T @ xt / xt.shape[0]).abs().clamp_(max=1.0).to(torch.float32).cpu().numpy()
            np.fill_diagonal(out, 1.0)
            self._absc = out
            del xt
            E.free()
        return self._absc

    def lab(self, tau):
        if tau not in self._lab:
            self._lab[tau] = fsb.leader_clusters(self.absc(), tau)
        return self._lab[tau]

    def acc_a(self, S):
        R = self.R
        if self._ev is None:
            f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=DEV)          # noqa: E731
            self._ev = (f32(R.xt), torch.as_tensor(R.yt, device=DEV), f32(R.xa), torch.as_tensor(R.ya, device=DEV))
        xt, yt, xa, ya = self._ev
        o = torch.as_tensor(np.asarray(S, np.int64), device=DEV)
        return l1_acc(xa[:, o], ya, xt[:, o], yt)

    def ref_orders(self):
        o = self.R.orders()
        for extra in ("proto.npz", "proto2.npz"):
            if (self.R.dir / extra).exists():
                z = np.load(self.R.dir / extra)
                o.update({k: z[k] for k in z.files if k in REFS})
        return o


def select(ctx, sp):
    """Selected sets {n: list} of a variant on the replicate of ctx."""
    R = ctx.R
    K = min(KMAX, R.d)
    if sp["score"] == "ref":
        o = ctx.ref_orders().get(sp["ref"])
        return {} if o is None else {n: [int(j) for j in o[:n]] for n in NS if len(o) >= n}
    absc = lab = res = None
    if sp["clus"] is not None:
        absc, lab = ctx.absc(), ctx.lab(sp["clus"][0])
    xs = ctx.xsel(sp["xform"])
    if sp["score"] == "trace":
        sc = TraceScorer(xs, R.yt)
    elif sp["score"] == "tphi":
        sc = TphiScorer(xs, R.yt)
    elif sp["score"] == "jmc":
        from . import jm
        sc = jm.JMClass(xs, R.yt, sp)
    elif sp["score"] == "paircv":
        from . import hybrid
        sc = hybrid.make(ctx, sp)
        res = sc.res
    else:
        sc = Pair(ctx.stats(sp["ridge"], sp["xform"]), sp)
        res = sc.res
    if res is None and (sp["red"] == "multR" or sp["tol"] > 0 or sp["corr"] == "within"):
        res = Resid(ctx.stats(sp["ridge"], sp["xform"]))
    if sp["search"] == "ps":
        from . import pairstart
        cv = None
        if sp.get("ps_check") == "cv":
            q = np.arange(len(R.yt)) if len(R.yt) <= 2500 else R.q
            fold = np.asarray(R.fold_g)
            cv = pairstart.CVCheck(R.xt[q], R.yt[q], R.xt, R.yt, fold[q][:, None] != fold[None, :])
        o = pairstart.forward_ps(sc, K, sp, cv=cv)
        return {n: o[:n] for n in NS if len(o) >= n}
    if sp["search"] == "fwd":
        o = forward(sc, K, sp, x=xs, absc=absc, lab=lab, res=res)
        return {n: o[:n] for n in NS if len(o) >= n}
    best = floating(sc, K, sp["search"], sp["l"], sp["r"])
    return {n: best[n][1] for n in NS if n in best}


def run(names, cfgs):
    oom = 0                 # consecutive out-of-memory failures on the GPU: after 3 the run stops instead of insisting
    for cfg in cfgs:
        for rep in range(DATA.N_REPS[cfg.split(":")[0]]):
            d = OUT / cfg.replace(":", "_") / f"r{rep}"
            todo = [n for n in names if not (d / f"{n}.npz").exists()]
            if not todo:
                continue
            ctx = Ctx(cfg, rep)
            for name in todo:
                t0 = time.time()
                try:
                    sets = select(ctx, V[name])
                except Exception as ex:                                       # keep going; the failure is reported
                    print(f"FAILED {cfg} r{rep} {name}: {ex!r}", flush=True)
                    E.free()
                    oom = oom + 1 if isinstance(ex, torch.OutOfMemoryError) else 0
                    if oom >= 3:
                        raise SystemExit("STOPPED: 3 out-of-memory failures in a row on the GPU; nothing more is tried")
                    if oom:
                        time.sleep(5)
                    continue
                oom = 0
                secs = time.time() - t0
                acc = np.array([ctx.acc_a(sets[n]) if n in sets else np.nan for n in NS])
                arr = np.full((len(NS), KMAX), -1, np.int64)
                for i, n in enumerate(NS):
                    if n in sets:
                        arr[i, :n] = sets[n]
                np.savez(d / f"{name}.npz", sets=arr, accA=acc, secs=np.array(secs))
                print(f"[{time.strftime('%H:%M:%S')}] {cfg} r{rep} {name}: A " + " ".join(f"{a * 100:5.1f}" for a in acc) + f"  ({secs:.0f} s)", flush=True)
                E.free()
            del ctx
            E.free()


# ----------------------------------------------------------------------------- the board (part A)
def load_board(names, skip=()):
    """{name: {dataset: curve (5,)}}: replicates averaged, then the descriptors of an image dataset.
    skip = configurations left out for every variant (their dataset is then the mean of its other descriptors)."""
    out, secs = {}, {}
    cfgs = [c for c in DATA.ALL_CONFIGS if c not in skip]
    need = {}
    for c in cfgs:
        need[c.split(":")[0]] = need.get(c.split(":")[0], 0) + 1
    for name in names:
        per = {}
        for cfg in cfgs:
            cur, tt = [], []
            for p in sorted((OUT / cfg.replace(":", "_")).glob(f"r*/{name}.npz")):
                z = np.load(p)
                cur.append(z["accA"] * 100)
                tt.append(float(z["secs"]))
            if len(cur) == DATA.N_REPS[cfg.split(":")[0]]:
                per.setdefault(cfg.split(":")[0], []).append(np.mean(cur, 0))
                secs[name] = secs.get(name, 0.0) + float(np.sum(tt))
        out[name] = {ds: np.mean(v, 0) for ds, v in per.items() if len(v) == need[ds] and np.isfinite(np.mean(v, 0)).all()}
    return out, secs


def board(names, ref="ref_soft", by=False, drop=(), skip=()):
    datasets = []
    for c in DATA.ALL_CONFIGS:
        if c.split(":")[0] not in datasets and c.split(":")[0] not in drop:
            datasets.append(c.split(":")[0])
    names = list(dict.fromkeys([ref] + list(names)))
    B, secs = load_board(names, skip)
    L = [f"Part A, L1 1-NN accuracy (%), mean over {len(datasets)} datasets{' (without ' + ', '.join(drop) + ')' if drop else ''}"
         f"{' (configurations left out: ' + ', '.join(skip) + ')' if skip else ''}. score = mean over the 5 budgets.",
         f"'vs {ref}': mean paired difference of the scores, datasets above/below, worst dataset, Wilcoxon p. Rows with fewer datasets are flagged and not comparable.", ""]
    head = f"{'variant':16s} " + " ".join(f"{'n=' + str(n):>5s}" for n in NS) + f" | score | vs {ref:9s}  up/dn  worst    p  |   sec"
    if by:
        head += " | " + " ".join(f"{ds[:6]:>6s}" for ds in datasets)
    L.append(head)
    rows = []
    for name in names:
        cur = B[name]
        ok = [ds for ds in datasets if ds in cur]
        if not ok:
            continue
        m = np.mean([cur[ds] for ds in ok], 0)
        common = [ds for ds in ok if ds in B[ref]]
        dd = np.array([cur[ds].mean() - B[ref][ds].mean() for ds in common])
        try:
            pv = wilcoxon(dd).pvalue if np.any(np.abs(dd) > 1e-9) else np.nan
        except ValueError:
            pv = np.nan
        line = (f"{name:16s} " + " ".join(f"{v:5.1f}" for v in m) + f" | {m.mean():5.2f} | {dd.mean():+6.2f}       {int((dd > 0.05).sum())}/{int((dd < -0.05).sum())}  "
                f"{dd.min():+6.1f} {pv:5.3f} | {secs.get(name, 0):5.0f}")
        if by:
            line += " | " + " ".join(f"{cur[ds].mean():6.1f}" if ds in cur else "   nan" for ds in datasets)
        if len(ok) < len(datasets):
            line += f"   [only {len(ok)} datasets]"
        rows.append((len(ok) == len(datasets), m.mean(), line))
    for _, _, line in sorted(rows, key=lambda r: (-r[0], -r[1])):
        L.append(line)
    return "\n".join(L)


def expand(pats):
    out = []
    for p in pats:
        hit = [n for n in V if fnmatch.fnmatch(n, p)]
        if not hit:
            raise SystemExit(f"no variant matches {p!r}")
        out += hit
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "board", "list"))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--cfg", nargs="*", default=None)
    ap.add_argument("--ref", default="ref_soft")
    ap.add_argument("--by", action="store_true")
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "list":
        for k, v in V.items():
            print(k, {kk: vv for kk, vv in v.items() if DEFAULT.get(kk) != vv})
    elif a.cmd == "run":
        run(expand(a.names), a.cfg or DATA.ALL_CONFIGS)
    else:
        print(board(expand(a.names), a.ref, a.by, tuple(a.drop), tuple(a.skip)))
