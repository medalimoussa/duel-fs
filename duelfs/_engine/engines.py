#!/usr/bin/env python3
"""Rethink 2026-11: exact incremental engines for analysing feature selectors (protocol: 00_protocol_2026-11-10.md).

  WithinSweep   forward sweep in the pooled within-class metric, the geometry of LDA. For a selected set S it holds, for
                EVERY feature f, the residual of f after regression on S (within-class covariance W + ridge I):
                  w[f]     residual within-class variance
                  M[c, f]  residual class means, G[g, f] residual cell means (cell = class x group), rows[k][x, f]
                           residual held-out rows.
                Adding f to S then changes
                  the squared Mahalanobis distance between classes i and j by (M[i,f] - M[j,f])^2 / w[f]
                  the squared distance of a held-out row x to class c by (rows[x,f] - M[c,f])^2 / w[f]
                so criteria on class pairs, and the accuracy of the nearest class mean in the Mahalanobis metric (LDA with
                equal priors, "ridge LDA" below), are known for all candidates f at once.
  NNEngine      standardized Euclidean 1-NN: the squared distances of S are kept as a matrix; S + f adds one term.
  CVSweep       K WithinSweeps, one per training fold, with the held-out fold carried as rows: cross-validated ridge LDA.
  greedy        forward search on (accuracy, then margin) of any scorer.

Scores of a candidate: accuracy, and the normalized margin mean((d_other - d_true) / (d_other + d_true)), where d_true is
the squared distance to the true class (nearest same-class neighbour for 1-NN) and d_other to the best other class.
Callers pass rows z-scored with TRAIN statistics. Nothing here reads files."""
from __future__ import annotations

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F64 = torch.float64
BIG = 1e30


def t64(a):
    """A float64 COPY on DEV. The sweeps update their tensors in place, so they must never share memory with the caller's
    arrays (torch.as_tensor shares it on the CPU)."""
    return torch.tensor(np.asarray(a), dtype=F64, device=DEV)


def _onehot(idx, k):
    o = torch.zeros(len(idx), k, dtype=F64, device=DEV)
    o[torch.arange(len(idx), device=DEV), torch.as_tensor(idx, device=DEV)] = 1.0
    return o


def _score(true, other):
    """Accuracy and normalized margin along the last axis-reduced tensors (c, n)."""
    return (true < other).to(F64).mean(1), ((other - true) / (other + true + 1e-12)).mean(1)


class WithinSweep:
    def __init__(self, x, y, ridge=1e-3, rows=None, cells=None, kmax=128):
        X = t64(x)
        n, d = X.shape
        y = np.asarray(y)
        self.C = C = int(y.max()) + 1
        self.n, self.d, self.ridge = n, d, ridge
        yt = torch.as_tensor(y, device=DEV)
        oh = _onehot(y, C)
        self.nc = oh.sum(0)
        assert bool((self.nc > 0).all()), "every class needs a training row"
        self.M = (oh.T @ X) / self.nc[:, None]
        self.Xc = X - self.M[yt]
        self.dof = float(max(n - C, 1))
        self.w = (self.Xc ** 2).sum(0) / self.dof + ridge
        self.U = torch.zeros(kmax, d, dtype=F64, device=DEV)
        self.selected = []
        self.mask = torch.zeros(d, dtype=torch.bool, device=DEV)
        self.rows = {k: t64(v) for k, v in (rows or {}).items()}
        self.dist = {k: torch.zeros(v.shape[0], C, dtype=F64, device=DEV) for k, v in self.rows.items()}
        self.pair = torch.zeros(C, C, dtype=F64, device=DEV)
        self.iu, self.ju = torch.triu_indices(C, C, 1, device=DEV)
        self.qn = (1.0 / self.nc)[self.iu] + (1.0 / self.nc)[self.ju]          # 1/n_i + 1/n_j per class pair
        self.G = None
        if cells is not None:
            ids, inv = np.unique(np.asarray(cells), return_inverse=True)
            oc = _onehot(inv, len(ids))
            ncell = oc.sum(0)
            self.G = (oc.T @ X) / ncell[:, None]
            cls = torch.zeros(len(ids), dtype=torch.long, device=DEV)
            cls[torch.as_tensor(inv, device=DEV)] = yt
            self.cell_class = cls
            self.cc = _onehot(cls.cpu().numpy(), C)                              # (cells, C)
            self.mc = self.cc.sum(0)                                             # cells per class
            frac = ncell / self.nc[cls]
            self.qc = self.cc.T @ (frac ** 2)                                    # sum_g (n_g / n_c)^2: variance factor of a class mean
            self.qg = self.qc[self.iu] + self.qc[self.ju]
            self.bias_g = 0.0                                                    # sum over S of vG_j / w_j

    # ------------------------------------------------------------------ state
    def add(self, j):
        j = int(j)
        t = len(self.selected)
        a = (self.Xc.T @ self.Xc[:, j]) / self.dof
        a[j] += self.ridge
        if t:
            a -= self.U[:t].T @ self.U[:t, j]
        wj = self.w[j].clone()
        b = a / wj
        mj = self.M[:, j].clone()
        self.pair += (mj[:, None] - mj[None, :]) ** 2 / wj
        for k, R in self.rows.items():
            rj = R[:, j].clone()
            self.dist[k] += (rj[:, None] - mj[None, :]) ** 2 / wj
            R -= rj[:, None] * b[None, :]
        if self.G is not None:
            self.bias_g += float(self.vg()[j] / wj)
            gj = self.G[:, j].clone()
            self.G -= gj[:, None] * b[None, :]
        self.M -= mj[:, None] * b[None, :]
        self.w = self.w - a ** 2 / wj
        self.U[t] = a / wj.sqrt()
        self.selected.append(j)
        self.mask[j] = True
        self.w[j] = 1.0                                                          # placeholder; selected features are masked

    def _mask(self, g):
        g = g.clone()
        g[self.mask] = -float("inf")
        return g

    # ------------------------------------------------------------------ criteria from TRAIN (one value per candidate)
    def lh(self):
        """Mean over class pairs of the increment of the squared Mahalanobis distance (Lawley-Hotelling type gain)."""
        s = self.C * (self.M ** 2).sum(0) - self.M.sum(0) ** 2
        return self._mask(s / self.w / len(self.iu))

    def vg(self):
        """Between-cell variance of every residual feature inside its class (unbiased per class, mean over classes with >= 2 cells)."""
        cm = (self.cc.T @ self.G) / self.mc[:, None]
        ss = self.cc.T @ ((self.G - cm[self.cell_class]) ** 2)
        ok = self.mc >= 2
        return (ss[ok] / (self.mc[ok] - 1)[:, None]).mean(0)

    def gdeb(self):
        """lh minus the part that group sampling produces by chance: E[(m_i - m_j)^2] under no class effect = vG (q_i + q_j)."""
        return self._mask(self.lh() - self.vg() * self.qg.mean() / self.w)

    def _pair_value(self, d2, kind, p, bias=None):
        if kind == "phi":
            return torch.special.ndtr(-d2.clamp_min(0).sqrt() / 2)
        if kind == "bhat":
            return torch.exp(-d2 / 8)
        # finite-sample versions: debias the squared distance, then the Deev/Raudys-type expected error
        ts = self.dof / max(self.dof - p, 1.0)
        cp = max(self.dof - p - 1.0, 0.0) / self.dof
        delta2 = (cp * d2 - bias).clamp_min(0)
        return torch.special.ndtr(-delta2 / (2 * ((delta2 + bias) * ts).sqrt() + 1e-12))

    def pair_criterion(self, kind="phi"):
        """Current value of the pairwise criterion (mean over class pairs), lower is better."""
        d2 = self.pair[self.iu, self.ju]
        p = len(self.selected)
        bias = None
        if kind == "hphi":
            bias = p * self.qn
        elif kind == "ghphi":
            bias = p * self.qn + self.bias_g * self.qg
        return float(self._pair_value(d2, kind, p, bias).mean())

    def peb(self, kind="phi", chunk=1024):
        """Decrease of the pairwise criterion for every candidate f (positive = better). Kinds: phi (Gaussian pairwise error),
        bhat (Bhattacharyya bound), hphi (finite-sample honest), ghphi (honest with the group term)."""
        d2 = self.pair[self.iu, self.ju]                                          # (P,)
        p = len(self.selected)
        base = self.pair_criterion(kind)
        out = torch.empty(self.d, dtype=F64, device=DEV)
        vg = self.vg() if kind == "ghphi" else None
        for s in range(0, self.d, chunk):
            f = slice(s, min(s + chunk, self.d))
            inc = (self.M[self.iu, f] - self.M[self.ju, f]) ** 2 / self.w[f][None, :]          # (P, c)
            new = d2[:, None] + inc
            bias = None
            if kind == "hphi":
                bias = ((p + 1) * self.qn)[:, None]
            elif kind == "ghphi":
                bias = ((p + 1) * self.qn)[:, None] + (self.bias_g + vg[f] / self.w[f])[None, :] * self.qg[:, None]
            out[f] = base - self._pair_value(new, kind, p + 1, bias).mean(0)
        return self._mask(out)

    # ------------------------------------------------------------------ ridge LDA on carried rows
    def lda_state(self, key, yq):
        """Accuracy, margin and predictions of the nearest class mean (Mahalanobis over S) on rows[key]."""
        D = self.dist[key]
        yi = torch.as_tensor(np.asarray(yq), device=DEV)[:, None]
        tr = D.gather(1, yi).squeeze(1)
        ot = D.scatter(1, yi, BIG).amin(1)
        acc, mar = _score(tr[None], ot[None])
        return float(acc), float(mar), D.argmin(1).cpu().numpy()

    def lda_candidates(self, key, yq, max_bytes=1.5e9):
        """(accuracy, margin) on rows[key] after adding each candidate f; selected features get -inf."""
        R, D0 = self.rows[key], self.dist[key]
        nq = R.shape[0]
        yi = torch.as_tensor(np.asarray(yq), device=DEV)[None, :, None]
        chunk = max(1, int(max_bytes / (nq * self.C * 8 * 3)))
        acc = torch.empty(self.d, dtype=F64, device=DEV)
        mar = torch.empty(self.d, dtype=F64, device=DEV)
        for s in range(0, self.d, chunk):
            f = slice(s, min(s + chunk, self.d))
            T = D0[None] + (R[:, f].T[:, :, None] - self.M[:, f].T[:, None, :]) ** 2 / self.w[f][:, None, None]
            idx = yi.expand(T.shape[0], nq, 1)
            tr = T.gather(2, idx).squeeze(2)
            ot = T.scatter(2, idx, BIG).amin(2)
            acc[f], mar[f] = _score(tr, ot)
        return self._mask(acc), self._mask(mar)


class NNEngine:
    """1-NN of queries against a gallery. valid[i, j] = False forbids gallery row j for query i (other folds only)."""

    def __init__(self, xq, yq, xg, yg, valid=None, max_bytes=3.0e9):
        f32 = lambda a: a if torch.is_tensor(a) else torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)  # noqa: E731
        self.Q, self.Gm = f32(xq), f32(xg)                                       # float32 tensors on DEV may be shared
        yq_t = torch.as_tensor(np.asarray(yq), device=DEV)
        self.yg = torch.as_tensor(np.asarray(yg), device=DEV)
        same = yq_t[:, None] == self.yg[None, :]
        ok = torch.ones_like(same) if valid is None else torch.as_tensor(np.asarray(valid), device=DEV)
        big = torch.tensor(BIG, dtype=torch.float32, device=DEV)
        zero = torch.tensor(0.0, dtype=torch.float32, device=DEV)
        self.pen_hit = torch.where(same & ok, zero, big)
        self.pen_miss = torch.where(~same & ok, zero, big)
        self.pen_any = torch.where(ok, zero, big)
        self.nq, self.ng = same.shape
        self.d = self.Q.shape[1]
        self.D = torch.zeros(self.nq, self.ng, dtype=torch.float32, device=DEV)
        self.chunk = max(1, int(max_bytes / (self.nq * self.ng * 4 * 3)))
        self.selected = []
        self.mask = torch.zeros(self.d, dtype=torch.bool, device=DEV)

    def add(self, j):
        j = int(j)
        self.D += (self.Q[:, j][:, None] - self.Gm[:, j][None, :]) ** 2
        self.selected.append(j)
        self.mask[j] = True

    def reset(self):
        self.D.zero_()
        self.selected = []
        self.mask[:] = False

    def state(self):
        hit = (self.D + self.pen_hit).amin(1)
        miss = (self.D + self.pen_miss).amin(1)
        acc, mar = _score(hit[None].to(F64), miss[None].to(F64))
        return float(acc), float(mar), self.yg[(self.D + self.pen_any).argmin(1)].cpu().numpy()

    def candidates(self, feats=None):
        """(accuracy, margin) after adding each candidate; -inf for selected features (and for features outside feats)."""
        acc = torch.full((self.d,), -float("inf"), dtype=F64, device=DEV)
        mar = torch.full((self.d,), -float("inf"), dtype=F64, device=DEV)
        if feats is None:
            F = torch.arange(self.d, device=DEV)
        else:
            F = feats.to(DEV) if torch.is_tensor(feats) else torch.as_tensor(np.asarray(feats), device=DEV)
        F = F[~self.mask[F]]
        for s in range(0, len(F), self.chunk):
            f = F[s:s + self.chunk]
            T = self.D[None] + (self.Q[:, f].T[:, :, None] - self.Gm[:, f].T[:, None, :]) ** 2
            hit = (T + self.pen_hit[None]).amin(2)
            miss = (T + self.pen_miss[None]).amin(2)
            a, m = _score(hit.to(F64), miss.to(F64))
            acc[f], mar[f] = a, m
        return acc, mar


    def candidates_fast(self, L=128, refine=256, feats=None, max_bytes=1.2e9, by="acc"):
        """Like candidates(), from the L nearest valid hits and misses of each query under the current distances.
        A distance only grows when a feature is added, so a query's value is exact whenever its new nearest hit and miss
        are no farther than the (L+1)-th current ones; `viol` is the fraction of queries without that guarantee.
        The `refine` best candidates are then re-scored exactly. Returns (accuracy, margin, viol)."""
        L = min(L, self.ng - 1)
        vh, ih = torch.topk(self.D + self.pen_hit, L + 1, dim=1, largest=False)
        vm, im = torch.topk(self.D + self.pen_miss, L + 1, dim=1, largest=False)
        bh, bm = vh[:, L], vm[:, L]
        vh, ih, vm, im = vh[:, :L, None], ih[:, :L], vm[:, :L, None], im[:, :L]
        acc = torch.full((self.d,), -float("inf"), dtype=F64, device=DEV)
        mar = torch.full((self.d,), -float("inf"), dtype=F64, device=DEV)
        viol = torch.zeros(self.d, dtype=F64, device=DEV)
        if feats is None:
            F = torch.arange(self.d, device=DEV)
        else:
            F = feats.to(DEV) if torch.is_tensor(feats) else torch.as_tensor(np.asarray(feats), device=DEV)
        F = F[~self.mask[F]]
        chunk = max(1, int(max_bytes / (self.nq * L * 4 * 3)))
        for s in range(0, len(F), chunk):
            f = F[s:s + chunk]
            q, g = self.Q[:, f][:, None, :], self.Gm[:, f]
            hit = (vh + (q - g[ih]) ** 2).amin(1)                                  # (nq, c)
            miss = (vm + (q - g[im]) ** 2).amin(1)
            viol[f] = ((hit > bh[:, None]) | (miss > bm[:, None])).to(F64).mean(0)
            a, m = _score(hit.T.to(F64), miss.T.to(F64))
            acc[f], mar[f] = a, m
        if refine:
            key = mar if by == "margin" else acc + mar * (0.5 / self.nq)
            top = torch.topk(key, min(refine, len(F))).indices
            a, m = self.candidates(top)
            acc[top], mar[top], viol[top] = a[top], m[top], 0.0
        return acc, mar, viol


class CVSweep:
    """Cross-validated ridge LDA: one WithinSweep per fold (training = the other folds, carried rows = the fold).
    A held-out row whose class is absent from its training folds counts as an error (margin -1)."""

    def __init__(self, x, y, fold, ridge=1e-3, kmax=128):
        x, y, fold = np.asarray(x), np.asarray(y), np.asarray(fold)
        self.parts, self.n, self.d, self.miss = [], len(y), x.shape[1], 0
        for k in np.unique(fold):
            tr, va = fold != k, fold == k
            present = np.unique(y[tr])
            ok = np.isin(y[va], present)
            self.miss += int((~ok).sum())
            if ok.sum() == 0:
                continue
            sw = WithinSweep(x[tr], np.searchsorted(present, y[tr]), ridge, rows={"v": x[va][ok]}, kmax=kmax)
            self.parts.append((sw, np.searchsorted(present, y[va][ok]), int(ok.sum())))
        self.selected = []

    def add(self, j):
        for sw, _, _ in self.parts:
            sw.add(j)
        self.selected.append(int(j))

    def state(self):
        st = [(sw.lda_state("v", yv), m) for sw, yv, m in self.parts]
        return sum(s[0] * m for s, m in st) / self.n, (sum(s[1] * m for s, m in st) - self.miss) / self.n

    def candidates(self):
        acc = torch.zeros(self.d, dtype=F64, device=DEV)
        mar = torch.full((self.d,), -self.miss / self.n, dtype=F64, device=DEV)
        for sw, yv, m in self.parts:
            a, g = sw.lda_candidates("v", yv)
            acc += a * (m / self.n)
            mar += g * (m / self.n)
        return acc, mar


class LDAScorer:
    """Adapter: a WithinSweep scored on one of its carried row sets."""

    def __init__(self, sweep, key, yq):
        self.sw, self.key, self.yq = sweep, key, yq
        self.n = sweep.rows[key].shape[0]

    def add(self, j):
        self.sw.add(j)

    def candidates(self):
        return self.sw.lda_candidates(self.key, self.yq)


def greedy_nn(eng, k, also=(), fast=False, by="acc", pool_fn=None):
    """Forward search of an NNEngine. by = "acc": accuracy, ties broken by the margin; by = "margin": the margin alone
    (smoother). pool_fn(t) may restrict the candidates of step t. fast: after the first step the candidates are scored
    from neighbour lists and the best 256 re-scored exactly (the exact best was always among them in our checks)."""
    order, hist = [], []
    for t in range(k):
        pool = pool_fn(t) if pool_fn else None
        if fast and t >= 1:
            acc, mar, _ = eng.candidates_fast(L=256 if t < 5 else 128, refine=256, feats=pool, by=by)
        else:
            acc, mar = eng.candidates(pool)
        s = mar if by == "margin" else acc + mar * (0.5 / eng.nq)
        j = int(torch.argmax(s))
        if not np.isfinite(float(s[j])):
            break
        hist.append((float(acc[j]), float(mar[j])))
        eng.add(j)
        for e in also:
            e.add(j)
        order.append(j)
    return order, np.array(hist)


def greedy(scorer, k, n_eval, also=(), by="acc", pool_fn=None):
    """Forward search on accuracy with ties broken by the margin (worth less than one row), or on the margin alone.
    `also`: engines that follow the path. pool_fn(t) may restrict the candidates of step t."""
    order, hist = [], []
    for t in range(k):
        acc, mar = scorer.candidates()
        s = mar if by == "margin" else acc + mar * (0.5 / n_eval)
        if pool_fn:
            keep = torch.zeros_like(s, dtype=torch.bool)
            keep[torch.as_tensor(np.asarray(pool_fn(t)), device=DEV)] = True
            s = torch.where(keep, s, torch.full_like(s, -float("inf")))
        j = int(torch.argmax(s))
        if not np.isfinite(float(s[j])):
            break
        hist.append((float(acc[j]), float(mar[j])))
        scorer.add(j)
        for e in also:
            e.add(j)
        order.append(j)
    return order, np.array(hist)


def greedy_criterion(sweep, gain_fn, k, stop_at_negative=False):
    """Forward search on a TRAIN criterion of a WithinSweep (gain_fn(sweep) -> gains, larger is better)."""
    order, hist = [], []
    for _ in range(k):
        g = gain_fn(sweep)
        j = int(torch.argmax(g))
        gj = float(g[j])
        if not np.isfinite(gj) or (stop_at_negative and gj <= 0):
            break
        sweep.add(j)
        order.append(j)
        hist.append(gj)
    return order, np.array(hist)


def free():
    if DEV == "cuda":
        torch.cuda.empty_cache()
