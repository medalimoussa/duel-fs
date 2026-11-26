#!/usr/bin/env python3
"""Rethink 2026-11 runner (protocol: 00_protocol_2026-11-10.md). One replicate of one config per call; stages are cached.

  paths   orders of the fast selectors from TRAIN: trace (SFS), csfs, soft, fisher, random          -> orders.npz
  slow    reference selectors (mrmr_mid, jmi, cmim, relieff), CPU                                    -> orders_slow.npz
  search  greedy searches: oracle on A (or_nn, or_lda), cross-validated on TRAIN with group folds
          (cvg_nn, cvg_lda) and with random folds where groups exist (cvr_nn, cvr_lda)                -> searches.npz
  eval    every order: accuracy of each prefix on A and B (1-NN, ridge LDA), shrinkage LDA and predictions at
          checkpoints, training criteria along the path, per-step descriptors                         -> eval.npz
  cf      step analysis along the SFS path: for every candidate, its score under each TRAIN criterion and its true
          gain on A and on B                                                                          -> cf.npz
  land    landscape: ~2,000 subsets with TRAIN properties and accuracy on A and B                     -> land.npz

Usage: run_rethink.py --cfg KTH:classical --rep 0 --stages paths,search,eval,cf,land"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import data as DATA  # noqa: E402
import engines as E  # noqa: E402
import fsb  # noqa: E402

OUT = HERE / "out"
FAST_SEL = ["trace", "csfs", "soft", "fisher", "random"]
SLOW_SEL = ["mrmr_mid", "jmi", "cmim", "relieff"]
CKPT = [5, 10, 20, 40, 60, 100]
CF_T = [0, 2, 5, 12, 30, 60]
RIDGE = 1e-3
DEV = E.DEV


def code_hash():
    h = hashlib.sha256()
    for f in (HERE / "engines.py", HERE / "data.py", HERE / "run_rethink.py", HERE.parent / "code/fsb.py"):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


class Rep:
    def __init__(self, cfg, rep):
        D = DATA.load(cfg)
        tr, a, b = D["reps"][rep]
        present = np.unique(D["y"][tr])
        a, b = a[np.isin(D["y"][a], present)], b[np.isin(D["y"][b], present)]
        ms = fsb.zfit(D["X"][tr])
        self.xt, self.xa, self.xb = (fsb.zapply(D["X"][i], ms) for i in (tr, a, b))
        self.yt, self.ya, self.yb = (np.searchsorted(present, D["y"][i]) for i in (tr, a, b))
        self.fam = D["fam"]
        self.grouped = D["groups"] is not None
        self.fold_g, self.fold_r = DATA.cv_folds(D, tr, seed=rep)
        self.cells = None
        if self.grouped:
            g = D["groups"][tr]
            self.cells = self.yt * (int(g.max()) + 1) + g
        self.cfg, self.rep, self.d = cfg, rep, self.xt.shape[1]
        self.C = int(self.yt.max()) + 1
        self.K = int(min(100, self.d, max(10, len(self.yt) - self.C - 5)))
        self.Ks = self.K if self.d <= 3000 else min(60, self.K)
        rng = np.random.default_rng(7 + rep)                       # CV queries for 1-NN: at most 2,500 TRAIN rows
        self.q = np.sort(rng.permutation(len(self.yt))[:2500])
        self.dir = OUT / cfg.replace(":", "_") / f"r{rep}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def nn_cv(self, fold):
        return E.NNEngine(self.xt[self.q], self.yt[self.q], self.xt, self.yt, valid=fold[self.q][:, None] != fold[None, :])

    def fast_nn(self, eng):
        return self.d * eng.nq * eng.ng > 2e9

    def orders(self):
        o = {}
        for f in ("orders.npz", "orders_slow.npz", "searches.npz"):
            if (self.dir / f).exists():
                z = np.load(self.dir / f)
                o.update({k: z[k] for k in z.files if not k.startswith("hist_") and k != "code"})
        return o


def log(R, msg):
    print(f"[{time.strftime('%H:%M:%S')}] {R.cfg} r{R.rep} {msg}", flush=True)


# ----------------------------------------------------------------------------- paths
def stage_paths(R, names, fname):
    f = R.dir / fname
    have = dict(np.load(f)) if f.exists() else {}
    for name in names:
        if name in have:
            continue
        t0 = time.time()
        if name == "trace":
            o = fsb.select_trace(R.xt, R.yt, R.K)
        elif name == "csfs":
            o = fsb.select_csfs(R.xt, R.yt, R.K, 0.95)
        elif name == "soft":
            o = fsb.select_soft(R.xt, R.yt, R.K)
        elif name == "random":
            o = np.random.default_rng(1000 + R.rep).permutation(R.d)[:R.K]
        else:
            import fs_benchmark as fb
            o = fb.select(name, R.xt, R.yt, R.K)
        have[name] = np.asarray([int(i) for i in o], np.int64)
        have["code"] = np.array(code_hash())
        np.savez(f, **have)
        log(R, f"path {name}: {len(have[name])} features ({time.time() - t0:.0f} s)")
        E.free()


# ----------------------------------------------------------------------------- searches
def stage_search(R):
    f = R.dir / "searches.npz"
    have = dict(np.load(f)) if f.exists() else {}

    def done(name, order, hist, t0):
        have[name] = np.asarray(order, np.int64); have["hist_" + name] = hist; have["code"] = np.array(code_hash())
        np.savez(f, **have)
        log(R, f"search {name}: {len(order)} steps, final criterion {hist[-1, 0] * 100:.2f} ({time.time() - t0:.0f} s)")
        E.free()

    if "or_nn" not in have:
        t0 = time.time(); eng = E.NNEngine(R.xa, R.ya, R.xt, R.yt)
        done("or_nn", *E.greedy_nn(eng, R.Ks, fast=R.fast_nn(eng)), t0); del eng
    if "or_lda" not in have:
        t0 = time.time(); sw = E.WithinSweep(R.xt, R.yt, RIDGE, rows={"a": R.xa})
        done("or_lda", *E.greedy(E.LDAScorer(sw, "a", R.ya), R.Ks, len(R.ya)), t0); del sw
    for tag, fold in (("cvg", R.fold_g), ("cvr", R.fold_r)):
        if tag == "cvr" and not R.grouped:
            continue
        if f"{tag}_nn" not in have:
            t0 = time.time(); eng = R.nn_cv(fold)
            done(f"{tag}_nn", *E.greedy_nn(eng, R.Ks, fast=R.fast_nn(eng)), t0); del eng
        if f"{tag}_lda" not in have:
            t0 = time.time(); cv = E.CVSweep(R.xt, R.yt, fold, RIDGE)
            done(f"{tag}_lda", *E.greedy(cv, R.Ks, len(R.yt)), t0); del cv


# ----------------------------------------------------------------------------- evaluation of every order
def stage_eval(R):
    f = R.dir / "eval.npz"
    orders = R.orders()
    have = dict(np.load(f)) if f.exists() else {}
    absc = fsb.abs_corr(R.xt)
    sw0 = E.WithinSweep(R.xt, R.yt, RIDGE)
    rel = sw0.lh().cpu().numpy()                                    # univariate relevance (mean pairwise separation)
    rel_rank = np.argsort(np.argsort(-rel)) / max(R.d - 1, 1)       # 0 = most relevant
    del sw0
    ea, eb = E.NNEngine(R.xa, R.ya, R.xt, R.yt), E.NNEngine(R.xb, R.yb, R.xt, R.yt)
    ck = [n for n in CKPT if n <= R.K]
    for name, o in orders.items():
        if f"cur_{name}" in have:
            continue
        t0 = time.time()
        ea.reset(); eb.reset()
        sw = E.WithinSweep(R.xt, R.yt, RIDGE, rows={"a": R.xa, "b": R.xb}, cells=R.cells)
        ts = fsb.TraceSweep(R.xt, R.yt)
        cur = np.zeros((4, len(o)), np.float32)                     # nn A, nn B, ridge LDA A, ridge LDA B
        crit = np.zeros((6, len(o)), np.float32)                    # pillai, mean pair d2, min pair d2, phi, hphi, ghphi
        desc = np.zeros((2, len(o)), np.float32)                    # relevance rank, max |rho| to the features before it
        pred = np.zeros((len(ck), 4, max(len(R.ya), len(R.yb))), np.int16) - 1
        sk = np.full((len(ck), 2), np.nan, np.float32)              # shrinkage LDA (sklearn) on A and B at the checkpoints
        J, red = 0.0, np.zeros(R.d)
        for t, j in enumerate(o):
            j = int(j)
            J += float(ts.gains()[j]); ts.add(j)
            desc[:, t] = rel_rank[j], red[j]
            red = np.maximum(red, absc[:, j])
            ea.add(j); eb.add(j); sw.add(j)
            sa, sb, la, lb = ea.state(), eb.state(), sw.lda_state("a", R.ya), sw.lda_state("b", R.yb)
            cur[:, t] = sa[0], sb[0], la[0], lb[0]
            d2 = sw.pair[sw.iu, sw.ju]
            crit[:, t] = (J, float(d2.mean()), float(d2.min()), sw.pair_criterion("phi"), sw.pair_criterion("hphi"),
                          sw.pair_criterion("ghphi") if R.grouped else np.nan)
            if t + 1 in ck:
                i = ck.index(t + 1)
                for q, p in enumerate((sa[2], sb[2], la[2], lb[2])):
                    pred[i, q, :len(p)] = p
                pa, pb = fsb.lda_fit_predict(R.xt, R.yt, [R.xa, R.xb], [int(v) for v in o[:t + 1]])
                sk[i] = np.mean(pa == R.ya), np.mean(pb == R.yb)
        have.update({f"cur_{name}": cur, f"crit_{name}": crit, f"desc_{name}": desc, f"pred_{name}": pred, f"sk_{name}": sk})
        del sw
        log(R, f"eval {name}: nn A/B {cur[0, -1] * 100:.1f}/{cur[1, -1] * 100:.1f}, ridge LDA A/B {cur[2, -1] * 100:.1f}/{cur[3, -1] * 100:.1f} "
               f"at n = {len(o)} ({time.time() - t0:.0f} s)")
    if "full" not in have:
        nn = [np.mean(fsb.nn_predict_full(R.xt, R.yt, x) == y) for x, y in ((R.xa, R.ya), (R.xb, R.yb))]
        ld = [np.mean(fsb.lda_predict_full(R.xt, R.yt, x) == y) for x, y in ((R.xa, R.ya), (R.xb, R.yb))]
        have["full"] = np.array(nn + ld, np.float32)                # nn A, nn B, shrinkage LDA A, shrinkage LDA B
        log(R, f"eval all features: nn A/B {nn[0] * 100:.1f}/{nn[1] * 100:.1f}, shrinkage LDA A/B {ld[0] * 100:.1f}/{ld[1] * 100:.1f}")
    have.update(ckpt=np.array(ck), ya=R.ya, yb=R.yb, code=np.array(code_hash()))
    np.savez_compressed(f, **have)
    del ea, eb
    E.free()


# ----------------------------------------------------------------------------- step analysis along the SFS path
CF_NAMES = ["nnA_acc", "nnA_mar", "nnB_acc", "nnB_mar", "ldaA_acc", "ldaA_mar", "ldaB_acc", "ldaB_mar",          # true gains
            "trace", "lh", "phi", "bhat", "hphi", "ghphi", "gdeb", "soft", "red", "forbid",                    # TRAIN criteria
            "cvg_nn_acc", "cvg_nn_mar", "cvr_nn_acc", "cvr_nn_mar", "cvg_lda_acc", "cvg_lda_mar", "cvr_lda_acc", "cvr_lda_mar"]


def stage_cf(R):
    f = R.dir / "cf.npz"
    if f.exists():
        return
    path = [int(j) for j in R.orders()["trace"]]
    T = [t for t in CF_T if t < len(path)]
    absc = fsb.abs_corr(R.xt)
    lab = fsb.components(absc, 0.95)
    out = np.full((len(T), len(CF_NAMES), R.d), np.nan, np.float32)
    base = np.full((len(T), len(CF_NAMES)), np.nan, np.float32)
    viol = np.zeros((len(T), 4), np.float32)
    ix = {n: i for i, n in enumerate(CF_NAMES)}
    nn_keys = ["nnA", "nnB", "cvg_nn", "cvr_nn"]

    def put(ci, t, name, vals, b=0.0):
        v = vals.cpu().numpy() if torch.is_tensor(vals) else np.asarray(vals, np.float64)
        v = np.where(np.isfinite(v), v - b, np.nan)
        v[path[:t]] = np.nan
        out[ci, ix[name]] = v
        base[ci, ix[name]] = b

    def run(build, evaluate):
        """Replay the path with one group of engines (bounded GPU memory), evaluating all candidates at each checkpoint."""
        eng = build()
        done = 0
        for ci, t in enumerate(T):
            t0 = time.time()
            for j in path[done:t]:
                for e in eng.values():
                    e.add(j)
            done = t
            evaluate(eng, ci, t)
            log(R, f"cf {'+'.join(eng)} t = {t} ({time.time() - t0:.0f} s)")
        del eng
        E.free()

    def ev_lin(eng, ci, t):
        ts, sw = eng["ts"], eng["sw"]
        for key, yq, k in (("a", R.ya, "ldaA"), ("b", R.yb, "ldaB")):
            st = sw.lda_state(key, yq)
            acc, mar = sw.lda_candidates(key, yq)
            put(ci, t, f"{k}_acc", acc, st[0]); put(ci, t, f"{k}_mar", mar, st[1])
        g = ts.gains()
        put(ci, t, "trace", g); put(ci, t, "lh", sw.lh()); put(ci, t, "phi", sw.peb("phi")); put(ci, t, "bhat", sw.peb("bhat"))
        put(ci, t, "hphi", sw.peb("hphi"))
        if R.grouped:
            put(ci, t, "ghphi", sw.peb("ghphi")); put(ci, t, "gdeb", sw.gdeb())
        sel = np.zeros(R.d, bool); sel[path[:t]] = True
        red = absc[:, path[:t]].max(1) if t else np.zeros(R.d)
        gm = np.where(sel, np.nan, g)
        lo, hi = np.nanmin(gm), np.nanmax(gm)
        put(ci, t, "soft", (gm - lo) / max(hi - lo, 1e-12) - 0.25 * red)
        put(ci, t, "red", red); put(ci, t, "forbid", np.isin(lab, lab[path[:t]]).astype(np.float64))

    def ev_nn(eng, ci, t):
        for k, e in eng.items():
            st = e.state()
            if t == 0 or not R.fast_nn(e):
                acc, mar = e.candidates()
            else:
                acc, mar, v = e.candidates_fast(L=256 if t <= 5 else 128, refine=512)
                sel = torch.zeros(R.d, dtype=torch.bool, device=DEV); sel[path[:t]] = True
                viol[ci, nn_keys.index(k)] = float(v[~sel].mean())
            put(ci, t, f"{k}_acc", acc, st[0]); put(ci, t, f"{k}_mar", mar, st[1])

    def ev_cv(eng, ci, t):
        for k, c in eng.items():
            st = c.state()
            acc, mar = c.candidates()
            put(ci, t, f"{k}_acc", acc, st[0]); put(ci, t, f"{k}_mar", mar, st[1])

    xt32 = torch.as_tensor(R.xt, dtype=torch.float32, device=DEV)
    run(lambda: {"ts": fsb.TraceSweep(R.xt, R.yt), "sw": E.WithinSweep(R.xt, R.yt, RIDGE, rows={"a": R.xa, "b": R.xb}, cells=R.cells)}, ev_lin)
    run(lambda: {"nnA": E.NNEngine(R.xa, R.ya, xt32, R.yt), "nnB": E.NNEngine(R.xb, R.yb, xt32, R.yt)}, ev_nn)
    for tag, fold in (("cvg", R.fold_g), ("cvr", R.fold_r)):
        if tag == "cvr" and not R.grouped:
            continue
        run(lambda: {f"{tag}_nn": E.NNEngine(xt32[torch.as_tensor(R.q, device=DEV)], R.yt[R.q], xt32, R.yt,
                                             valid=fold[R.q][:, None] != fold[None, :])}, ev_nn)
        run(lambda: {f"{tag}_lda": E.CVSweep(R.xt, R.yt, fold, RIDGE)}, ev_cv)
    np.savez_compressed(f, out=out.astype(np.float16), base=base, names=np.array(CF_NAMES), T=np.array(T), path=np.array(path),
                        viol=viol, lab=lab.astype(np.int32), code=np.array(code_hash()))
    del xt32
    E.free()


# ----------------------------------------------------------------------------- landscape of subsets
LAND_NAMES = ["nnA", "nnB", "ldaA", "ldaB",                                                # held-out accuracy
              "pillai", "lh", "minpair", "phi", "bhat", "hphi", "ghphi",                   # TRAIN criteria
              "cvg_nn", "cvg_nn_mar", "cvr_nn", "cvr_nn_mar", "cvg_lda", "cvr_lda",        # cross-validated on TRAIN
              "rel_mean", "rho_mean", "rho_partner", "eff_rank", "eff_rank_within", "n_fam"]


class Land:
    """Properties of arbitrary subsets, on the GPU."""

    def __init__(self, R):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=DEV)  # noqa: E731
        self.R = R
        self.xt, self.xa, self.xb = t(R.xt), t(R.xa), t(R.xb)
        self.yt = torch.as_tensor(R.yt, device=DEV); self.ya = torch.as_tensor(R.ya, device=DEV); self.yb = torch.as_tensor(R.yb, device=DEV)
        C, n = R.C, len(R.yt)
        self.oh = E._onehot(R.yt, C); self.nc = self.oh.sum(0)
        self.M = (self.oh.T @ self.xt) / self.nc[:, None]
        self.xc = self.xt - self.M[self.yt]
        self.dof = float(max(n - C, 1))
        self.iu, self.ju = torch.triu_indices(C, C, 1, device=DEV)
        self.qn = (1 / self.nc)[self.iu] + (1 / self.nc)[self.ju]
        gm = self.xt.mean(0)
        self.xg, self.r = self.xt - gm, self.M - gm                                   # Pillai as in fsb.TraceSweep
        self.wt = 1.0 / (C * self.nc[self.yt])
        self.vg = None
        if R.grouped:
            ids, inv = np.unique(R.cells, return_inverse=True)
            oc = E._onehot(inv, len(ids)); ncell = oc.sum(0)
            G = (oc.T @ self.xt) / ncell[:, None]
            cls = torch.zeros(len(ids), dtype=torch.long, device=DEV); cls[torch.as_tensor(inv, device=DEV)] = self.yt
            cc = E._onehot(cls.cpu().numpy(), C); mc = cc.sum(0)
            self.Gd = G - ((cc.T @ G) / mc[:, None])[cls]                               # cell means around their class
            self.cc, self.mc = cc, mc
            qc = cc.T @ ((ncell / self.nc[cls]) ** 2)
            self.qg = qc[self.iu] + qc[self.ju]
        self.folds = {"cvg": R.fold_g, "cvr": R.fold_r}
        self.pen = {}
        yq = self.yt[torch.as_tensor(R.q, device=DEV)]
        for k, fold in self.folds.items():
            ok = torch.as_tensor(fold[R.q][:, None] != fold[None, :], device=DEV)
            same = yq[:, None] == self.yt[None, :]
            self.pen[k] = (torch.where(same & ok, 0.0, E.BIG), torch.where(~same & ok, 0.0, E.BIG))
        self.q = torch.as_tensor(R.q, device=DEV)
        sw0 = E.WithinSweep(R.xt, R.yt, RIDGE)
        self.rel = sw0.lh().cpu().numpy()
        del sw0
        self.famid = np.unique(R.fam, return_inverse=True)[1]

    def _lda(self, xtr, ytr, xq, yq, C):
        oh = E._onehot(ytr.cpu().numpy(), C); nc = oh.sum(0)
        ok = nc > 0
        M = (oh.T @ xtr) / nc.clamp_min(1)[:, None]
        xc = xtr - M[ytr]
        W = xc.T @ xc / max(len(ytr) - int(ok.sum()), 1) + RIDGE * torch.eye(xtr.shape[1], dtype=torch.float64, device=DEV)
        Wi = torch.linalg.inv(W)
        diff = xq[:, None, :] - M[None, :, :]
        D = torch.einsum("qck,kl,qcl->qc", diff, Wi, diff)
        D[:, ~ok] = E.BIG
        return float((D.argmin(1) == yq).double().mean())

    def props(self, S):
        R = self.R
        S_t = torch.as_tensor(np.asarray(S), device=DEV)
        k = len(S)
        xt, xa, xb = self.xt[:, S_t], self.xa[:, S_t], self.xb[:, S_t]
        out = dict.fromkeys(LAND_NAMES, np.nan)
        eye = torch.eye(k, dtype=torch.float64, device=DEV)
        # held-out accuracy
        for key, xq, yq in (("A", xa, self.ya), ("B", xb, self.yb)):
            out["nn" + key] = float((self.yt[torch.cdist(xq, xt).argmin(1)] == yq).double().mean())
        xc, M = self.xc[:, S_t], self.M[:, S_t]
        W = xc.T @ xc / self.dof + RIDGE * eye
        Wi = torch.linalg.inv(W)
        for key, xq, yq in (("A", xa, self.ya), ("B", xb, self.yb)):
            diff = xq[:, None, :] - M[None, :, :]
            out["lda" + key] = float((torch.einsum("qck,kl,qcl->qc", diff, Wi, diff).argmin(1) == yq).double().mean())
        # TRAIN criteria
        dm = M[self.iu] - M[self.ju]
        d2 = torch.einsum("pk,kl,pl->p", dm, Wi, dm)
        ts_ = self.dof / max(self.dof - k, 1.0); cp = max(self.dof - k - 1.0, 0.0) / self.dof

        def honest(bias):
            de = (cp * d2 - bias).clamp_min(0)
            return float(torch.special.ndtr(-de / (2 * ((de + bias) * ts_).sqrt() + 1e-12)).mean())
        out.update(lh=float(d2.mean()), minpair=float(d2.min()), phi=float(torch.special.ndtr(-d2.clamp_min(0).sqrt() / 2).mean()),
                   bhat=float(torch.exp(-d2 / 8).mean()), hphi=honest(k * self.qn))
        if R.grouped:
            Gd = self.Gd[:, S_t]
            ok = self.mc >= 2
            VG = sum((Gd[self.cc[:, c] > 0].T @ Gd[self.cc[:, c] > 0]) / (self.mc[c] - 1) for c in torch.nonzero(ok).flatten()) / int(ok.sum())
            out["ghphi"] = honest(k * self.qn + float((Wi * VG).sum()) * self.qg)
        xg, r = self.xg[:, S_t], self.r[:, S_t]
        Tm = (xg * self.wt[:, None]).T @ xg + 1e-9 * eye
        out["pillai"] = float(torch.einsum("ck,kl,cl->c", r, torch.linalg.inv(Tm), r).mean())
        # cross-validated on TRAIN
        D = torch.cdist(xt[self.q], xt) ** 2
        for key in ("cvg", "cvr"):
            if key == "cvr" and not R.grouped:
                continue
            hit = (D + self.pen[key][0]).amin(1); miss = (D + self.pen[key][1]).amin(1)
            out[key + "_nn"] = float((hit < miss).double().mean())
            out[key + "_nn_mar"] = float(((miss - hit) / (miss + hit + 1e-12)).mean())
            fold = self.folds[key]; acc = 0.0
            for f in np.unique(fold):
                tr = torch.as_tensor(fold != f, device=DEV); va = ~tr
                acc += self._lda(xt[tr], self.yt[tr], xt[va], self.yt[va], R.C) * float(va.sum())
            out[key + "_lda"] = acc / len(R.yt)
        # relevance, redundancy, diversity
        Cm = torch.corrcoef(xt.T).nan_to_num(0.0) if k > 1 else eye
        off = Cm.abs() - torch.eye(k, device=DEV, dtype=torch.float64)
        ev = torch.linalg.eigvalsh(Cm).clamp_min(0)
        sd = W.diagonal().sqrt()
        evw = torch.linalg.eigvalsh(W / sd[:, None] / sd[None, :]).clamp_min(0)
        out.update(rel_mean=float(self.rel[S].mean()), rho_mean=float(off.sum() / max(k * (k - 1), 1)),
                   rho_partner=float((off.max(1).values >= 0.9).double().mean()),
                   eff_rank=float(ev.sum() ** 2 / (ev ** 2).sum()), eff_rank_within=float(evw.sum() ** 2 / (evw ** 2).sum()),
                   n_fam=float(len(np.unique(self.famid[S]))))
        return [out[n] for n in LAND_NAMES]


def sample_sets(R, orders, rel):
    rng = np.random.default_rng(31 + R.rep)
    top = np.argsort(-rel)
    sets = []                                                       # (kind, size, indices)
    sizes = [n for n in (10, 30, 60) if n <= R.Ks]
    for n in sizes:
        sets += [("uniform", n, rng.choice(R.d, n, replace=False)) for _ in range(150)]
        for q in (0.02, 0.10, 0.30):
            pool = top[:max(n + 5, int(q * R.d))]
            sets += [(f"top{int(q * 100)}", n, rng.choice(pool, n, replace=False)) for _ in range(60)]
        pool10 = top[:max(n + 5, int(0.10 * R.d))]
        for name, o in orders.items():
            if len(o) < n:
                continue
            base = np.asarray(o[:n])
            sets.append((name, n, base))
            if name in ("trace", "soft", "or_nn", "or_lda", "cvg_nn", "cvg_lda"):
                for frac in (0.25, 0.5):
                    for _ in range(30):
                        s = base.copy()
                        out_i = rng.choice(n, int(frac * n), replace=False)
                        cand = np.setdiff1d(pool10 if rng.random() < 0.5 else np.arange(R.d), base)
                        if len(cand) < len(out_i):
                            cand = np.setdiff1d(np.arange(R.d), base)
                        s[out_i] = rng.choice(cand, len(out_i), replace=False)
                        sets.append((f"{name}~{int(frac * 100)}", n, s))
    return sets


def stage_land(R):
    f = R.dir / "land.npz"
    if f.exists():
        return
    t0 = time.time()
    L = Land(R)
    sets = sample_sets(R, R.orders(), L.rel)
    vals = np.zeros((len(sets), len(LAND_NAMES)), np.float32)
    for i, (_, _, s) in enumerate(sets):
        vals[i] = L.props(np.asarray(s))
    kmax = max(len(s) for _, _, s in sets)
    idx = np.full((len(sets), kmax), -1, np.int32)
    for i, (_, _, s) in enumerate(sets):
        idx[i, :len(s)] = s
    np.savez_compressed(f, vals=vals, names=np.array(LAND_NAMES), kind=np.array([k for k, _, _ in sets]),
                        size=np.array([n for _, n, _ in sets]), idx=idx, code=np.array(code_hash()))
    log(R, f"land: {len(sets)} subsets ({time.time() - t0:.0f} s)")
    del L
    E.free()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--stages", default="paths,search,eval,cf,land")
    a = ap.parse_args()
    R = Rep(a.cfg, a.rep)
    log(R, f"start: TRAIN {R.xt.shape}, A {len(R.ya)}, B {len(R.yb)}, classes {R.C}, grouped {R.grouped}, K {R.K}, Ks {R.Ks}")
    for s in a.stages.split(","):
        t0 = time.time()
        if s == "paths":
            stage_paths(R, FAST_SEL, "orders.npz")
        elif s == "slow":
            stage_paths(R, SLOW_SEL, "orders_slow.npz")
        elif s == "search":
            stage_search(R)
        elif s == "eval":
            stage_eval(R)
        elif s == "cf":
            stage_cf(R)
        elif s == "land":
            stage_land(R)
        else:
            raise ValueError(s)
        log(R, f"stage {s} finished ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
