#!/usr/bin/env python3
"""Rethink 2026-11: first prototypes of candidate selectors, on development data only (protocol 00_protocol_2026-11-10.md).
Every prototype uses TRAIN only. Orders go to proto.npz (with hist_<name>: cross-validated accuracy and margin after each
step) and their curves on A and B to proto_eval.npz, in the format of run_rethink.py (cur_<name>: 1-NN A, 1-NN B,
ridge LDA A, ridge LDA B per prefix; sk_<name>: shrinkage LDA at checkpoints).

Criteria computed on all of TRAIN (LDA metric):
  g_lh     greedy on the mean pairwise squared Mahalanobis distance (the within-class twin of SFS)
  g_phi    greedy on the pairwise Gaussian error sum (plug-in): concentrates on the class pairs still confused
  g_hphi   the same with the finite-sample correction; g_ghphi adds the group term; g_gdeb = group-debiased separation
Honest criteria (cross-validated inside TRAIN, the step analysis found them at the noise ceiling), driven by the MARGIN:
  gm_nn    greedy on the group-fold 1-NN margin              gm_lda   greedy on the group-fold ridge-LDA margin
  gmw_nn   gm_nn WITH replacement: a feature may be taken again, which acts as an integer weight
  gms_nn   gm_nn restricted, at each step, to the 5% of candidates with the largest SFS (trace) gain; gms_lda likewise
  rm_nn    the same with random folds (grouped data only), to isolate the effect of group folds; rm_lda likewise

Usage: run_proto.py --cfg KTH:classical --rep 0"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engines as E  # noqa: E402
import run_rethink as RR  # noqa: E402
import fsb  # noqa: E402


class NNRepeat(E.NNEngine):
    """An NNEngine whose features stay eligible after selection: taking a feature again doubles its weight."""

    def add(self, j):
        super().add(j)
        self.mask[int(j)] = False


def evaluate(R, name, o, have):
    ea, eb = E.NNEngine(R.xa, R.ya, R.xt, R.yt), E.NNEngine(R.xb, R.yb, R.xt, R.yt)
    sw = E.WithinSweep(R.xt, R.yt, RR.RIDGE, rows={"a": R.xa, "b": R.xb})
    ck = [n for n in RR.CKPT if n <= len(o)]
    cur = np.zeros((4, len(o)), np.float32)
    sk = np.full((len(ck), 2), np.nan, np.float32)
    seen = set()
    la = lb = (0.0, 0.0, None)
    for t, j in enumerate(o):
        j = int(j)
        ea.add(j); eb.add(j)
        if j not in seen:                                           # LDA does not change when a feature is repeated
            sw.add(j); seen.add(j)
            la, lb = sw.lda_state("a", R.ya), sw.lda_state("b", R.yb)
        cur[:, t] = ea.state()[0], eb.state()[0], la[0], lb[0]
        if t + 1 in ck:
            pa, pb = fsb.lda_fit_predict(R.xt, R.yt, [R.xa, R.xb], sorted(seen))
            sk[ck.index(t + 1)] = np.mean(pa == R.ya), np.mean(pb == R.yb)
    have.update({f"cur_{name}": cur, f"sk_{name}": sk, f"nuniq_{name}": np.array(len(seen))})
    del ea, eb, sw
    E.free()
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--rep", type=int, required=True)
    a = ap.parse_args()
    R = RR.Rep(a.cfg, a.rep)
    fo, fe = R.dir / "proto.npz", R.dir / "proto_eval.npz"
    orders = dict(np.load(fo)) if fo.exists() else {}
    have = dict(np.load(fe)) if fe.exists() else {}
    n_pool = max(50, int(0.05 * R.d))

    def save():
        orders["code"] = np.array(RR.code_hash())
        np.savez(fo, **orders)

    def crit(name, gain):
        if name in orders:
            return
        t0 = time.time()
        sw = E.WithinSweep(R.xt, R.yt, RR.RIDGE, cells=R.cells)
        o, h = E.greedy_criterion(sw, gain, R.Ks)
        orders[name] = np.asarray(o, np.int64)
        neg = np.flatnonzero(h <= 0)
        orders["stop_" + name] = np.array(int(neg[0]) if len(neg) else len(o))
        RR.log(R, f"proto {name}: {len(o)} features, first non-positive gain at {int(orders['stop_' + name])} ({time.time() - t0:.0f} s)")
        del sw
        E.free()
        save()

    def pool_of(ts):
        def fn(t):
            g = ts.gains()
            return np.argsort(-g, kind="stable")[:n_pool]
        return fn

    def honest(name, readout, fold, repeat=False, screen=False):
        if name in orders:
            return
        t0 = time.time()
        ts = fsb.TraceSweep(R.xt, R.yt) if screen else None
        kw = dict(by="margin", also=[ts] if screen else (), pool_fn=pool_of(ts) if screen else None)
        if readout == "nn":
            eng = (NNRepeat if repeat else E.NNEngine)(R.xt[R.q], R.yt[R.q], R.xt, R.yt, valid=fold[R.q][:, None] != fold[None, :])
            o, h = E.greedy_nn(eng, R.Ks, fast=R.fast_nn(eng), **kw)
        else:
            eng = E.CVSweep(R.xt, R.yt, fold, RR.RIDGE)
            o, h = E.greedy(eng, R.Ks, len(R.yt), **kw)
        orders[name] = np.asarray(o, np.int64); orders["hist_" + name] = h
        orders["stop_" + name] = np.array(int(np.argmax(h[:, 1])) + 1)
        RR.log(R, f"proto {name}: {len(o)} picks ({len(set(o))} distinct), CV accuracy {h[-1, 0] * 100:.1f}, margin peaks at n = {int(orders['stop_' + name])} ({time.time() - t0:.0f} s)")
        del eng
        E.free()
        save()

    crit("g_lh", lambda s: s.lh())
    crit("g_phi", lambda s: s.peb("phi"))
    crit("g_hphi", lambda s: s.peb("hphi"))
    if R.grouped:
        crit("g_ghphi", lambda s: s.peb("ghphi"))
        crit("g_gdeb", lambda s: s.gdeb())
    honest("gm_lda", "lda", R.fold_g)
    honest("gms_lda", "lda", R.fold_g, screen=True)
    honest("gm_nn", "nn", R.fold_g)
    honest("gms_nn", "nn", R.fold_g, screen=True)
    if R.grouped:
        honest("rm_lda", "lda", R.fold_r)
    if R.d <= 1000 and "nnw" not in orders:                         # accuracy-driven 1-NN wrapper WITH replacement (small banks)
        t0 = time.time()
        eng = NNRepeat(R.xt[R.q], R.yt[R.q], R.xt, R.yt, valid=R.fold_g[R.q][:, None] != R.fold_g[None, :])
        o, h = E.greedy_nn(eng, R.Ks, fast=R.fast_nn(eng))
        orders["nnw"] = np.asarray(o, np.int64); orders["hist_nnw"] = h
        RR.log(R, f"proto nnw: {len(o)} picks ({len(set(o))} distinct), CV accuracy {h[-1, 0] * 100:.1f} ({time.time() - t0:.0f} s)")
        del eng
        E.free()
        save()
    base = R.orders()                                               # hybrids: an honest head, then SFS given the head
    for tag, src in (("nn", "cvg_nn"), ("lda", "cvg_lda")):
        for m in (10, 20):
            name = f"hyb{m}_{tag}"
            if name in orders or src not in base or len(base[src]) < m:
                continue
            ts = fsb.TraceSweep(R.xt, R.yt)
            o = [int(j) for j in base[src][:m]]
            for j in o:
                ts.add(j)
            while len(o) < R.Ks:
                j = int(np.argmax(ts.gains()))
                ts.add(j); o.append(j)
            orders[name] = np.asarray(o, np.int64)
    save()
    for name, o in orders.items():
        if name.startswith(("stop_", "hist_")) or name == "code" or f"cur_{name}" in have:
            continue
        cur = evaluate(R, name, o, have)
        RR.log(R, f"proto eval {name}: nn A/B {cur[0, -1] * 100:.1f}/{cur[1, -1] * 100:.1f}, ridge LDA A/B {cur[2, -1] * 100:.1f}/{cur[3, -1] * 100:.1f} at n = {len(o)}")
    np.savez_compressed(fe, **have)


if __name__ == "__main__":
    main()
