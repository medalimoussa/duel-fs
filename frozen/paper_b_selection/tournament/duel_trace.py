#!/usr/bin/env python3
"""Memo 19: DUEL (v1 + pair start with the fast screen, variant v2c_fast) traced to 120 features, with its L1 1-NN
curves on part A and cross-validated on TRAIN (group folds; queries as in stopping.trace), so that the size rule of
item B can be applied to DUEL itself. Output: out/<cfg>/r<rep>/duel120.npz.
Usage: duel_trace.py [cfg ...]            then: duel_trace.py --table"""
from __future__ import annotations

import sys
import time

import numpy as np

import pairstart as PS
import size_rule as SR
import stopping as S
import tourney as T

D = T.DATA
KTR = 120


def trace(cfg, rep):
    ctx = T.Ctx(cfg, rep)
    f = ctx.dir / "duel120.npz"
    if f.exists():
        return
    R = ctx.R
    t0 = time.time()
    sp = T.V["v2c_fast"]
    sc = T.Pair(ctx.stats(sp["ridge"]), sp)
    q = np.arange(len(R.yt)) if len(R.yt) <= 2500 else R.q                 # as in tourney.select (the pair check)
    fold = np.asarray(R.fold_g)
    cv = PS.CVCheck(R.xt[q], R.yt[q], R.xt, R.yt, fold[q][:, None] != fold[None, :])
    o = PS.forward_ps(sc, min(KTR, R.d), sp, cv=cv)
    x, y = np.asarray(R.xt, np.float64), np.asarray(R.yt)
    n = len(y)
    q2 = np.arange(n) if n <= 3000 else R.q                                  # as in stopping.trace (the size rule)
    out = dict(order=np.array(o), accA=S.nn_curve(R.xa, R.ya, R.xt, R.yt, o),
               cv=S.nn_curve(x[q2], y[q2], x, y, o, valid=fold[q2][:, None] != fold[None, :]), nq=np.array(len(q2)),
               starts=np.array(getattr(sc, "pair_starts", []), np.int64), kept=np.array(getattr(sc, "pairs_kept", 0)),
               level=np.array(getattr(sc, "pair_level", np.nan)))
    g = ctx.dir / "stop2_v1.npz"
    out["fullA"] = np.load(g)["fullA"] if g.exists() else np.array(np.nan)
    np.savez(f, **out)
    same = ""
    h = ctx.dir / "v2c_fast.npz"
    if h.exists():
        st = [int(v) for v in np.load(h)["sets"][4] if v >= 0]
        same = f"; first 60 = stored v2c_fast: {o[:len(st)] == st}"
    print(f"[{time.strftime('%H:%M:%S')}] {cfg} r{rep}: {len(o)} features, pair starts at {list(out['starts'])}, "
          f"A at 20/60/end {out['accA'][19] * 100:.1f}/{out['accA'][min(59, len(o) - 1)] * 100:.1f}/{out['accA'][-1] * 100:.1f}"
          f"{same} ({time.time() - t0:.0f} s)", flush=True)
    del sc, cv, ctx
    T.E.free()


def table():
    """Size rules on DUEL's traces, next to the same rules on v1's traces (stop2_v1, item B)."""
    for src, fname in (("v1 (stop2_v1)", "stop2_v1.npz"), ("DUEL (duel120)", "duel120.npz")):
        per = {}
        for cfg in D.ALL_CONFIGS:
            ds = cfg.split(":")[0]
            cur = {}
            for rep in range(D.N_REPS[ds]):
                f = T.OUT / cfg.replace(":", "_") / f"r{rep}" / fname
                if not f.exists():
                    continue
                z = np.load(f)
                nq = int(z["nq"]) if "nq" in z.files else SR.nq_of(cfg, rep)
                for r, v in SR.rules(z, nq).items():
                    cur.setdefault(r, []).append(v)
            if cur and len(cur["fixed 60"]) == D.N_REPS[ds]:
                for r, v in cur.items():
                    per.setdefault(r, {}).setdefault(ds, []).append((np.mean([a for a, _ in v]), np.mean([k for _, k in v])))
        need = {}
        for cfg in D.ALL_CONFIGS:
            need[cfg.split(":")[0]] = need.get(cfg.split(":")[0], 0) + 1
        ds_all = [d for d in need if d in per.get("fixed 60", {}) and len(per["fixed 60"][d]) == need[d]]
        print(f"\n{src}: {len(ds_all)} datasets complete; accuracy on part A / features kept")
        print(f"{'rule':30s} {'board':>6s} {'no mad':>6s} {'k':>4s} | " + " ".join(f"{d[:6]:>11s}" for d in ds_all))
        for r in per:
            acc = {d: np.mean([a for a, _ in per[r][d]]) for d in ds_all}
            kk = {d: np.mean([k for _, k in per[r][d]]) for d in ds_all}
            m2 = np.mean([acc[d] for d in ds_all if d != "madelon"])
            print(f"{r:30s} {np.mean(list(acc.values())):6.2f} {m2:6.2f} {np.mean(list(kk.values())):4.0f} | "
                  + " ".join(f"{acc[d]:5.1f}/{kk[d]:4.0f} " for d in ds_all))


if __name__ == "__main__":
    if sys.argv[1:] == ["--table"]:
        table()
    else:
        for cfg in sys.argv[1:] or D.ALL_CONFIGS:
            for rep in range(D.N_REPS[cfg.split(":")[0]]):
                trace(cfg, rep)
