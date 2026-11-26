#!/usr/bin/env python3
"""Runs the added selectors (added.py) under the registered treatment (PLAN.md, part B). Exploratory.

The data, the z-score, the folds, the queries, K, the curves and the size rule are those of the frozen modules
(competitors/harness.py, tournament/duel.py), imported read-only. Results go to exploratory/results/, never to
heldback/results/ or tournament/out/.

  run_added.py dev  NAMES [CFG ...]         development check (part A as test): results/dev/<cfg>/r<rep>/<name>.npz
  run_added.py heldback NAMES BUNDLE        one held-back bundle, every replicate: results/heldback/<bundle>/r<r>/<name>.npz
NAMES = comma-separated names of added.SELECTORS. A finished result is never recomputed. A selector that raises is
reported in <name>.failed.json (reason, device); with CUDA_VISIBLE_DEVICES="" a GPU out-of-memory failure is run again
on the CPU (the registered rule)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import added as A                         # also sets the paths of the frozen modules
import harness as H                       # noqa: E402  (frozen)
import duel                               # noqa: E402  (frozen)
import tourney as T                       # noqa: E402  (frozen)

HERE = Path(__file__).resolve().parent
HB = Path(os.environ.get("PB_HB", HERE.parent / "heldback"))      # PLAN.md part C: PB_HB=thesis_hb, PB_TAG=thesis
TAG = os.environ.get("PB_TAG", "heldback")
RES = HERE / "results"


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _save(path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _todo(out, name):
    """True if `name` still has to run in folder `out` (a GPU out-of-memory failure is retried on the CPU only)."""
    if (out / f"{name}.npz").exists():
        return False
    f = out / f"{name}.failed.json"
    if not f.exists():
        return True
    rec = json.loads(f.read_text())
    oom = "out of memory" in rec["reason"].lower() or "OutOfMemory" in rec["reason"]
    if oom and str(rec.get("device", "")).startswith("cuda") and A.DEV == "cpu":
        f.unlink()
        return True
    return False


def _one(out, name, tag, Xtr, ytr, Xte, yte, folds, K, q, seed, key):
    out.mkdir(parents=True, exist_ok=True)
    if not _todo(out, name):
        return
    try:
        order, secs = A.rank(name, Xtr, ytr, K, seed=seed)
        cols = [int(j) for j in order]            # the curves read these columns only: the same numbers, less GPU memory
        acc, cv, nq = H.curves(list(range(len(cols))), Xtr[:, cols], ytr, Xte[:, cols], yte, folds, q=q, seed=seed)
    except Exception as ex:                                              # reported, never hidden
        why = repr(ex)
        if "CUDA error" in why or "CUDA unknown error" in why or "unspecified launch failure" in why:
            # the GPU itself failed (on 2026-11-19: the laptop was suspended during a run). This is not a failure of the
            # selector: nothing is recorded, the run stops, and the selector is run again when the GPU works.
            log(f"STOP {tag} {name}: the GPU failed ({why[:160]}); nothing recorded")
            raise SystemExit(3)
        rec = {"reason": repr(ex)[:2000], "when": time.strftime("%Y-%m-%d %H:%M:%S"), "device": A.DEV}
        (out / f"{name}.failed.json").write_text(json.dumps(rec))
        log(f"FAILED {tag} {name}: {rec['reason'][:300]}")
    else:
        _save(out / f"{name}.npz", **{"order": np.array(order), "secs": np.array(secs), key: acc, "cv": cv,
                                      "nq": np.array(nq), "d": np.array(Xtr.shape[1]), "device": np.array(A.DEV)})
        b1, amax = H.sizes(cv, nq)
        at = lambda k: acc[min(k, len(acc)) - 1] * 100                      # noqa: E731
        log(f"{tag} {name}: {len(order)} features, test at 5/20/60 {at(5):.1f}/{at(20):.1f}/{at(60):.1f}, "
            f"B1 {b1} -> {acc[b1 - 1] * 100:.1f} ({secs:.0f} s, {A.DEV})")
    finally:
        T.E.free()


def dev(names, cfgs):
    D = T.DATA
    for cfg in cfgs or D.ALL_CONFIGS:
        for rep in range(D.N_REPS[cfg.split(":")[0]]):
            out = RES / "dev" / cfg.replace(":", "_") / f"r{rep}"
            if not any(_todo(out, n) for n in names):
                continue
            R = T.RR.Rep(cfg, rep)
            fold = np.asarray(R.fold_g)
            for name in names:
                _one(out, name, f"dev {cfg} r{rep}", R.xt, R.yt, R.xa, R.ya, fold, min(120, R.d), R.q, rep, "accA")


def heldback(names, bundle):
    head = (HB / "PROTOCOL.md").read_text().splitlines()
    assert any(line.startswith("**STATUS: FINAL") for line in head[:5]), "the held-back protocol is not FINAL"
    assert "STATUS: FIXED" in (HERE / "PLAN.md").read_text()[:400], "exploratory/PLAN.md is not fixed"
    z = np.load(HB / "data" / f"{bundle}.npz")
    X, y = z["X"], z["y"].astype(np.int64)
    for r in range(int(z["n_reps"])):
        out = RES / TAG / bundle / f"r{r}"
        if not any(_todo(out, n) for n in names):
            continue
        tr, te = z[f"tr_{r}"], z[f"te_{r}"]                                # exactly as competitors/run_heldback.py child()
        ms = duel.zfit(X[tr])
        Xtr, Xte = duel.zapply(X[tr], ms), duel.zapply(X[te], ms)
        ytr, yte = y[tr], y[te]
        groups = z["groups"][tr] if "groups" in z.files else None
        folds = duel.cv_folds(ytr, groups, seed=r)
        q = duel.queries(len(ytr), r) if len(ytr) > 2500 else None
        for name in names:
            _one(out, name, f"{bundle} r{r}", Xtr, ytr, Xte, yte, folds, min(120, X.shape[1]), q, r, "accT")


if __name__ == "__main__":
    mode, names, rest = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    assert all(n in A.SELECTORS for n in names), names
    if mode == "dev":
        dev(names, rest)
    elif mode == "heldback":
        heldback(names, rest[0])
    else:
        raise SystemExit(__doc__)
