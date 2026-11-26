#!/usr/bin/env python3
"""The held-back run of Paper B (heldback/PROTOCOL.md). It refuses to start unless the protocol says FINAL: the
held-back datasets are used once.

For every bundle (heldback/data/<name>.npz; a texture dataset has one bundle per bank: <DS>_classical, _lbp, _resnet)
and every replicate: TRAIN / TEST split of the bundle, z-score with TRAIN statistics, CV folds inside TRAIN (whole
groups where the bundle has groups), then every selector of the protocol through competitors/harness.py.

Each (bundle, replicate) runs in a child process, watched by this one (PROTOCOL.md, section 6, item 7):
  - an exception is recorded as failed (error);
  - the class-covariance JM where P x 120 x d x 4 bytes > 4 GB is recorded as not run (memory rule of section 4);
  - a selector still running after LIMIT seconds (24 h) on one bundle and replicate is stopped: failed (time);
  - a child that dies inside a selector (out of memory) marks that selector failed (died), and the run goes on.
After a power-off, a selector found half-done (a marker left with no live process) is simply run again.
Output: heldback/results/<bundle>/r<rep>/<selector>.npz (order, secs, accT, cv, nq, d, device) or
<selector>.failed.json (kind, reason, when, device). Log: standard output.
Usage: run_heldback.py [--only a,b] [bundle ...]"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HB = Path(os.environ.get("DUELFS_HELDBACK", HERE.parent.parent / "heldback"))
NUMERICAL = ["gisette", "Prostate_GE", "SMK_CAN_187", "CLL_SUB_111", "GLA-BRA-180", "warpPIE10P", "Carcinom", "Yale",
             "COIL20", "ORL"]
TEXTURE = [f"{ds}_{b}" for ds in ("TC13", "NB", "STEX", "ALOT") for b in ("classical", "lbp", "resnet")]
LIMIT = 24 * 3600          # seconds for one selector on one bundle and replicate (PROTOCOL.md, section 6, item 7)
POLL = 30


def guard(hb=HB):
    head = (hb / "PROTOCOL.md").read_text().splitlines()
    if not any(line.startswith("**STATUS: FINAL") for line in head[:5]):
        raise SystemExit("heldback/PROTOCOL.md is not FINAL: the held-back data stay closed.")


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{stamp()}] {msg}", flush=True)


def _write(path, write):
    """Write through a temporary file, so that a power-off never leaves a half-written result."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


def fail(out, name, kind, reason, device=None):
    rec = {"kind": kind, "reason": reason, "when": stamp(), "device": device}
    _write(out / f"{name}.failed.json", lambda fh: fh.write(json.dumps(rec).encode()))
    log(f"FAILED {out.parent.name} {out.name} {name}: {kind}: {reason}")


def pending(out, names):
    return [n for n in names if not (out / f"{n}.npz").exists() and not (out / f"{n}.failed.json").exists()]


def child(hb, bundle, r, names):
    """In its own process: the selectors `names` on replicate r of `bundle`."""
    guard(hb)
    from . import harness as H
    from . import duel
    from . import tourney as T
    device = str(T.DEV)
    out = hb / "results" / bundle / f"r{r}"
    z = np.load(hb / "data" / f"{bundle}.npz")
    X, y = z["X"], z["y"].astype(np.int64)
    tr, te = z[f"tr_{r}"], z[f"te_{r}"]
    ms = duel.zfit(X[tr])
    Xtr, Xte = duel.zapply(X[tr], ms), duel.zapply(X[te], ms)
    ytr, yte = y[tr], y[te]
    groups = z["groups"][tr] if "groups" in z.files else None
    d = X.shape[1]
    del X
    folds = duel.cv_folds(ytr, groups, seed=r)
    q = duel.queries(len(ytr), r) if len(ytr) > 2500 else None
    K = min(120, d)
    C = int(ytr.max()) + 1
    for name in pending(out, names):
        if name == "jm_class" and not H.jm_class_fits(C, d):
            gb = C * (C - 1) / 2 * K * d * 4 / 1e9
            fail(out, name, "not run", f"memory rule of section 4: P x 120 x d x 4 bytes = {gb:.1f} GB > 4 GB", device)
            continue
        mark = out / f"{name}.running"
        mark.write_text(json.dumps({"start": time.time(), "pid": os.getpid()}))
        try:
            order, secs = H.select(name, Xtr, ytr, folds, K, q=q, seed=r)
            accT, cv, nq = H.curves(order, Xtr, ytr, Xte, yte, folds, q=q, seed=r)
        except Exception as ex:                                              # reported, never hidden
            fail(out, name, "error", repr(ex)[:2000], device)
        else:
            res = dict(order=np.array(order), secs=np.array(secs), accT=accT, cv=cv, nq=np.array(nq), d=np.array(d),
                       device=np.array(device))
            _write(out / f"{name}.npz", lambda fh: np.savez(fh, **res))
            log(f"{bundle} r{r} {name}: {len(order)} features ({secs:.0f} s, {device})")
        finally:
            mark.unlink(missing_ok=True)
            T.E.free()


def _watch(p, out, limit, poll):
    """Wait for the child p; stop it when a selector has run longer than `limit` seconds. True if it was stopped."""
    while p.poll() is None:
        time.sleep(poll)
        for m in out.glob("*.running"):
            try:
                t0 = json.loads(m.read_text())["start"]
            except (OSError, ValueError, KeyError):
                continue
            if time.time() - t0 > limit:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                fail(out, m.name[:-8], "time", f"still running after {limit / 3600:g} h; stopped")
                m.unlink(missing_ok=True)
                return True
    return False


def _gpu_oom(out, name):
    """True if `name` failed only because the GPU memory (capped for this process) ran out."""
    f = out / f"{name}.failed.json"
    if not f.exists():
        return False
    rec = json.loads(f.read_text())
    why = str(rec.get("reason", ""))
    return (rec.get("kind") == "error" and str(rec.get("device", "")).startswith("cuda")
            and ("OutOfMemoryError" in why or "out of memory" in why.lower()))


def parent(hb, bundles, names, limit=LIMIT, poll=POLL, cmd=None, env=None):
    """Runs every (bundle, replicate) in a child process and enforces the rules of the module docstring. A selector
    that runs out of GPU memory is run again on the CPU (PROTOCOL.md, section 3: the GPU when free, else the CPU)."""
    cmd = cmd or [sys.executable, "-B", "-m", "duelfs._engine.run_heldback", "--child"]
    cpu_env = dict(env if env is not None else os.environ, CUDA_VISIBLE_DEVICES="")
    current = {}

    def stop(signum, frame):                                     # stopping the watcher stops its child too
        if current.get("p") is not None and current["p"].poll() is None:
            os.killpg(current["p"].pid, signal.SIGKILL)
        raise SystemExit(f"stopped by signal {signum}")

    signal.signal(signal.SIGTERM, stop)
    for bundle in bundles:
        f = hb / "data" / f"{bundle}.npz"
        if not f.exists():
            log(f"{bundle}: no bundle yet")
            continue
        with np.load(f) as z:
            n_reps = int(z["n_reps"])
        for r in range(n_reps):
            out = hb / "results" / bundle / f"r{r}"
            out.mkdir(parents=True, exist_ok=True)
            for m in out.glob("*.running"):                  # left by a power-off: that selector is run again
                log(f"{bundle} r{r} {m.name[:-8]}: interrupted earlier with no live process; run again")
                m.unlink()
            use = env
            while pending(out, names):
                todo = pending(out, names)
                p = subprocess.Popen(cmd + [str(hb), bundle, str(r), ",".join(todo)], start_new_session=True, env=use)
                current["p"] = p
                if _watch(p, out, limit, poll):
                    continue
                left = list(out.glob("*.running"))
                for m in left:                                   # the child died inside this selector
                    if not (out / f"{m.name[:-8]}.npz").exists():
                        fail(out, m.name[:-8], "died", f"the process ended with code {p.returncode} (out of memory?)")
                    m.unlink(missing_ok=True)
                oom = [n for n in todo if _gpu_oom(out, n)]
                for n in oom:
                    (out / f"{n}.failed.json").unlink()
                    log(f"{bundle} r{r} {n}: out of GPU memory; run again on the CPU")
                if oom:
                    use = cpu_env
                    continue
                if not left and pending(out, names) == todo:
                    log(f"{bundle} r{r}: the child ended with code {p.returncode} before any selector; "
                        f"left for a later run")
                    break


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--child"]:
        child(Path(args[1]), args[2], int(args[3]), args[4].split(","))
        sys.exit()
    guard()
    env = dict(os.environ)                       # the children get the GPU setting of the caller ...
    os.environ["CUDA_VISIBLE_DEVICES"] = ""      # ... the watcher itself never touches the GPU
    from . import harness as H
    names = H.ALL_NAMES
    if args[:1] == ["--only"]:
        names, args = args[1].split(","), args[2:]
    parent(HB, args or NUMERICAL + TEXTURE, names, env=env)
