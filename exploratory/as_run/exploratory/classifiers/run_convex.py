#!/usr/bin/env python3
"""Classifier study of 2026-11-27, the part that waited for the GPU (exploratory; PLAN.md, Record entries of that day):
logistic regression and linear SVM (convex.py: the scikit-learn objectives, solved in PyTorch) on the SAVED rankings
of a held-back bundle, at 5, 10, 20, 40, 60 and 120 features. No selector is run.

  run_convex.py heldback BUNDLE  -> results_gpu/heldback/<bundle>/r<r>.npz
    names (R,), length (R,), acc (R, 2, 6)     TEST accuracy of lr, lsvm (a list shorter than the size is used whole)
    evals (R, 2), grad (R, 2)                  function evaluations and largest gradient entry at the end of each solve
Rankings as the scikit-learn pass (sk_readouts.py): the 19 registered filters, the three added selectors, the first 5
random rankings.

Sharing the GPU (the GPU-sharing rule of 2026-11-27): everything when it is free; when another process computes on it, at
most 30 % of its memory, and this run then works 30 % of the time (it sleeps after every solve). If the memory is not
there at all, it waits and tries again; nothing is recorded for an unfinished run. One processor thread; waits while
the processor is hot (guard.py). A finished file is never recomputed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parent
PB = EX.parent
sys.path.insert(0, str(EX))
sys.path.insert(0, str(PB / "paper_ind" / "figures" / "src"))
sys.path.insert(0, str(HERE))
import torch                              # noqa: E402

torch.set_num_threads(1)
import added as A                         # noqa: E402,F401  (sets the paths of the frozen modules)
import duel                               # noqa: E402  (frozen)
import hb                                 # noqa: E402
import convex                             # noqa: E402
import guard                              # noqa: E402

DEV = torch.device("cuda")
OUT = HERE / "results_gpu"
HB = PB / "heldback"
KEEP = json.loads((EX / "results" / "stg_choice.json").read_text())["choice"]
ADDED = {"ols": "ols", "lassonet": "lassonet", "stg": KEEP}
SIZES = (5, 10, 20, 40, 60, 120)
KINDS = ("lr", "lsvm")
SHARE = 0.30                              # of the GPU memory, and of the time, when another process computes on it
TOL, MAX_ITER = 1e-4, 3000                # largest gradient entry (objective per TRAIN row): scikit-learn's default value
TOTAL = torch.cuda.get_device_properties(0).total_memory


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


PIDS = HERE / "logs" / "gpu_pids"          # one file per running process of this study: they do not count as "another process"


def register():
    import atexit
    PIDS.mkdir(parents=True, exist_ok=True)
    f = PIDS / str(os.getpid())
    f.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    atexit.register(lambda: f.unlink(missing_ok=True))


def others():
    """Memory (MiB) used on the GPU by the compute processes that are not runs of this study."""
    try:
        txt = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return 0
    use = 0
    mine = {os.getpid()} | {int(f.name) for f in PIDS.glob("*") if f.name.isdigit() and Path(f"/proc/{f.name}").exists()}
    for line in txt.strip().splitlines():
        try:
            pid, mem = [x.strip() for x in line.split(",")]
            if int(pid) not in mine:
                use += int(mem)
        except ValueError:
            pass
    return use


class Share:
    """Decides, before every solve, how much memory this run may take; sleeps after a solve when the GPU is shared."""

    def __init__(self):
        self.shared = None

    def budget(self):
        shared = others() > 150
        if shared != self.shared:
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(SHARE if shared else 0.92)
            log("another process computes on the GPU: at most 30 % of its memory and of the time" if shared
                else "the GPU is free: no limit")
            self.shared = shared
        return (SHARE if shared else 0.80) * TOTAL

    def after(self, seconds):
        if self.shared:
            time.sleep(seconds * (1.0 - SHARE) / SHARE)


def solve_sizes(share, kind, xg, yg, xq, yq, C, stops):
    """TEST accuracy after each number of columns in `stops`: one full-TRAIN problem per size, solved one after the
    other, each started from the solution of the size before (the optimum does not depend on the start)."""
    acc, ev, gr, init = {}, 0, 0.0, None
    for k in dict.fromkeys(stops):
        while True:
            share.budget()
            t0 = time.time()
            try:
                # a fast 32-bit pass, then the 64-bit solve started from it: the result is the 64-bit solution
                i32 = None if init is None else (init[0].float(), init[1].float())
                _, pre = convex.solve(kind, xg, yg, C, [k], tol=TOL, max_iter=MAX_ITER, init=i32, dtype=torch.float32)
                pred, info = convex.solve(kind, xg, yg, C, [k], tol=TOL, max_iter=MAX_ITER, init=(pre["W"].double(), pre["b"].double()))
                info["evaluations"] += pre["evaluations"]
                acc[k] = float((pred(xq) == yq[None, :]).double().mean())
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log("GPU memory not available: waiting 60 s")
                time.sleep(60)
        init = (info["W"], info["b"])
        ev += info["evaluations"]
        gr = max(gr, info["gradient"])
        del pred
        share.after(time.time() - t0)
    torch.cuda.empty_cache()
    return acc, ev, gr


def run(bundle):
    head = (HB / "PROTOCOL.md").read_text().splitlines()
    assert any(line.startswith("**STATUS: FINAL") for line in head[:5]), "the held-back protocol is not FINAL"
    assert "2026-11-27 15:55 CET: other classifiers" in (EX / "PLAN.md").read_text(), "the plan of this study is not recorded"
    z = np.load(HB / "data" / f"{bundle}.npz")
    X, y = z["X"], z["y"].astype(np.int64)
    register()
    share = Share()
    for r in range(int(z["n_reps"])):
        out = OUT / "heldback" / bundle / f"r{r}.npz"
        if out.exists():
            continue
        t0 = time.time()
        tr, te = z[f"tr_{r}"], z[f"te_{r}"]
        ms = duel.zfit(X[tr])
        Xtr, Xte = duel.zapply(X[tr], ms), duel.zapply(X[te], ms)
        ytr, yte = y[tr], y[te]
        C = int(max(ytr.max(), yte.max())) + 1
        lists = {}
        for name in hb.FILT:
            f = HB / "results" / bundle / f"r{r}" / f"{name}.npz"
            if f.exists():
                with np.load(f) as s:
                    lists[name] = [int(j) for j in s["order"]]
        for name, fname in ADDED.items():
            with np.load(EX / "results" / "heldback" / bundle / f"r{r}" / f"{fname}.npz") as s:
                lists[name] = [int(j) for j in s["order"]]
        with np.load(EX / "results" / "readouts" / bundle / f"r{r}.npz") as s:
            for i in range(5):
                lists[f"rand{i}"] = [int(j) for j in s["rand_order"][i]]
        names = list(lists)
        acc = np.full((len(names), len(KINDS), len(SIZES)), np.nan)
        evals = np.zeros((len(names), len(KINDS)))
        grad = np.zeros((len(names), len(KINDS)))
        yg, yq = torch.as_tensor(ytr, device=DEV), torch.as_tensor(yte, device=DEV)
        for i, name in enumerate(names):
            guard.cool(log)
            o = lists[name][:max(SIZES)]
            xg = torch.as_tensor(np.ascontiguousarray(Xtr[:, o]), dtype=torch.float64, device=DEV)
            xq = torch.as_tensor(np.ascontiguousarray(Xte[:, o]), dtype=torch.float64, device=DEV)
            stops = [min(k, len(o)) for k in SIZES]
            for ci, kind in enumerate(KINDS):
                a, evals[i, ci], grad[i, ci] = solve_sizes(share, kind, xg, yg, xq, yq, C, stops)
                acc[i, ci] = [a[k] for k in stops]
            del xg, xq
            if i % 5 == 0:
                log(f"   {bundle} r{r}: {i + 1} of {len(names)} rankings ({time.time() - t0:.0f} s)")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, names=np.array(names), length=np.array([len(lists[n]) for n in names]), acc=acc, classifiers=np.array(KINDS),
                     evals=evals, grad=grad, secs=np.array(time.time() - t0), device=np.array(torch.cuda.get_device_name(0)))
        os.replace(tmp, out)
        i = names.index("duel_f")
        log(f"{bundle} r{r}: DUEL-F at 60 features lr / lsvm: {acc[i, 0, 4] * 100:.1f} / {acc[i, 1, 4] * 100:.1f}; "
            f"largest gradient entry {grad.max():.1e}; evaluations per solve {evals.mean():.0f} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "heldback" else sys.exit(__doc__)
