#!/usr/bin/env python3
"""Keeps the GPU visibly busy until the whole held-back pipeline has finished, then says so (2026-11-18).

Why: at the user's request another session starts 5 minutes after our runs end, so the GPU must not look free between
our own stages (bundling, the 10-minute completeness check of stage 3, CPU retries, CPU fallbacks after a GPU
out-of-memory), or that session would start in the middle of our pipeline.
What it does: it holds a small GPU allocation (a child process, 512 MB) during the pipeline's own idle phases and
releases it before each step that waits for a free GPU. It never touches the launchers, the runner, the data or the
results, and changes nothing in what runs or in what order.

Phases, read from the launchers' logs every few seconds:
  A  the STex/ALOT bank process runs; it holds the GPU itself                       -> release
  B  banks finished; stage 2 writes the bundles (CPU)                               -> HOLD
  C  stage 2 logged "bundles done": it waits 3 free GPU minutes, then the
     development check runs on the GPU                                              -> release
  D  stage 2 finished; stage 3 checks completeness (every 10 min), maybe CPU retries -> HOLD
  D' stage 3 logged "development check complete": it waits 3 free GPU minutes      -> release
  E  stage 3 logged "the held-back run starts" (GPU children; CPU only after a GPU
     out-of-memory), then the board                                                 -> HOLD
  end stage 3 logged "board written": the result figures are drawn (CPU), then heldback/RUNS_FINISHED.txt is written,
     the GPU is released and the shepherd exits. If a launcher disappears without its next log line, or stage 3 does
     not start the run, the marker says "stopped" with the reason, and the GPU is released too.
The only moments when the GPU is really free before the end are the two 3-minute waits that the launchers need (the
user's rule "GPU only"): about 3 to 4 minutes each.
The holding child exits by itself when this script dies, so it can never block a launcher that waits for a free GPU.
Usage: nohup /usr/bin/python3 -B gpu_shepherd.py --pids banks=PID,stage2=PID,stage3=PID &
Test: /usr/bin/python3 -m unittest test_gpu_shepherd   (fake logs, fake launchers, a holder without CUDA)"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PB = Path(__file__).resolve().parents[2]                     # paper_b_selection/
SCRIPT = {"banks": "launch_banks_when_gpu_free.sh", "stage2": "stage2_after_banks.sh",
          "stage3": "stage3_heldback_run.sh"}
FUTURE = ("bundles done", "stage 2 finished", "development check complete", "NOT started", "the held-back run starts",
          "board written")
HOLDER = """import os, sys, time
ppid, mb = int(sys.argv[1]), int(sys.argv[2])
import torch
x = torch.empty(mb * 262144, dtype=torch.float32, device="cuda")
torch.cuda.synchronize()
print("holding", flush=True)
while os.getppid() == ppid:
    time.sleep(2)
"""
DRY_HOLDER = """import os, sys, time
ppid = int(sys.argv[1])
print("holding", flush=True)
while os.getppid() == ppid:
    time.sleep(0.05)
"""
NEEDS = {"A": ("banks", "stage2", "stage3"), "B": ("stage2", "stage3"), "C": ("stage2", "stage3"),
         "D": ("stage3",), "D'": ("stage3",), "E": ("stage3",)}
HOLD = {"A": False, "B": True, "C": False, "D": True, "D'": False, "E": True}


def phase(banks: str, s2: str, s3: str) -> str:
    if "board written" in s3:
        return "end"
    if "NOT started" in s3:
        return "not started"
    if "the held-back run starts" in s3:
        return "E"
    if "development check complete" in s3:
        return "D'"
    if "stage 2 finished" in s2:
        return "D"
    if "bundles done" in s2:
        return "C"
    if "held-back banks finished" in banks:
        return "B"
    return "A"


def alive(pid: int, name: str) -> bool:
    try:
        return name in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return False


class Shepherd:
    def __init__(self, root: Path, pids: dict, poll: float, mb: int, dry: bool, figures: bool):
        self.hb = root / "heldback"
        self.pids, self.poll, self.mb, self.dry, self.figures = pids, poll, mb, dry, figures
        self.holder = None
        self.last_try = 0.0
        self.log_path = self.hb / "shepherd.log"

    def log(self, msg):
        with open(self.log_path, "a") as fh:
            fh.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")

    def read(self):
        out = []
        for name in ("banks.log", "stage2.log", "stage3.log"):
            p = self.hb / name
            out.append(p.read_text(errors="replace") if p.exists() else "")
        return out

    def hold(self):
        if self.holder is not None and self.holder.poll() is None:
            return
        if time.time() - self.last_try < (1 if self.dry else 60):
            return
        self.last_try = time.time()
        code = DRY_HOLDER if self.dry else HOLDER
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        self.holder = subprocess.Popen([sys.executable, "-B", "-c", code, str(os.getpid()), str(self.mb)],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                                       preexec_fn=lambda: os.nice(19))
        line = self.holder.stdout.readline().strip()
        if line == "holding":
            self.log(f"GPU held ({self.mb} MB, pid {self.holder.pid})")
        else:
            err = self.holder.stderr.read()[-300:] if self.holder.poll() is not None else ""
            self.log(f"could not hold the GPU, retry in a minute: {err.strip()!r}")
            self.release(quiet=True)

    def release(self, quiet=False):
        if self.holder is None:
            return
        if self.holder.poll() is None:
            self.holder.terminate()
            try:
                self.holder.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.holder.kill()
                self.holder.wait()
            if not quiet:
                self.log("GPU released")
        self.holder = None

    def finish(self, status, reason):
        board = self.hb / "results" / "BOARD.txt"
        lines = [f"status: {status}", f"time: {datetime.now():%Y-%m-%d %H:%M:%S}", f"reason: {reason}",
                 f"board: {'heldback/results/BOARD.txt' if board.exists() else 'none'}"]
        s3 = self.read()[2]
        lines += [ln.strip() for ln in s3.splitlines() if "held-back run finished, exit code" in ln][-1:]
        if status == "finished" and self.figures:
            fig = PB / "paper" / "figures" / "src"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            try:
                r = subprocess.run(["/usr/bin/python3", "-B", "fig_results.py"], cwd=fig, env=env,
                                   capture_output=True, text=True, timeout=1800)
                lines.append(f"result figures (paper/figures/src/fig_results.py): exit code {r.returncode}")
                if r.returncode:
                    lines.append("  " + r.stderr.strip()[-300:])
            except Exception as e:                              # the marker must be written whatever happens
                lines.append(f"result figures: not drawn ({e!r})")
        lines.append("The GPU is released now: the pipeline of Paper B has nothing more to run.")
        (self.hb / "RUNS_FINISHED.txt").write_text("\n".join(lines) + "\n")
        self.log(f"{status}: {reason}; marker heldback/RUNS_FINISHED.txt written")
        self.release()
        self.log("shepherd exits")

    def run(self):
        logs = self.read()
        early = [m for m in FUTURE if any(m in t for t in logs)]
        if early:
            self.log(f"refusing to start: the logs already contain {early} (the shepherd expects a fresh pipeline)")
            return 2
        self.log(f"shepherd starts; launchers {self.pids}; holder {'dry' if self.dry else f'{self.mb} MB'}")
        current = None
        while True:
            ph = phase(*self.read())
            if ph != current:
                self.log(f"phase {ph}")
                current = ph
            if ph == "end":
                self.finish("finished", "stage 3 wrote the board")
                return 0
            if ph == "not started":
                self.finish("stopped", "stage 3 did not start the held-back run (see heldback/stage3.log)")
                return 1
            dead = [n for n in NEEDS[ph] if not alive(self.pids[n], SCRIPT[n])]
            if dead:
                time.sleep(min(2.0, self.poll))                 # a launcher may have just written its last line
                ph2 = phase(*self.read())
                if ph2 == ph:
                    self.finish("stopped", f"launcher(s) {dead} ended during phase {ph} without the next step")
                    return 1
                continue
            if HOLD[ph]:
                self.hold()
            else:
                self.release()
            time.sleep(self.poll)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", required=True, help="banks=PID,stage2=PID,stage3=PID")
    ap.add_argument("--root", default=str(PB))
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--dry", action="store_true", help="hold nothing on the GPU (tests)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    pids = {k: int(v) for k, v in (kv.split("=") for kv in a.pids.split(","))}
    sh = Shepherd(Path(a.root), pids, a.poll, a.mb, a.dry, not a.no_figures)

    def stop(signum, frame):
        sh.log(f"stopped by signal {signum}; GPU released, no marker written")
        sh.release()
        sys.exit(3)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return sh.run()


if __name__ == "__main__":
    sys.exit(main())
