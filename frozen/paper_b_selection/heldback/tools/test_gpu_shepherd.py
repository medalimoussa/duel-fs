#!/usr/bin/env python3
"""Tests of gpu_shepherd.py on fake logs and fake launchers, with a holder that does not touch the GPU.
Usage: /usr/bin/python3 -m unittest test_gpu_shepherd -v   (from heldback/tools)"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fake_launcher(name):
    """A sleeping process whose command line contains the launcher's script name."""
    return subprocess.Popen(["bash", "-c", f"exec -a {name} sleep 600"])


class ShepherdTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hb = self.root / "heldback"
        self.hb.mkdir()
        (self.hb / "banks.log").write_text("[x] GPU free for 3 minutes: starting STEX and ALOT\n")
        (self.hb / "stage2.log").write_text("[x] waiting for the held-back banks\n")
        (self.hb / "stage3.log").write_text("[x] waiting for the STex and ALOT bundles and for the complete development check\n")
        self.l = {n: fake_launcher(s) for n, s in (("banks", "launch_banks_when_gpu_free.sh"),
                                                    ("stage2", "stage2_after_banks.sh"),
                                                    ("stage3", "stage3_heldback_run.sh"))}
        pids = ",".join(f"{n}={p.pid}" for n, p in self.l.items())
        self.sh = subprocess.Popen([sys.executable, "-B", str(HERE / "gpu_shepherd.py"), "--root", str(self.root),
                                    "--pids", pids, "--dry", "--poll", "0.05", "--no-figures"])

    def tearDown(self):
        for p in list(self.l.values()) + [self.sh]:
            if p.poll() is None:
                p.kill()
                p.wait()
        self.tmp.cleanup()

    def log(self):
        p = self.hb / "shepherd.log"
        return p.read_text() if p.exists() else ""

    def wait_for(self, text, n=1, timeout=10):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.log().count(text) >= n:
                return
            time.sleep(0.05)
        self.fail(f"{text!r} (x{n}) not in the shepherd log:\n{self.log()}")

    def add(self, name, line):
        with open(self.hb / name, "a") as fh:
            fh.write(f"[t] {line}\n")

    def stop(self, name):
        self.l[name].kill()
        self.l[name].wait()

    def holding(self):
        """The dry holder's pid if it is alive (from the last 'GPU held' line), else None."""
        held = re.findall(r"GPU held \(\d+ MB, pid (\d+)\)", self.log())
        if not held or self.log().rfind("GPU released") > self.log().rfind("GPU held"):
            return None
        pid = int(held[-1])
        return pid if Path(f"/proc/{pid}").exists() else None

    def test_full_pipeline_holds_only_in_idle_phases(self):
        self.wait_for("phase A")
        time.sleep(0.3)
        self.assertNotIn("GPU held", self.log())                       # the bank process holds the GPU itself
        self.add("banks.log", "held-back banks finished, exit code 0")
        self.stop("banks")
        self.wait_for("GPU held")                                       # B: bundling on the CPU
        self.assertIsNotNone(self.holding())
        self.add("stage2.log", "bundles done; waiting for a free GPU")
        self.wait_for("GPU released")                                   # C: stage 2 needs a free GPU
        time.sleep(0.3)
        self.assertIsNone(self.holding())
        self.add("stage2.log", "GPU free: development check on the classical banks")
        self.add("stage2.log", "stage 2 finished, exit code 0")
        self.stop("stage2")
        self.wait_for("GPU held", 2)                                    # D: completeness check, CPU retries
        self.add("stage3.log", "development check complete: waiting for the GPU to be free for 3 minutes")
        self.wait_for("GPU released", 2)                                # D': stage 3 needs a free GPU
        time.sleep(0.3)
        self.assertIsNone(self.holding())
        self.add("stage3.log", "GPU free: the held-back run starts (every bundle, numerical datasets first)")
        self.wait_for("GPU held", 3)                                    # E: covers CPU fallbacks too
        self.add("stage3.log", "held-back run finished, exit code 0")
        self.add("stage3.log", "board written: heldback/results/BOARD.txt and VALUES.csv")
        self.stop("stage3")
        self.assertEqual(self.sh.wait(timeout=10), 0)
        marker = (self.hb / "RUNS_FINISHED.txt").read_text()
        self.assertTrue(marker.startswith("status: finished"))
        self.assertIn("held-back run finished, exit code 0", marker)
        self.assertIsNone(self.holding())
        order = re.findall(r"phase (\S+)", self.log())
        self.assertEqual(order, ["A", "B", "C", "D", "D'", "E", "end"])

    def test_a_launcher_that_dies_ends_the_shepherd_and_frees_the_gpu(self):
        self.wait_for("phase A")
        self.add("banks.log", "held-back banks finished, exit code 0")
        self.stop("banks")
        self.wait_for("GPU held")
        self.stop("stage2")                                             # dies while bundling
        self.assertEqual(self.sh.wait(timeout=10), 1)
        marker = (self.hb / "RUNS_FINISHED.txt").read_text()
        self.assertTrue(marker.startswith("status: stopped"))
        self.assertIn("stage2", marker)
        self.assertIsNone(self.holding())

    def test_run_not_started_is_reported(self):
        self.wait_for("phase A")
        self.add("banks.log", "held-back banks finished, exit code 0")
        self.stop("banks")
        self.add("stage2.log", "bundles done; waiting for a free GPU")
        self.add("stage2.log", "stage 2 finished, exit code 0")
        self.stop("stage2")
        self.wait_for("phase D")
        self.add("stage3.log", "development check incomplete after every run: the held-back run is NOT started.")
        self.stop("stage3")
        self.assertEqual(self.sh.wait(timeout=10), 1)
        self.assertIn("did not start", (self.hb / "RUNS_FINISHED.txt").read_text())

    def test_holder_dies_with_the_shepherd(self):
        self.wait_for("phase A")
        self.add("banks.log", "held-back banks finished, exit code 0")
        self.stop("banks")
        self.wait_for("GPU held")
        pid = self.holding()
        self.sh.send_signal(signal.SIGKILL)                             # no clean-up at all
        self.sh.wait()
        t0 = time.time()
        while Path(f"/proc/{pid}").exists() and time.time() - t0 < 5:
            time.sleep(0.05)
        self.assertFalse(Path(f"/proc/{pid}").exists(), "the holder outlived the shepherd")


class StartTest(unittest.TestCase):
    def test_refuses_logs_from_an_earlier_pipeline(self):
        with tempfile.TemporaryDirectory() as t:
            hb = Path(t) / "heldback"
            hb.mkdir()
            (hb / "stage2.log").write_text("[x] bundles done; waiting for a free GPU\n")
            r = subprocess.run([sys.executable, "-B", str(HERE / "gpu_shepherd.py"), "--root", t,
                                "--pids", f"banks={os.getpid()},stage2={os.getpid()},stage3={os.getpid()}", "--dry",
                                "--no-figures"], timeout=20)
            self.assertEqual(r.returncode, 2)
            self.assertIn("refusing to start", (hb / "shepherd.log").read_text())


if __name__ == "__main__":
    unittest.main()
