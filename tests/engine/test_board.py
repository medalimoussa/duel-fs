#!/usr/bin/env python3
"""Tests of the held-back runner and board (written 2026-11-17, before any held-back result existed). Everything runs
on made-up data in temporary folders: no held-back file is opened.
Usage: python3 -m unittest test_board -v   (from competitors/)"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np                     # noqa: E402

from duelfs._engine import heldback_board as B             # noqa: E402
from duelfs._engine import run_heldback as R               # noqa: E402


def fake_result(path, acc, d, K=None):
    """A result file whose TEST curve is flat at `acc` % (so every size gives `acc`) and whose CV curve rises."""
    K = K or min(120, d)
    a = np.full(K, acc / 100.0)
    cv = np.linspace(0.5, 0.9, K)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, order=np.arange(K), secs=np.array(1.0), accT=a, cv=cv, nq=np.array(100), d=np.array(d),
             device=np.array("cpu"))


def fake_manifest():
    man = {ds: {"classes": c, "replicates": 5} for ds, c in zip(B.NUMERICAL, (2, 2, 2, 3, 4, 10, 11, 15, 20, 40))}
    for ds, c in zip(B.TEXTURE, (68, 6, 476, 250)):
        man[ds] = {"classes": c, "replicates": 1}
    return man


DIMS = {"classical": 13011, "lbp": 114, "resnet": 2048}


def bundles_of(man):
    for ds, bundles in B.DATASETS.items():
        for b in bundles:
            d = DIMS[b.split("_")[-1]] if ds in B.TEXTURE else 500
            for r in range(man[ds]["replicates"]):
                yield ds, b, r, d


class BoardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.res = Path(self.tmp.name)
        self.man = fake_manifest()
        rng = np.random.default_rng(0)
        self.q = {}                                   # accuracy of every selector on every dataset
        for ds in B.DATASETS:
            self.q[("duel_h", ds)] = 80 + rng.normal()
            self.q[("fisher", ds)] = 75 + rng.normal()
            self.q[("mrmr", ds)] = 78 + rng.normal()
            self.q[("jm_class", ds)] = 79 + rng.normal()
        for ds, b, r, d in bundles_of(self.man):
            for nm in ("duel_h", "fisher", "mrmr", "jm_class"):
                if nm == "jm_class" and (ds in ("STEX", "ALOT") or b == "TC13_classical"):
                    continue                          # does not fit in memory there (as in the real run)
                fake_result(self.res / b / f"r{r}" / f"{nm}.npz", self.q[(nm, ds)], d)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_failing_competitor_removes_no_dataset(self):
        L, info = B.table(self.res, self.man, ["duel_h", "fisher", "mrmr", "jm_class"], "B1", "duel_h")
        self.assertEqual(len(info["datasets"]), 14)
        self.assertEqual(info["full"], ["duel_h", "fisher", "mrmr"])
        self.assertEqual(info["rows"]["jm_class"]["n"], 11)
        self.assertIn("friedman", info)

    def test_prediction_uses_the_median_of_the_other_hybrids(self):
        L, info = B.table(self.res, self.man, ["duel_h", "fisher", "mrmr", "jm_class"], "B1", "duel_h",
                          classes={ds: self.man[ds]["classes"] for ds in B.DATASETS})
        for ds in B.DATASETS:                         # jm_class is not complete: the median of fisher and mrmr
            want = self.q[("duel_h", ds)] - np.median([self.q[("fisher", ds)], self.q[("mrmr", ds)]])
            self.assertAlmostEqual(info["lead"][ds], want, places=6)

    def test_a_dataset_where_duel_failed_is_a_loss(self):
        (self.res / "ORL" / "r3" / "duel_h.npz").unlink()
        L, info = B.table(self.res, self.man, ["duel_h", "fisher", "mrmr"], "B1", "duel_h")
        self.assertEqual(info["lost"], ["ORL"])
        self.assertEqual(len(info["datasets"]), 13)
        w = info["rows"]["fisher"]
        self.assertEqual(w["n"], 14)
        self.assertEqual(w["W"] + w["T"] + w["L"], 14)
        self.assertGreaterEqual(w["L"], 1)

    def test_120_features_on_a_bank_with_114(self):
        for b, d in (("TC13_classical", 13011), ("TC13_lbp", 114), ("TC13_resnet", 2048)):
            K = min(120, d)
            a = np.linspace(0.5, 0.7, K)
            np.savez(self.res / b / "r0" / "duel_f.npz", order=np.arange(K), secs=np.array(1.0), accT=a,
                     cv=np.linspace(0.5, 0.9, K), nq=np.array(100), d=np.array(d), device=np.array("cpu"))
        v = B.dataset_value(self.res, self.man, "TC13", "duel_f", "@120")
        self.assertAlmostEqual(v, 70.0, places=6)     # the last point of every bank, including the 114th of LBP

    def test_a_short_ranking_keeps_its_datasets(self):
        """CSFS keeps one feature per cluster: 42 features where 120 were asked. Its larger sizes use the whole list."""
        for ds, b, r, d in bundles_of(self.man):
            K = 42 if b == "Yale" else min(120, d)
            a = np.linspace(0.5, 0.7, K)
            np.savez(self.res / b / f"r{r}" / "csfs.npz", order=np.arange(K), secs=np.array(1.0), accT=a,
                     cv=np.linspace(0.5, 0.9, K), nq=np.array(100), d=np.array(d), device=np.array("cpu"))
        L, info = B.table(self.res, self.man, ["duel_h", "fisher", "csfs"], "fixed", "duel_h")
        self.assertIn("csfs", info["full"])
        self.assertEqual(info["rows"]["csfs"]["n"], 14)
        row = B.row_of(self.res / "Yale" / "r0" / "csfs.npz")
        self.assertAlmostEqual(row["@60"], 70.0)
        self.assertTrue(row["short"])
        self.assertIn("Yale r0 csfs: 42 of 120", "\n".join(B.short_lists(self.res)))

    def test_holm(self):
        np.testing.assert_allclose(B.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_whole_board_and_value_file(self):
        txt, infos = B.build(self.res, self.man)
        self.assertIn("prediction", txt)
        self.assertIn("2. HYBRIDS", txt)
        B.write_values(self.res, self.man, ["duel_h", "fisher"], self.res / "VALUES.csv")
        n = len((self.res / "VALUES.csv").read_text().splitlines())
        self.assertEqual(n, 1 + 2 * (10 * 5 + 12))


FAKE_CHILD = r'''
import json, os, signal, sys, time
from pathlib import Path
hb, bundle, r, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4].split(",")
out = hb / "results" / bundle / f"r{r}"
for n in names:
    if n.startswith("ok"):
        (out / f"{n}.npz").write_bytes(b"x")
        continue
    (out / f"{n}.running").write_text(json.dumps({"start": time.time(), "pid": os.getpid()}))
    if n == "gpuoom":
        if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "":
            rec = {"kind": "error", "reason": "OutOfMemoryError('CUDA out of memory')", "when": "", "device": "cuda"}
            (out / f"{n}.failed.json").write_text(json.dumps(rec))
        else:
            (out / f"{n}.npz").write_bytes(b"x")
        (out / f"{n}.running").unlink()
        continue
    if n == "slow":
        time.sleep(60)
    if n == "boom":
        os.kill(os.getpid(), signal.SIGKILL)
'''


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.hb = Path(self.tmp.name)
        (self.hb / "data").mkdir()
        (self.hb / "PROTOCOL.md").write_text("# test\n\n**STATUS: FINAL (test).**\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_guard_refuses_a_draft(self):
        (self.hb / "PROTOCOL.md").write_text("# test\n\n**STATUS: DRAFT v1.**\n")
        with self.assertRaises(SystemExit):
            R.guard(self.hb)

    def test_time_limit_death_and_power_off(self):
        np.savez(self.hb / "data" / "fake.npz", n_reps=np.array(1))
        out = self.hb / "results" / "fake" / "r0"
        out.mkdir(parents=True)
        (out / "ok2.running").write_text(json.dumps({"start": 0, "pid": 1}))     # left by a power-off
        R.parent(self.hb, ["fake"], ["ok", "slow", "boom", "ok2"], limit=1.0, poll=0.2,
                 cmd=[sys.executable, "-c", FAKE_CHILD])
        self.assertTrue((out / "ok.npz").exists())
        self.assertTrue((out / "ok2.npz").exists())                              # run again, not marked failed
        self.assertEqual(json.loads((out / "slow.failed.json").read_text())["kind"], "time")
        self.assertEqual(json.loads((out / "boom.failed.json").read_text())["kind"], "died")
        self.assertEqual(list(out.glob("*.running")), [])

    def test_gpu_memory_failure_is_run_again_on_the_cpu(self):
        np.savez(self.hb / "data" / "fake.npz", n_reps=np.array(1))
        R.parent(self.hb, ["fake"], ["gpuoom"], limit=10.0, poll=0.2, cmd=[sys.executable, "-c", FAKE_CHILD],
                 env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
        out = self.hb / "results" / "fake" / "r0"
        self.assertTrue((out / "gpuoom.npz").exists())
        self.assertFalse((out / "gpuoom.failed.json").exists())

    def test_real_selectors_on_a_tiny_bundle(self):
        rng = np.random.default_rng(1)
        y = np.repeat(np.arange(3), 30)
        X = rng.normal(size=(90, 10))
        X[:, 0] += 2 * y
        X[:, 1] += 2 * (y == 1)
        idx = rng.permutation(90)
        tr = [np.sort(np.concatenate([idx[y[idx] == c][:15] for c in range(3)]))]
        te = [np.setdiff1d(np.arange(90), tr[0])]
        np.savez(self.hb / "data" / "tiny.npz", X=X, y=y, n_reps=np.array(1), tr_0=tr[0], te_0=te[0])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        R.parent(self.hb, ["tiny"], ["fisher", "duel_f", "jm_class", "fcbf"], poll=0.5, env=env)
        out = self.hb / "results" / "tiny" / "r0"
        for nm in ("fisher", "duel_f", "jm_class", "fcbf"):
            self.assertTrue((out / f"{nm}.npz").exists(), nm)
            z = np.load(out / f"{nm}.npz")
            self.assertEqual(int(z["d"]), 10)
            self.assertEqual(len(z["accT"]), len(z["order"]))
            self.assertEqual(str(z["device"]), "cpu")
        self.assertEqual(int(np.load(out / "duel_f.npz")["order"][0]), 0)        # the strongest feature first
        row = B.row_of(out / "duel_f.npz")
        self.assertAlmostEqual(row["@120"], row["own"])                          # d = 10 < 120: all features


if __name__ == "__main__":
    unittest.main()
