"""The exploratory material (exploratory/) is what its records say, as far as this can be checked without the data.

1. The scripts kept in exploratory/as_run carry the checksums written in their manifest before they ran (and so does
   the plan, when it is in the repository).
2. The exploratory tables (BOARD_X.txt, values_x.json) come back, byte for byte, when the script that built them is
   run again on the stored result files.
3. The first reading of the thesis-bank tables comes back from the 30 stored result files.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import duelfs

REPO = Path(__file__).resolve().parents[1]
EXPL = REPO / "exploratory"
AS_RUN = EXPL / "as_run" / "exploratory"
FROZEN = REPO / "frozen" / "paper_b_selection"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestExploratory(unittest.TestCase):
    def test_scripts_carry_the_checksums_of_their_manifest(self):
        last = {}                                              # the last checksum recorded for each file
        for line in (AS_RUN / "MANIFEST.sha256").read_text().splitlines():
            if line and not line.startswith("#") and "  " in line:
                h, name = line.split("  ", 1)
                last[name.strip()] = h.strip()
        checked = []
        for name, h in last.items():
            f = (FROZEN if name.startswith(("competitors/", "tournament/")) else AS_RUN) / name
            if f.exists():                                     # the plan, the data and three private scripts are not here
                self.assertEqual(sha(f), h, name)
                checked.append(name)
        for name in ("added.py", "run_added.py", "readouts.py", "choose_stg.py", "run_all.sh", "thesis_bank/build_bundles.py",
                     "thesis_bank/run_thesis.py", "thesis_bank/run_sfs_csfs.sh", "competitors/zoo.py", "tournament/duel.py"):
            self.assertIn(name, checked)

    def test_the_plan_when_it_is_in_the_repository(self):
        plan = EXPL / "PLAN.md"
        if not plan.exists():
            self.skipTest("the plan of the exploratory analyses is kept by the authors (exploratory/README.md)")
        recorded = [line.split("  ", 1)[0] for line in (AS_RUN / "MANIFEST.sha256").read_text().splitlines()
                    if line.endswith("  PLAN.md")]
        lines = plan.read_text().split("\n")
        states = {hashlib.sha256(("\n".join(lines[:n]) + "\n").encode()).hexdigest() for n in range(1, len(lines) + 1)}
        self.assertIn(sha(plan), recorded)                     # the file is one of the recorded states of the plan ...
        self.assertIn(recorded[0], states)                     # ... and it contains the plan as first fixed, unchanged

    def test_the_exploratory_tables_come_back_from_the_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            pb = Path(tmp) / "paper_b_selection"               # the folder layout the script expects
            (pb / "exploratory").mkdir(parents=True)
            (pb / "paper_ind" / "figures" / "src").mkdir(parents=True)
            shutil.copy(AS_RUN / "board_x.py", pb / "exploratory")
            shutil.copy(EXPL / "as_run" / "paper_ind" / "figures" / "src" / "hb.py", pb / "paper_ind" / "figures" / "src")
            try:
                os.symlink(EXPL / "results", pb / "exploratory" / "results", target_is_directory=True)
                os.symlink(REPO / "heldback", pb / "heldback", target_is_directory=True)
            except OSError as ex:
                self.skipTest(f"symbolic links are not available here: {ex!r}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            p = subprocess.run([sys.executable, "-B", "board_x.py"], cwd=pb / "exploratory", env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-3000:])
            for name in ("BOARD_X.txt", "values_x.json"):
                self.assertEqual((pb / "exploratory" / name).read_bytes(), (EXPL / name).read_bytes(), name)

    def test_the_thesis_bank_tables_come_back_from_the_result_files(self):
        V = json.loads((EXPL / "thesis_bank" / "values_thesis_paper.json").read_text())
        bundles = [b for b in V if b != "summary"]
        self.assertEqual(len(bundles), 6)
        n = 0
        for b in bundles:
            self.assertEqual(set(V[b]["rows"]), {"duel_f", "duel_h", "trace", "csfs", "soft"})
            for s, row in V[b]["rows"].items():
                z = np.load(EXPL / "thesis_bank" / "results" / b / "r0" / f"{s}.npz")
                acc = z["accT"].astype(np.float64) * 100
                at = lambda k: float(acc[min(k, len(acc)) - 1])                                    # noqa: E731
                self.assertEqual(row["length"], len(z["order"]))
                for k, v in row["at"].items():
                    self.assertEqual(v, at(int(k)), (b, s, k))
                self.assertAlmostEqual(row["fixed"], float(np.mean([at(k) for k in (5, 10, 20, 40, 60)])), places=9)
                kb1 = duelfs.size_b1(z["cv"].astype(np.float64), int(z["nq"]))
                self.assertEqual((row["kb1"], row["b1"]), (kb1, at(kb1)), (b, s))
                self.assertEqual(row["t_test_l1"], at(row["t_size"]), (b, s))                     # second reading: the test value at its size
                n += 1
        self.assertEqual(n, 30)
        for s, summary in V["summary"].items():                # the means over the six datasets
            for key in ("fixed", "b1", "t_test_l1"):
                self.assertAlmostEqual(summary["mean"][key], float(np.mean([V[b]["rows"][s][key] for b in bundles])), places=9)

    def test_the_same_order_in_the_registered_run(self):
        """The registered part of THESIS_BANK_PAIRED.txt comes back from heldback/results: DUEL-H against the three
        earlier selectors at the B1 size, dataset by dataset (a texture dataset is the mean of its three banks)."""
        V = json.loads((EXPL / "thesis_bank" / "values_thesis_paired.json").read_text())["registered"]
        res = REPO / "heldback" / "results"
        numerical = ["gisette", "Prostate_GE", "SMK_CAN_187", "CLL_SUB_111", "GLA-BRA-180", "warpPIE10P", "Carcinom", "Yale", "COIL20", "ORL"]
        texture = ["TC13", "NB", "STEX", "ALOT"]

        def value(ds, s):
            out = []
            for bundle in ([ds] if ds in numerical else [f"{ds}_{b}" for b in ("classical", "lbp", "resnet")]):
                vals = []
                for f in sorted((res / bundle).glob(f"r*/{s}.npz")):
                    z = np.load(f)
                    k = min(duelfs.size_b1(z["cv"].astype(np.float64), int(z["nq"])), len(z["accT"]))
                    vals.append(100 * float(z["accT"][k - 1]))
                out.append(float(np.mean(vals)))
            return float(np.mean(out))

        for s in ("duel_h", "soft", "csfs", "trace"):
            for ds in numerical + texture:
                self.assertAlmostEqual(value(ds, s), V[ds][s]["mean"], places=9, msg=(ds, s))
        lost = {s: [ds for ds in numerical + texture if value(ds, "duel_h") - value(ds, s) < -0.1] for s in ("soft", "csfs", "trace")}
        self.assertEqual(lost["soft"], ["TC13", "STEX"])
        self.assertEqual(lost["csfs"], ["SMK_CAN_187", "TC13", "STEX"])
        self.assertEqual(lost["trace"], ["SMK_CAN_187", "TC13", "STEX"])
        for s in lost:
            self.assertEqual(V[f"wtl_{s}"]["lost"], lost[s])


if __name__ == "__main__":
    unittest.main()
