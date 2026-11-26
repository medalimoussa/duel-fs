"""The stored results of the held-back run are complete, and the tables of the paper come back from them.

heldback/results holds one file per selector, bundle and replicate. The script of the protocol
(duelfs._engine.heldback_board) builds every table and statistic from these files alone; here it must give the stored
BOARD.txt and VALUES.csv again, byte for byte. Nothing is written into heldback/.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from duelfs._engine import harness
from duelfs._engine import heldback_board as board

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "heldback" / "results"
MANIFEST = REPO / "heldback" / "data" / "MANIFEST.json"


class TestHeldbackResults(unittest.TestCase):
    def test_one_record_per_selector_bundle_and_replicate(self):
        runs = sorted(p for p in RES.glob("*/r*") if p.is_dir())
        self.assertEqual(len(runs), 62)                                       # (bundle, replicate) pairs of the run
        self.assertEqual(len({p.parent.name for p in runs}), 22)              # 10 numerical sets + 4 texture sets x 3 banks
        n_ok = n_failed = 0
        for run in runs:
            done = {p.name[:-4] for p in run.glob("*.npz")}
            failed = {p.name[:-12] for p in run.glob("*.failed.json")}
            self.assertEqual(done | failed, set(harness.ALL_NAMES), run)
            self.assertFalse(done & failed, run)
            n_ok, n_failed = n_ok + len(done), n_failed + len(failed)
        self.assertEqual((n_ok, n_failed), (1420, 6))
        for f in RES.glob("*/r*/*.failed.json"):                              # the six are the memory rule, not errors
            rec = json.loads(f.read_text())
            self.assertEqual((f.name, rec["kind"]), ("jm_class.failed.json", "not run"))

    def test_a_result_file_has_the_documented_fields(self):
        z = np.load(RES / "Yale" / "r0" / "duel_h.npz")
        self.assertEqual(set(z.files), {"order", "secs", "accT", "cv", "nq", "d", "device"})
        self.assertEqual(len(z["order"]), len(z["accT"]))
        self.assertEqual(len(z["order"]), len(z["cv"]))

    def test_the_tables_come_back_from_the_results(self):
        man = json.loads(MANIFEST.read_text())
        txt, _ = board.build(RES, man)
        self.assertEqual(txt + "\n", (RES / "BOARD.txt").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "VALUES.csv"
            board.write_values(RES, man, harness.ALL_NAMES, out)
            self.assertEqual(out.read_bytes(), (RES / "VALUES.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
