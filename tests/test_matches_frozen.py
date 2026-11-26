"""The package gives the same lists and the same accuracy curves as the frozen files, selector by selector.

The frozen files (frozen/) are run as they are, in their own process; the package (duelfs/_engine, derived from them)
is run in another process, on the same data and on the same device (the CPU, one thread). Every one of the 23
selectors of the held-back run is compared: its list, its test accuracy curve, its cross-validated curve and the two
sizes. Also checked here: the derived files are exactly what tools/derive_engine.py gives, and the frozen files carry
the checksums recorded with the protocol.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN_COMPETITORS = REPO / "frozen" / "paper_b_selection" / "competitors"

BODY = r'''
import json
import numpy as np

rng = np.random.default_rng(3)
n, d, C, K = 200, 24, 4, 10
y = np.arange(n) % C
x = rng.normal(size=(n, d))
x[:, :6] += (rng.normal(size=(C, 6)) * 1.2)[y]
x[:, 6] = x[:, 0] + 0.05 * rng.normal(size=n)                    # a near copy of an informative feature
tr = (np.arange(n) // C) % 2 == 0                               # every class in both parts
te = ~tr
ms = duel.zfit(x[tr])
xtr, xte = duel.zapply(x[tr], ms), duel.zapply(x[te], ms)
ytr, yte = y[tr], y[te]
folds = duel.cv_folds(ytr, None, seed=0)
out = {}
for name in H.ALL_NAMES:
    order, _ = H.select(name, xtr, ytr, folds, K, seed=0)
    accT, cv, nq = H.curves(order, xtr, ytr, xte, yte, folds)
    out[name] = dict(order=order, accT=[float(v) for v in accT], cv=[float(v) for v in cv], nq=int(nq),
                     sizes=[int(v) for v in H.sizes(cv, nq)] if len(order) else None)   # a subset selector may keep nothing
h = duel.select_hybrid(xtr, ytr, folds, K=K, seed=0)
out["duel_h/select_hybrid"] = dict(order=h["order"], cv=[float(v) for v in h["cv"]], k=int(h["k"]),
                                   pair_starts=[int(v) for v in h["pair_starts"]])
print("RESULT " + json.dumps(out))
'''
HEAD_FROZEN = f"import sys\nsys.path.insert(0, {str(FROZEN_COMPETITORS)!r})\nimport zoo\nimport harness as H\nimport duel\n"
HEAD_PACKAGE = "from duelfs._engine import harness as H\nfrom duelfs._engine import duel\n"


def run(head):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run([sys.executable, "-B", "-c", head + BODY], cwd=REPO, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr[-3000:])
    return json.loads(next(line for line in p.stdout.splitlines() if line.startswith("RESULT "))[7:])


class TestFrozen(unittest.TestCase):
    def test_every_selector_matches_the_frozen_code(self):
        frozen, package = run(HEAD_FROZEN), run(HEAD_PACKAGE)
        self.assertEqual(len(frozen), 24)                         # 23 selectors + the full output of DUEL-H
        self.assertEqual(set(frozen), set(package))
        for name in frozen:
            with self.subTest(selector=name):
                self.assertEqual(frozen[name], package[name])

    def test_the_engine_is_derived_from_the_frozen_files(self):
        p = subprocess.run([sys.executable, "-B", "tools/derive_engine.py", "--check"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_the_frozen_files_carry_the_recorded_checksums(self):
        p = subprocess.run([sys.executable, "-B", "tools/verify_frozen.py", "-q"], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
