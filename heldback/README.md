# The held-back run

"Held-back" means that no selector had seen these fourteen datasets before the protocol was fixed. The run was made
once, on 2026-11-18, between 04:21 and 12:25.

| File | What it is |
|---|---|
| `PROTOCOL.md` | The protocol, FINAL on 2026-11-17: datasets, selectors, common treatment, tables, statistics, what may be claimed, and the record of every later change (section 11). A copy of `../frozen/paper_b_selection/heldback/PROTOCOL.md`. |
| `data/MANIFEST.json` | The fourteen datasets: source file, checksum, shape, classes, replicates, split, groups. |
| `data/*.npz` | The data bundles. **Not in the repository** (`../docs/DATA.md`). |
| `results/BOARD.txt` | Every table and statistic of the run, as the protocol fixed them. |
| `results/VALUES.csv` | One line per dataset, bank, replicate and selector. |
| `results/<bundle>/r<replicate>/<selector>.npz` | One result (1,420 files). |
| `results/<bundle>/r<replicate>/<selector>.failed.json` | One selector that was not run (6 files, see below). |

## A result file

```python
import numpy as np
z = np.load("heldback/results/NB_classical/r0/duel_h.npz")
```

| Field | Meaning |
|---|---|
| `order` | the list of the selector: column indices, best first, at most 120 |
| `accT` | accuracy of the L1 1-NN on the test part after 1, 2, ... features of the list |
| `cv` | the same accuracy cross-validated inside the training part (five folds) |
| `nq` | number of query rows of that cross-validation; the size rule B1 needs it |
| `secs` | seconds the selector took |
| `d` | number of features of the bundle |
| `device` | `cuda` or `cpu` |

The size kept by rule B1 is `duelfs.size_b1(z["cv"], int(z["nq"]))`, and the test accuracy at that size is
`z["accT"][size - 1]`.

A bundle is one dataset (ten numerical datasets, five replicates each) or one descriptor bank of a colour texture
dataset (`TC13`, `NB`, `STEX`, `ALOT`, each with the banks `classical`, `lbp` and `resnet`, one replicate). That gives
62 pairs of bundle and replicate, with 23 selectors each.

## The six selectors that were not run

`jm_class` (the Jeffries-Matusita selector with class covariances) needs memory that grows with the number of class
pairs. The protocol fixed in advance that it is "not run" where it needs more than 4 GB: Outex-TC13 classical, the
three STex banks, ALOT classical and ALOT ResNet. Each case has a `.failed.json` file with the reason. No other
selector failed anywhere.

## Build the tables again

```bash
python -m duelfs._engine.heldback_board
```

It reads the result files, prints every table, and writes `results/BOARD.txt` and `results/VALUES.csv`, which come out
identical to the stored ones (`../tests/test_heldback_results.py`). It takes a few seconds and uses no GPU.

## Run the comparison again

You need the data bundles in `heldback/data/` (`../docs/DATA.md`) and the package installed (`pip install -e .`).

```bash
python -m duelfs._engine.run_heldback                     # every bundle, every selector
python -m duelfs._engine.run_heldback Yale ORL            # some bundles
python -m duelfs._engine.run_heldback --only duel_f,duel_h,fisher Yale
```

- A result that already exists is not computed again: move `results/` away first, or point the environment variable
  `DUELFS_HELDBACK` to another folder that holds `PROTOCOL.md` and `data/`.
- Each bundle and replicate runs in its own process. A selector that runs out of GPU memory is run again on the CPU; a
  selector still running after 24 hours is stopped and recorded as failed.
- On a GPU, the process limits itself to 2.4 GB of GPU memory by default; set `TOURNEY_GPU_CAP` (in bytes) to change
  it. The run of the paper used 3 GB.
- The whole run took about eight hours on the authors' laptop (one 8 GB GPU).
- On the same kind of device, expect the stored results again: a partial rerun of Yale, ORL and warpPIE10P on the
  authors' GPU gave 212 results identical to the stored ones. On the CPU, 10 of 11 recomputed lists were the same and
  one (HSIC Lasso) differed. Other library versions were not tried.
- If another program takes the GPU during a run, some selectors fail with CUDA errors that the runner does not treat
  as "out of memory", so they are recorded as failed instead of being run again on the CPU. Delete their
  `.failed.json` files and start the run again.
