# Map of the engine (`duelfs/_engine/`)

The engine is the code of the paper's experiments, kept line for line (`docs/ENGINE_DIFF.md` lists the 99 lines that
differ from the frozen files: imports and paths). It grew during the development of the method, so it holds more than
DUEL needs and it keeps the working names of the project. This page says where things are.

**If you only want to use the selectors, stay in `duelfs/api.py`.** Nothing here is a stable interface.

## Start here

| File | Lines | What it is |
|---|---|---|
| `ref_v1.py` | 75 | **DUEL-F in plain NumPy**, with the formulas in its header. The definition of the method. Slow; for reading and testing. |
| `duel.py` | 108 | **The entry point of DUEL**: `rank_filter` (DUEL-F), `select_hybrid` (DUEL-H), the size rule `size_b1`, the folds, the constants. |
| `harness.py` | 56 | The one protocol every selector goes through: its list, the test accuracy curve, the cross-validated curve, the two sizes. |
| `zoo.py` | 603 | The competitors, behind one call `rank(name, X, y, K)`. Each new selector cites its paper and states its departures from it. |
| `wrapper.py` | 88 | The forward wrapper on the cross-validated L1 1-NN. |

## The engine DUEL runs on

| File | Lines | What it is |
|---|---|---|
| `tourney.py` | 1,362 | The fast implementation of the pairwise criterion (`Stats`, `Pair`, `forward`) and every option tried during development. The dictionary `V` names the variants; DUEL uses two of them (below). |
| `pairstart.py` | 311 | Pair starts: two features taken together when neither helps alone, checked by the cross-validated classifier (used by DUEL-H). |
| `stopping.py` | 220 | `nn_curve`: accuracy of the L1 1-NN after 1, 2, ... features. Also the study of stopping rules. |
| `jm.py` | 150 | The Jeffries-Matusita selector with class covariances (`jm_class`). |
| `engines.py` | 412 | Exact incremental computations on the GPU or the CPU (nearest-neighbour engines, device choice `DEV`). |
| `run_proto.py`, `run_proto2.py` | 164, 154 | First versions of the pairwise criteria; `tourney.py` builds on `PairSweep`. |
| `run_rethink.py`, `data.py`, `l1_readout.py` | 493, 125, 120 | The development test bed: loading a development dataset and its splits, the L1 1-NN readout. They need the development data. |

## The selectors reused from the authors' earlier code

| File | Lines | What it is |
|---|---|---|
| `fsb.py` | 302 | trace-SFS, CSFS and Soft-CSFS. |
| `fs_benchmark.py` | 424 | Fisher score, ReliefF, mRMR, JMI, CMIM. |
| `run_csfs_original.py`, `run_robust_csfs.py`, `feature_selection_common.py`, `evaluate_trace_test_curves.py` | 140, 650, 662, 241 | Helpers imported by `fs_benchmark.py`, from the authors' earlier work on CSFS. They are why matplotlib is a dependency. |

## The held-back run

| File | Lines | What it is |
|---|---|---|
| `run_heldback.py` | 206 | Runs every selector on every bundle and replicate, each in its own process, and records every failure. Refuses to start unless the protocol says FINAL. |
| `heldback_board.py` | 301 | Builds every table and statistic of the protocol from the result files. |

## Development variants (reached only from the tests and from options DUEL does not use)

| File | Lines | What it is |
|---|---|---|
| `hybrid.py`, `hybrid3.py` | 73, 244 | Two variants tried during development and not kept. |
| `ref_edc.py` | 69 | NumPy reference of another variant not kept. |

## Names you will meet

| Name | Meaning |
|---|---|
| `v1` | DUEL-F (the variant of `tourney.V` frozen on 2026-11-14). |
| `v2c_fast` | DUEL-H: `v1` with pair starts checked by cross-validation, and a fast pre-screen of the pairs. |
| B1 | The size rule: the largest size whose cross-validated accuracy is within one binomial standard error of the best. |
| account | The running separation of one pair of classes (`D` in the code); its error term saturates as the pair gets separated. |
| partner term | The part of the criterion for correlations that differ between classes. |
| TRAIN, A, B | The three parts of a development dataset: selection uses TRAIN only; A and B were used to compare variants. |
| tournament | The development stage in which the parts of the method were compared on the development datasets. |
| rethink | The development test bed that the tournament ran on. |
| zoo | The set of competitors. |
| bank | A set of descriptors computed on the images of a texture dataset (`classical`, `lbp`, `resnet`). |
| bundle | One data file of the held-back run: a numerical dataset, or one bank of a texture dataset. |
| memo 14, memo 22, ... | The authors' dated working notes. They are not in this repository. |
| Paper B | This paper. |

## Two things to know before calling the engine directly

- **Labels must be 0, 1, ..., C-1 with every class present.** With an unused class number DUEL returns an empty
  list without an error. The public interface renumbers the labels for you.
- **Features must be z-scored with the training statistics** (`duel.zfit`, `duel.zapply`). The public interface does it
  for you.
