# DUEL: feature selection for nearest-neighbour classifiers

Code, protocol and results of the paper

> **DUEL: multiclass feature selection for nearest-neighbour classifiers with one error account per class pair**
> Mohamed Alimoussa and Amal El Kaid (manuscript in preparation).

![Overview of DUEL: the training set, one error account per class pair, the credit given where pairs are confused, and the size chosen by the classifier](docs/overview.png)

*Overview (Figure 1 of the paper), drawn on ISOLET, a development dataset of 26 spoken letters: after ten selected
features, 265 of the 325 pairs of letters are settled and 60 are still confused, such as B-E, G-T and M-N; the next
feature is credited for what it removes from those.*

DUEL chooses the features that a nearest-neighbour classifier needs. It keeps one error account per pair of classes,
so a new feature is credited where two classes are still confused. It comes in two versions:

- **DUEL-F**, a filter: it ranks the features and uses no classifier.
- **DUEL-H**, a hybrid: the same ranking, where the cross-validated 1-NN (L1 distance) also chooses how many
  features to keep.

This repository holds four things:

1. **`duelfs/`**, a Python package with DUEL, the 21 selectors it was compared with, a forward wrapper, and the
   evaluation they all share.
2. **`heldback/`**, the protocol of the comparison, fixed before any result existed, and every result of the run
   (1,420 result files, with the tables built from them).
3. **`frozen/`**, the exact files of that run, with the checksums that were recorded when the protocol was fixed.
4. **`exploratory/`**, the analyses made after the results were known: three more selectors, other classifiers,
   and DUEL on the descriptor bank of the authors' earlier work. They support no claim of the paper; on that bank
   DUEL-H does not lead (`exploratory/README.md`).

## Install

```bash
git clone https://github.com/medalimoussa/duel-fs.git
cd duel-fs
pip install -e .
```

Tested on Linux with Python 3.10.12, NumPy 1.26.4, SciPy 1.15.3, PyTorch 2.6.0, scikit-learn 1.7.0 and matplotlib
3.10.7 (`requirements.txt`). A GPU is used when PyTorch sees one and is not required.

## Quick start

```python
from duelfs import DUEL

selector = DUEL().fit(X_train, y_train)     # DUEL-H, on the training rows only
selector.selected_                          # the kept columns, best first
X_train_small = selector.transform(X_train)
X_test_small = selector.transform(X_test)
```

`X_train` is a table (rows, features) and `y_train` holds one class label per row, of any type. The features are
z-scored with the training statistics inside `fit`; you do not need to scale them first.

```python
import duelfs

duelfs.rank("duel_f", X_train, y_train, max_features=60)    # DUEL-F: an ordered list of columns
duelfs.rank("mrmr", X_train, y_train, max_features=60)      # any other selector, same call
duelfs.Selector("fisher", size="b1").fit(X_train, y_train)  # any selector with the size rule of the paper
duelfs.nn_accuracy_curve(order, X_train, y_train, X_test, y_test)   # L1 1-NN accuracy after 1, 2, ... features
```

`python examples/quickstart.py` runs all of this on synthetic data in a few seconds and prints:

```text
DUEL-H keeps 7 features: [0, 6, 7, 3, 1, 5, 2]
test accuracy: 80.0 % with the selected features, 30.0 % with all 300 features
DUEL-F, first 10 of the ranking: [0, 6, 7, 3, 1, 5, 2, 4, 148, 91]
fisher   keeps  15 features, test accuracy 70.0 %
mrmr     keeps  10 features, test accuracy 83.3 %
soft     keeps  11 features, test accuracy 78.0 %
```

On this synthetic draw mRMR is ahead of DUEL-H. One synthetic set shows how to call the package, not which selector is
better: the comparison of the paper is in `heldback/results/BOARD.txt`.

The interface is `duelfs/api.py` (under 300 lines, every function documented). `DUEL` and `Selector` follow the
scikit-learn conventions (`fit`, `transform`, `get_params`) and work inside a `Pipeline`.

## The selectors

| Name | Kind | What it is |
|---|---|---|
| `duel_f` | ranking | DUEL-F |
| `duel_h` | hybrid | DUEL-H |
| `fisher` | ranking | Fisher score |
| `relieff` | ranking | ReliefF |
| `multisurf` | ranking | MultiSURF (Urbanowicz et al., 2018) |
| `mrmr` | ranking | mRMR, mutual information difference form |
| `jmi` | ranking | joint mutual information |
| `cmim` | ranking | conditional mutual information maximisation |
| `trace` | ranking | sequential forward selection on the trace criterion |
| `csfs` | ranking | CSFS (Alimoussa et al., 2021) |
| `soft` | ranking | Soft-CSFS |
| `jm_pool` | ranking | Jeffries-Matusita selector with DUEL's pooled covariance |
| `jm_class` | ranking | Jeffries-Matusita selector with class covariances (small problems only) |
| `ncfs` | ranking | neighbourhood component feature selection, L1 distance (Yang, Wang & Zuo, 2012) |
| `hsic` | ranking | HSIC Lasso (Yamada et al., 2014; Climente-Gonzalez et al., 2019) |
| `rf` | ranking | random-forest importance (Breiman, 2001) |
| `l1lr` | ranking | L1-penalised multinomial logistic regression, order of entry |
| `cat` | ranking | correlation-adjusted t-scores (Zuber & Strimmer, 2009) |
| `wdfs`, `uwdfs` | ranking | worst-case discriminative selection and its uncorrelated version (Liao et al., 2019) |
| `fcbf` | subset | fast correlation-based filter (Yu & Liu, 2004) |
| `fast` | subset | FAST, clustering by minimum spanning tree (Song, Ni & Wang, 2013) |
| `wrapper` | wrapper | forward selection on the cross-validated accuracy of the L1 1-NN |

These are the authors' own implementations in NumPy and PyTorch (the random-forest importance uses scikit-learn's
forest). They are not the reference implementations of the cited papers. For the ten selectors added for this
comparison, a departure from the paper is stated in the function (`duelfs/_engine/zoo.py`).

## The results of the paper

The comparison used fourteen datasets that no selector had seen before the protocol was fixed (2 to 476 classes, up to
49,151 features), evaluated once. Every selector got the same classifier, the same cross-validation and the same size
rule. In short: DUEL-H had the highest mean accuracy of the 22 hybrids and was significantly above 8 of them; DUEL-F
was significantly more accurate than 17 of the 18 other filters and tied with `jm_pool`; the predicted growth of
DUEL-H's lead with the number of classes was not observed.

- `heldback/PROTOCOL.md`: the protocol, with its record of changes.
- `heldback/results/BOARD.txt`: every table and statistic of the run.
- `heldback/results/VALUES.csv`: one line per dataset, bank, replicate and selector.
- `heldback/results/<bundle>/r<replicate>/<selector>.npz`: the list, the seconds, the test accuracy after 1, 2, ...
  features, the cross-validated curve, the device.

```python
import numpy as np
z = np.load("heldback/results/Yale/r0/duel_h.npz")
z["order"], z["accT"], z["cv"], int(z["nq"])       # list, test accuracy curve, CV curve, number of CV queries
```

To build the tables again from the result files (a few seconds, no GPU):

```bash
python -m duelfs._engine.heldback_board            # prints the tables; BOARD.txt and VALUES.csv come out unchanged
```

`heldback/README.md` explains the files and how to run the comparison again; `docs/DATA.md` explains the data, which
are not in this repository.

## Check that this is the code of the run

```bash
python tools/verify_frozen.py             # the frozen files carry the checksums recorded with the protocol
python tools/derive_engine.py --check     # the package is the frozen code with only imports and paths changed
python -m unittest discover -s tests -t . # the whole test suite: about a minute on one processor core, no GPU needed
```

- `frozen/` holds the files of the run, unchanged. `frozen/README.md` says what each checksum proves.
- `duelfs/_engine/` is derived from them by `tools/derive_engine.py`: only import lines and paths differ, 99 lines in
  all, each listed in `docs/ENGINE_DIFF.md`. No line is added or removed.
- `tests/test_matches_frozen.py` runs the frozen files and the package side by side: the 23 selectors give the same
  lists and the same accuracy curves.
- `tests/test_heldback_results.py` builds the tables from the result files and finds the stored ones, byte for byte.
- `tests/test_exploratory.py` does the same for the exploratory tables.

## Read the method

1. `duelfs/_engine/ref_v1.py`: DUEL-F in 75 lines of plain NumPy, with the formulas in its header. It is the
   definition; the fast version is tested against it.
2. `duelfs/_engine/duel.py`: the entry point of both versions and their constants.
3. `docs/ENGINE_MAP.md`: what every other file of the engine does, and the internal names you will meet there.

To change or extend the repository, read `docs/MAINTAINING.md` first: it gives the three rules that keep the
evidence intact, and the list of things to settle before the repository is made public.

## Limits

- **The engine is experiment code.** `duelfs/_engine/` is kept line for line as it ran, with the options explored
  during development. Only the interface in `duelfs/api.py` is meant to stay stable.
- **No data.** The feature files of the fourteen datasets are not in the repository, and building the colour texture
  features needs code that is not here (`docs/DATA.md`).
- **Not included:** the development data and results, the plan and record of the exploratory analyses, and the
  scripts that typeset the tables and figures of the paper.
- **The exploratory scripts are not part of the package.** They are kept as they ran (`exploratory/as_run/`).
- **Devices.** The results of the paper were computed on a GPU. In a partial rerun of three small bundles with this
  package on the authors' machine, the 212 results computed on the GPU were identical to the stored ones, lists and
  curves. Of 11 recomputed on the CPU, 10 gave the same list and one (HSIC Lasso) a list that differs from position
  23 on. Every stored result records its device.
- **Tested on one configuration only** (Linux, Python 3.10, the versions above).

## Cite

The paper is not published yet; `CITATION.cff` will be completed when it is.

## Licence

MIT (see `LICENSE`).
