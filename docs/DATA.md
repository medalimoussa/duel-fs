# The data

The feature files of the held-back run are **not in this repository**: they total 1.1 GB, three of them are above the
size GitHub accepts for one file, and the terms of redistribution of each dataset have to be checked first. This page
says what they are, how they are stored, and how to use your own data instead.

## To use the package on your own data, you need nothing from here

`duelfs.DUEL().fit(X_train, y_train)` and the other calls of the README take plain arrays. The bundles below are only
needed to run the comparison of the paper again.

## The fourteen held-back datasets

Ten numerical datasets from the scikit-feature repository (`.mat` files with `X` and `Y`; GLA-BRA-180 from a copy
kept by the authors), five replicates each, a
stratified half of the rows for training and the other half for testing (seed 100 + replicate):

| Bundle | Rows | Features | Classes |
|---|---|---|---|
| gisette | 7,000 | 5,000 | 2 |
| Prostate_GE | 102 | 5,966 | 2 |
| SMK_CAN_187 | 187 | 19,993 | 2 |
| CLL_SUB_111 | 111 | 11,340 | 3 |
| GLA-BRA-180 | 180 | 49,151 | 4 |
| warpPIE10P | 210 | 2,420 | 10 |
| Carcinom | 174 | 9,182 | 11 |
| Yale | 165 | 1,024 | 15 |
| COIL20 | 1,440 | 1,024 | 20 |
| ORL | 400 | 1,024 | 40 |

Four colour texture datasets with their official training and test parts, one replicate, and three descriptor banks
each, so three bundles per dataset (`<name>_classical`, `<name>_lbp`, `<name>_resnet`):

| Dataset (bundle prefix) | Training / test images | Classes | Cross-validation groups |
|---|---|---|---|
| Outex-TC13 (`TC13`) | 680 / 680 | 68 | none |
| NewBarkTex (`NB`) | 816 / 816 | 6 | the source image (4 tiles) |
| STex (`STEX`) | 3,808 / 3,808 | 476 | none |
| ALOT (`ALOT`) | 20,000 / 5,000 | 250 | none |

| Bank | Features | Content |
|---|---|---|
| `classical` | 13,011 | ten handcrafted families: LBP, CLBP, LTP, OCLBP, LPQ, BSIF, MRELBP, GLCM, Gabor, colour |
| `lbp` | 114 | the LBP family alone |
| `resnet` | 2,048 | features of a ResNet-50 |

`heldback/data/MANIFEST.json` gives, for each dataset, the source file and its checksum, the shape, the class sizes,
the replicates and the split. The checksums of the bundles themselves are in the two manifest files of
`frozen/paper_b_selection/heldback/`; `python tools/verify_frozen.py` checks every bundle found in `heldback/data/`.

## Format of a bundle

One compressed NumPy file `heldback/data/<bundle>.npz`:

| Field | Content |
|---|---|
| `X` | the features, (rows, features), not standardized |
| `y` | the class of every row, coded 0 to C-1 |
| `n_reps` | number of replicates |
| `tr_0`, `te_0`, `tr_1`, ... | row indices of the training and test parts of each replicate |
| `groups` | optional: a group label per row; the cross-validation inside the training part then keeps whole groups together |

A bundle in this format, placed in `heldback/data/`, is run by
`python -m duelfs._engine.run_heldback <bundle>` (`heldback/README.md`).

## How the bundles were built

- **Numerical datasets.** `frozen/paper_b_selection/heldback/tools/make_bundles.py` reads the `.mat` files,
  renumbers the classes and draws the five splits. It is short and uses only NumPy and SciPy; it expects the folder
  layout of the authors' machine, so read it as the exact recipe.
- **Colour texture datasets.** The three banks are computed from the images by
  `frozen/paper_b_selection/code/bank_heldback.py` and the files it imports. These import the code base of another
  paper of the authors (learnable local binary patterns), which is not in this repository, so the banks cannot be
  rebuilt from here.

## The descriptor bank of the authors' earlier work

The exploratory comparison of `exploratory/README.md` uses 19,695 features computed on six texture datasets for the
authors' earlier work. Its six bundles (about 1 GB, same format as above) are not in the repository either; their
checksums are in `exploratory/as_run/exploratory/MANIFEST.sha256`, and
`exploratory/as_run/exploratory/thesis_bank/build_bundles.py` shows how they were built.

## Development data

DUEL's design choices were made on nine other datasets (fifteen configurations), before the held-back datasets were
opened. Those data and results are not in the repository either. Two tests need one of them (madelon) and are skipped
without it. If you have the authors' development folder, set the environment variable `DUELFS_DEV_ROOT` to the folder
that contains `paper_b_selection/` and they run.
