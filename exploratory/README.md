# Exploratory analyses

Everything in this folder was done **after the results of the held-back run were known**. None of it was part of
the protocol, and none of it supports a claim of the paper. The protocol allows such additions only under the label
"exploratory" (its section 8); this folder is that label.

There are three parts.

## 1. Additions to the held-back comparison

Made on 2026-11-19 and 20, from a plan fixed before any of these computations touched the held-back data.

| File | What it is |
|---|---|
| `BOARD_X.txt` | Every table of this part. |
| `values_x.json` | The same numbers, for programs. |
| `DEV_ADDED.txt`, `results/stg_choice.json` | Development results of the added selectors, and the choice of the STG setting made on them. |
| `results/heldback/<bundle>/r<replicate>/<selector>.npz` | The lists and curves of the three added selectors (186 files, same fields as `../heldback/README.md`). |
| `results/readouts/<bundle>/r<replicate>.npz` | The other classifiers, the random rankings and the all-features accuracy on each bundle and replicate (62 files). |
| `results/dev/` | Results of the added selectors on the development datasets (464 files). |

What was added, on the fourteen held-back datasets and with the treatment of the registered run:

- **Three recent selectors**: OLS (the FastCan package), LassoNet and STG (stochastic gates). The STG setting was
  chosen on the development data.
- **Two reference points**: all features, and random rankings.
- **Three other classifiers** on the saved rankings: the 1-NN with the Euclidean distance, the 5-NN with the L1
  distance, and linear discriminant analysis.
- **The stability** of the selected sets over the replicates.

What it shows, in short (`BOARD_X.txt` has everything):

- With few features (mean over 5 to 60), DUEL-F reaches 79.67 % against 76.03 for OLS, 75.53 for LassoNet and 73.13
  for STG, and is above each of them on 13 or 14 of the 14 datasets.
- At the size of rule B1, **LassoNet ties with DUEL-H**: 84.86 % against 84.92, with 7 datasets won, 2 tied and 5 lost
  by DUEL-H (p = 0.75). STG (81.65) and OLS (81.53) are below.
- All features give 80.67 %; DUEL-H is above on the 14 datasets.
- Random rankings give 61.12 % with few features and 76.05 % at the B1 size.
- Under the Euclidean 1-NN, DUEL-F and the Jeffries-Matusita selector with the pooled covariance remain the two
  highest rows (78.73 and 78.75 %).

## 2. DUEL on the descriptor bank of the authors' earlier work

Reported in the supplement of the paper (Section S9).

The bank holds 19,695 features (Haralick features of reduced-size chromatic co-occurrence matrices and extended
opponent-colour local binary patterns, in five colour spaces; Alimoussa et al., J. Imaging 2022). It exists for six
sets of colour texture images:

| Bundle | Dataset | Training / test images | Classes |
|---|---|---|---|
| `TC13_thesis` | Outex-TC13 | 680 / 680 | 68 |
| `NB_thesis` | NewBarkTex | 816 / 816 | 6 |
| `NB2_thesis` | NewBarkTex2 | 204 / 204 | 6 |
| `USP_thesis` | USPtex | 1,146 / 1,146 | 191 |
| `STEX_thesis` | STex | 3,808 / 3,808 | 476 |
| `PARQUET_thesis` | Parquet | 114 / 114 | 38 |

Five rankings were computed on each: DUEL-F, DUEL-H, and the three selectors of the authors' earlier line (trace-SFS,
CSFS, Soft-CSFS). No other selector was run on this bank.

| File | What it is |
|---|---|
| `thesis_bank/results/<bundle>/r0/<selector>.npz` | The 30 result files, same fields as in the held-back run. |
| `thesis_bank/THESIS_BANK_PAPER.txt` | The tables, dataset by dataset, and their summary. |
| `thesis_bank/values_thesis_paper.json` | The same numbers and the curves. |
| `thesis_bank/THESIS_BANK_REDUNDANCY.txt` | How redundant this bank is, next to the three banks of the registered run. |
| `thesis_bank/THESIS_BANK_PAIRED.txt` | Paired tests on the test images at the B1 sizes, and the same selectors in the registered run. |
| `thesis_bank/THESIS_BANK_ACCOUNTS.txt` | DUEL-F's accounts replayed along its lists, and the redundancy inside the five lists. |
| `thesis_bank/HELDBACK_ACCOUNTS.txt` | The same replay on the 22 bundles of the registered run. |

Two readings are given: the treatment of the registered run (L1 1-NN, mean over 5 to 60 features, size of rule B1),
and the size rule of the authors' earlier work (the size with the highest accuracy of the Euclidean 1-NN in a
three-fold cross-validation repeated ten times, among the first 100 features). The second reading was fixed before it
was computed.

What it shows (means over the six datasets, test accuracy in %):

| | DUEL-F | DUEL-H | trace-SFS | CSFS | Soft-CSFS |
|---|---|---|---|---|---|
| Mean over 5 to 60 features | **88.63** | 88.55 | 83.60 | 86.18 | 87.70 |
| Size of rule B1 | 91.22 | 91.19 | 91.03 | 91.50 | **92.19** |
| Size rule of the earlier work, L1 1-NN on the test part | 91.24 | 90.93 | 90.81 | **92.15** | 91.61 |

- With few features DUEL-F is the highest of the five on the four datasets with at least 680 training images, and
  below the best of the three others on NewBarkTex2 and Parquet.
- **At a cross-validated size DUEL-H does not lead on this bank.** With rule B1 it is below Soft-CSFS on five datasets
  of six; with the size rule of the earlier work it is below CSFS and below Soft-CSFS on five datasets.

Reading this result (checks made afterwards, on the five stored rankings; no selector was run):

- **Dataset by dataset, the difference is established on STex only.** With each list at its B1 size, a paired test on
  the test images (exact McNemar test) separates DUEL-H from Soft-CSFS and from CSFS on STex (54 against 89 images
  that only one of the two classifies correctly, p = 0.004; 44 against 92, p < 0.001) and on no other dataset
  (p of 0.18 or more, and of 0.08 or more). The eighteen tests are not corrected for multiplicity.
- **The registered run shows the same order on the same datasets.** Against Soft-CSFS, DUEL-H wins 12 of the 14
  held-back datasets; its two losses are Outex-TC13 (82.84 against 83.09 %) and STex (90.58 against 91.27 %). This
  bank repeats that order with another descriptor; it does not reverse a lead.
- **Two explanations that the data do not support.** Redundancy: the bank is far more redundant than the registered
  ones (on Outex-TC13, 96 % of its features belong to a group of features correlated at 0.95 or more, against 14 % for
  the handcrafted bank and 1 % for the ResNet-50 bank), but the lists drawn from it are not: among the first 120
  features of DUEL-F, 4 to 26 pairs are correlated that much on five datasets (Soft-CSFS: 7 to 23), and on STex 4
  against 11 for Soft-CSFS. Early closing of DUEL's accounts: no class pair keeps a modelled error above 1 % after 15
  to 39 features here, but the accounts close as early on 18 of the 22 bundles of the registered run, where DUEL-F's
  lists still gain 0.6 point on average between 40 features and their end.
- Why the CSFS family is ahead on STex is not established.

The feature files themselves (about 1 GB) are not in the repository.

## 3. Other classifiers on the saved rankings

Reported in the supplement of the paper (Section S10) and in its Section 5.6. Made on 2026-11-27, from a plan fixed
before the computations; its dated record is kept by the authors, and the manifest holds its checksums. No selector
was run: nine other classifiers read the rankings saved by the registered run, with its training and test parts, its
standardisation and its folds. Settings are the defaults of scikit-learn 1.7.0; nothing was tuned.

- **Two other nearest-neighbour rules** (from part 1): the 1-NN with the Euclidean distance and the 5-NN with the L1
  distance.
- **Three closed-form classifiers**, computed after every prefix of a ranking and equal to scikit-learn's: the
  nearest class mean, Gaussian naive Bayes, and LDA with Ledoit-Wolf shrinkage. For them the cross-validated accuracy
  along the ranking was also computed, so that each could choose its own number of features (rule B1).
- **Four scikit-learn classifiers:** logistic regression, the linear SVM, the RBF SVM and the random forest.
  - Logistic regression and the linear SVM were fitted on the GPU for STex and ALOT, by L-BFGS on the same objectives.
  - The RBF SVM and the random forest were not run on these two datasets.

| File | What it is |
|---|---|
| `classifiers/results/heldback/<bundle>/r<replicate>.npz` | Nearest class mean, naive Bayes and LDA along every ranking: test and cross-validated accuracy after each prefix (62 files). |
| `classifiers/results/dev/` | The same on the development configurations, with the variants of DUEL saved by the tournament (58 files). |
| `classifiers/results_sk/heldback/` | Logistic regression, linear SVM, RBF SVM and random forest at 5 to 120 features, and each classifier with all the features (56 files). |
| `classifiers/results_gpu/heldback/` | Logistic regression and linear SVM on STex and ALOT (6 files). |
| `classifiers/BOARD_CLF.txt`, `BOARD_SK.txt`, `BOARD_DEV.txt`, `PART1_SAVED.txt`, `values_*.json` | Every table of the study, over all the rankings: the registered ones, the three selectors of part 1 and random rankings. |
| `classifiers/paper_tables/` | Tables S20 to S23 of the supplement (`tab_c_*.tex`) and `make_tables_clf.log`, which holds every number quoted there. The tests are recomputed over the registered selectors only, as in the paper. |

What it shows (registered selectors, `classifiers/paper_tables/make_tables_clf.log`):

- **With few features** (mean over 5 to 60):
  - under each of the ten classifiers, DUEL-F and the Jeffries-Matusita selector with the pooled covariance are the
    two highest filters, at most 0.34 point apart and never significantly different;
  - DUEL-F leads the best other filter by 1.6 to 3.3 points, except under naive Bayes (0.2 point).
- **When the classifier chooses the size:**
  - with the nearest class mean and with LDA, DUEL-H's list and DUEL-F's ranking are again the first two of the 22
    hybrids;
  - with naive Bayes they are sixth and eighth, and no hybrid differs significantly from DUEL-H.
- **LDA:**
  - it is 2.42 points above the L1 1-NN on DUEL-F's ranking (higher on 12 datasets, lower on COIL20 and ALOT), and
    above it with every ranking;
  - with all the features it is higher still on the four datasets where it could be fitted;
  - logistic regression and the linear SVM are about as accurate with DUEL-F's first 120 features as with all of
    them.
- **On development data:** without the saturation, 4.5 to 7.6 points are lost under every classifier. Full-strength
  correlations cost 1.3 to 1.9 points with the three classifiers that ignore correlations, and 0.2 point with LDA.

## The code, as it ran

`as_run/` holds the scripts exactly as they ran (one phrase of a docstring of `classifiers/run_convex.py` was
reworded afterwards; the manifest records it), in the folder layout of the authors' machine: they expect to sit in
`paper_b_selection/exploratory/`, next to the folders of `../frozen/paper_b_selection/`. They are here to be read,
and to show how each number was obtained; they are not part of the package.

| File (under `as_run/exploratory/`) | What it does |
|---|---|
| `added.py` | The three added selectors, each wrapping its reference package. |
| `run_added.py`, `run_all.sh` | Run them on the bundles, with the frozen treatment. |
| `choose_stg.py`, `dev_added.py` | The development check and the choice of the STG setting. |
| `readouts.py` | The other classifiers, the random rankings, all features, the stability. |
| `board_x.py` | Builds `BOARD_X.txt` and `values_x.json` from the result files. |
| `test_added.py`, `test_readouts.py` | Their tests. |
| `thesis_bank/build_bundles.py` | Builds the six bundles from the feature files of the earlier work. |
| `thesis_bank/run_thesis.py`, `run_thesis.sh`, `run_sfs_csfs.sh` | Run the five selectors on them through the frozen runner. |
| `thesis_bank/thesis_protocol.py` | The two readings; writes `THESIS_BANK_PAPER.txt` and the values. |
| `thesis_bank/redundancy.py` | The redundancy measurements. |
| `thesis_bank/paired_at_b1.py`, `accounts_replay.py`, `accounts_heldback.py` | The checks made afterwards (paired tests, replay of the accounts). |
| `classifiers/clf.py` | Nearest class mean, naive Bayes and LDA after every prefix of a ranking (closed form). |
| `classifiers/run_clf.py`, `run_all_clf.sh` | Run them on the held-back and development rankings. |
| `classifiers/sk_readouts.py`, `run_all_sk.sh` | The scikit-learn pass: four classifiers, and every classifier with all the features. |
| `classifiers/convex.py`, `run_convex.py`, `run_all_gpu.sh` | Logistic regression and linear SVM on STex and ALOT, on the GPU. |
| `classifiers/board_clf.py`, `board_sk.py`, `board_dev.py`, `part1_saved.py` | The tables of the study. |
| `classifiers/test_clf.py`, `test_convex.py`, `check_lda.py`, `explain_lda.py`, `guard.py` | Tests, the check of LDA against part 1, and the temperature guard of the laptop. |
| `MANIFEST.sha256` | Checksums of the plan and of the scripts, written at each stage before the corresponding computations. |

- `as_run/paper_ind/figures/src/hb.py` is the loader of the registered results that `board_x.py` imports.
- `as_run/paper_ind/tables/src/make_tables_clf.py` recomputes the tests of Supplementary Section S10 over the
  registered selectors and writes `classifiers/paper_tables/`.
- The added selectors need three packages that are not dependencies of `duelfs`: `fastcan` 0.5.0, `lassonet` 0.0.22
  and `stg` 0.1.2. `as_run/exploratory/pkgs/lifelines/` is a two-file stand-in for a package that `stg` imports and
  that these runs do not use.
- `tests/test_exploratory.py` checks what can be checked without the data: the scripts carry the checksums of the
  manifest, `board_x.py` gives the stored `BOARD_X.txt` again from the result files, and the first reading of the
  thesis-bank tables comes back from its 30 result files.

## What is not here

- **The plan of part 1 and its dated record.** They are kept by the authors. The manifest holds the checksum of the
  plan at each stage.
- The feature files of the thesis bank, and the data bundles of the held-back run (`../docs/DATA.md`).
- The logs of the runs, and the report of the classifier study.
- The scripts that typeset the tables and figures of the paper.
