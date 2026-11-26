# Held-back run of Paper B: protocol

**STATUS: FINAL (2026-11-17), on the user's word ("let's make it final").** From now on nothing in sections 1 to 10
changes. `competitors/run_heldback.py` runs only while this line says FINAL. The SHA-256 checksums of this file, of the
code and of the held-back bundles that existed at FINAL are in `heldback/FINAL_MANIFEST.sha256`. Section 10 lists what
changed between the draft and FINAL; section 11 is the only place where later entries are allowed (the rule of
section 9).

## 1. Methods under test (frozen 2026-11-16, `frozen/duel_2026-11-16/`)

- **DUEL-F (filter):** `duel.rank_filter`. No classifier anywhere.
- **DUEL-H (hybrid):** `duel.select_hybrid`. The list to 120 features with pair starts arbitrated by the CV L1 1-NN,
  then size rule B1.

## 2. Datasets (no selector has seen them; `heldback/data/MANIFEST.json`)

| Group | Dataset | Classes | Split | Replicates | CV groups inside TRAIN |
|---|---|---|---|---|---|
| Colour texture, 3 banks each (classical 13,011; LBP 114; ResNet-50 2,048) | Outex TC13 | 68 | official 680 / 680 | 1 | none (one image per class) |
| | NewBarkTex | 6 | official 816 / 816 | 1 | source image (4 tiles) |
| | STex | 476 | official LISIC 3,808 / 3,808 | 1 | none (one image per class) |
| | ALOT | 250 | Hugging Face `mcimpoi/alot`: 20,000 / 5,000 | 1 | none |
| Selection benchmarks (scikit-feature) | GISETTE, Prostate_GE, SMK_CAN_187, CLL_SUB_111, GLA-BRA-180, warpPIE10P, Carcinom, Yale, COIL20, ORL | 2 to 40 | stratified 50 / 50, seeds 100 to 104 | 5 | none |

- The STex and ALOT bundles are made after FINAL, by the code in the manifest (`code/bank_heldback.py`, the same
  functions as the other banks, then `heldback/tools/make_bundles.py`). Their checksums, and that of the extended
  `MANIFEST.json`, go in `heldback/FINAL_MANIFEST_ADDITIONS.sha256` when they are made.
- The thesis bank (19,695 features) was not available at FINAL, so it is not in the run.

## 3. Common treatment

- **Data:** features z-scored with TRAIN statistics; the TEST part is used only by the final classifier.
- **Classifier:** 1-NN with the L1 distance, TRAIN as the gallery.
- **CV inside TRAIN:** 5 folds, whole groups where groups exist, else stratified random folds (seed = replicate).
  Queries: every TRAIN row up to 3,000 (size rule) / 2,500 (pair check), else 2,500 fixed rows (seed 7 + replicate).
- **List length:** K = min(120, d).
- **Device:** the GPU when it is free, else the CPU; recorded with every result.

## 4. Selectors

| Family | Selectors |
|---|---|
| Filters (rankings) | DUEL-F; Fisher score; ReliefF; MultiSURF; mRMR (MID); JMI; CMIM; trace-SFS; CSFS; Soft-CSFS; Jeffries–Matusita, pooled covariance (and with class covariances where P × 120 × d × 4 bytes ≤ 4 GB); NCFS (L1); HSIC Lasso (block); random-forest importance; L1 logistic regression (path order); CAT scores; WDFS; UWDFS-2 |
| Subset filters (own size) | FCBF; FAST |
| Hybrids | every filter's list + the same size rule B1 on the same CV; DUEL-H |
| Wrapper | forward selection on the CV L1 1-NN accuracy (margin breaks ties), same CV, then B1 |

- Implementations: `competitors/zoo.py`, `competitors/wrapper.py` (tests: `competitors/test_zoo.py`); every deviation
  from a paper is written in its function.
- The class-covariance Jeffries–Matusita (P = number of class pairs, d = number of features) is known before the run
  not to fit on TC13 classical, the three STex banks, and ALOT ResNet and classical. It is reported there as "not run".

## 5. What is measured

For every dataset, replicate, bank and selector:
- the list;
- the seconds it took, and the device;
- TEST accuracy after 1, 2, …, K features;
- the CV curve on TRAIN;
- the B1 size and the size of the highest CV accuracy.

## 6. Tables and statistics (decided now)

1. **Filters:** TEST accuracy at 5, 10, 20, 40, 60 and 120 features, and their mean over 5 to 60. On a bank with fewer
   than 120 features (the LBP bank, 114), "120" means all its features. DUEL-F against each filter.
2. **Hybrids:** TEST accuracy at the B1 size, and the number of features kept. DUEL-H against each hybrid. Sensitivity:
   the same at the size of the highest CV accuracy.
3. **Wrapper and subset filters:** at their B1 size (and FCBF / FAST at their own size).
4. **One value per dataset:** the mean over replicates; for a texture dataset, also the mean over its 3 banks (each bank
   is shown too).
5. **Statistics over the 14 datasets:**
   - a Friedman test per table, over the selectors that ran on every dataset;
   - DUEL against each competitor by a Wilcoxon signed-rank test on the datasets where both ran, Holm-corrected within
     the table;
   - next to every mean: the median, the mean rank, the largest shortfall from the best selector of the table, and the
     number of datasets won / tied / lost (ties within 0.1 point).
6. **Prediction (stated 2026-11-16, from memo 14):** DUEL-H's advantage over the median of the other hybrids (DUEL-H
   excluded; the hybrids that ran on every dataset) grows with the number of classes. Test: Spearman correlation over
   the datasets, one-sided. Reported whatever it gives.
7. **Failures:**
   - A selector fails on a bundle when it raises an error, runs out of memory, or is still running after 24 hours on
     one bundle and replicate (it is then stopped). Every failure is reported where it happened, with its reason.
   - A selector that failed somewhere is left out of the Friedman test and the ranks, and is compared with DUEL on the
     datasets where it ran (same Holm family).
   - No dataset is left out because a competitor failed.
   - If DUEL fails on a dataset, that dataset counts as a loss for DUEL against every selector that ran there, and the
     tests use the other datasets.

## 7. What will be claimed, and only if the data say so

- "Highest mean accuracy among the hybrids (or the filters)": only if DUEL is first in that table, among the selectors
  that ran on every dataset.
- "Better than X": only where the Holm-corrected test gives p < 0.05.
- "DUEL's advantage grows with the number of classes": only if the one-sided Spearman test gives p < 0.05.
- Never "first", never "best everywhere".

## 8. Reporting

- Every dataset, every selector, every failure (out of memory, time), the run times, and the sizes kept; every value is
  in `heldback/results/VALUES.csv`, the tables in `heldback/results/BOARD.txt` (`competitors/heldback_board.py`).
- No dataset is removed after the run.
- The development results go in the supplement, labelled as development.
- Anything not fixed here (another classifier, the thesis bank, a new analysis) can only be added as exploratory, and
  is labelled so.

## 9. After FINAL

- The code that runs is the code of `heldback/FINAL_MANIFEST.sha256`.
- The held-back run starts after the development check has finished on all 15 development configurations, with every
  selector running there without error.
- An implementation error (a crash, or code that does not match its paper or its test) found before or during the run
  may be fixed. The fix is tested, dated and listed in section 11, and the selector is run again on every bundle. A fix
  to DUEL must leave its development lists unchanged (unit test `test_frozen_duel_reproduces_development_lists`).
- Nothing is ever changed because of an accuracy.

## 10. Changes between the draft and FINAL

- 2026-11-16: draft v1.
- 2026-11-17, before FINAL and before any held-back result existed:
  1. Section 6, item 7 (failures) added. The draft's analysis script would have removed TC13, STex and ALOT from every
     table, because the class-covariance Jeffries–Matusita cannot run there.
  2. "120 features" defined for the LBP bank (114 features).
  3. "The median hybrid" defined: DUEL-H excluded.
  4. The mean rank and the largest shortfall from the best selector added next to every mean (descriptive only).
  5. The claim on the number of classes tied to p < 0.05.
  6. The time limit: 24 hours per selector, bundle and replicate.
  7. Section 9 (what may still happen after FINAL).
  8. The thesis bank: not available at FINAL, so not in the run.
  9. The device is recorded with every result.
  10. A selector that runs out of GPU memory (the run caps it at 3 GB) is run again on the CPU, as section 3 says;
      it is not recorded as failed.
  11. The run is launched by `heldback/tools/stage3_heldback_run.sh`, which checks the conditions of section 9 first.

## 11. Implementation fixes after FINAL (the rule of section 9)

- 2026-11-17, 16:40, no held-back result existed: `heldback/tools/stage3_heldback_run.sh` waited for a free GPU
  without end before running the classical banks of STex and ALOT, against section 3 ("the GPU when it is free, else
  the CPU"). It now runs them on the CPU once the CPU runner has finished, if the GPU is still busy. No other change.
  New checksum of the launcher: SHA-256 7dbc02b5f84eb2d7…
- 2026-11-17, 17:00, no held-back result existed (scheduling, at the user's request, not an implementation fix): "wait
  till GPU is free for the runs instead of cpu". The run now waits for a free GPU, and one GPU runner takes every bundle,
  numerical datasets first; the CPU fallback of the previous entry is removed. Every result still follows section 3:
  the GPU when it is free; the CPU only for a selector that does not fit in the 3 GB GPU slice (section 10, item 10).
  The launcher also gives a development selector that failed on the GPU one more try on the CPU, so that section 9 can
  be met. New checksum of the launcher: SHA-256 14ae4c4e3f4e3cd1…
- 2026-11-17, 17:00, no held-back result existed (implementation error of the analysis script, found by the
  development check): CSFS and Soft-CSFS keep one feature per cluster, so their lists can be shorter than K (42 to
  106 features on the 114-feature LBP banks of development). `heldback_board.py` then gave them no value at the
  larger fixed sizes, which would have removed them from every texture dataset without any failure. Now a list
  shorter than k is evaluated with its whole list at size k (the rule of section 6, item 1, for a bank with fewer than
  120 features), and every short list is reported in the board. Not driven by any accuracy. New checksums:
  `heldback_board.py` SHA-256 3d626be76491db97…, `test_board.py` 72ab6554654f36f7… (11 tests pass).
- 2026-11-18, 01:08, no held-back result existed (scheduling, at the user's request, not an implementation fix):
  "continue all your calculations, because another session will launch once we are finished (5 min after the end of
  the runs)". Between our own steps the GPU stayed idle long enough for that session to start too early: the bundling,
  the 10-minute interval of the completeness check of stage 3, a CPU retry, a CPU fallback after a GPU out-of-memory.
  A helper, `heldback/tools/gpu_shepherd.py`, now holds 512 MB of GPU memory during those idle phases, releases it
  before each step that waits for a free GPU, and writes `heldback/RUNS_FINISHED.txt` once the board is written (it
  also draws the paper's result figures, from the board, on the CPU). It changes no selector, data, order, device rule
  or result, and touches neither the launchers nor the runner; the runner's 3 GB slice of the 8 GB GPU is unaffected.
  Checksums: `gpu_shepherd.py` SHA-256 c79345a6ab8a805a…, `test_gpu_shepherd.py` d026e81ecb5d3dbd… (5 tests pass).
