# The frozen files: the exact code of the held-back run

Nothing in this folder is ever edited. These are the files that ran the comparison of the paper, in the folder layout
they had on the authors' machine (`paper_b_selection/` and `scripts/`), so that the checksum files can be used as they
were written. The package (`../duelfs/_engine/`) is derived from them by `../tools/derive_engine.py`.

Check everything with one command, from the root of the repository:

```bash
python tools/verify_frozen.py
```

## What the checksums prove

| Record | Written | What it fixes |
|---|---|---|
| `paper_b_selection/frozen/duel_2026-11-16/MANIFEST.sha256` and `frozen_spec.json` | 2026-11-16 | DUEL itself: its code and its constants, before the comparison was designed in detail |
| `paper_b_selection/heldback/FINAL_MANIFEST.sha256` | 2026-11-17, 10:20 | The protocol, all the code of the run and the data bundles that existed, when the protocol became FINAL |
| `paper_b_selection/heldback/FINAL_MANIFEST_ADDITIONS.sha256` | 2026-11-18 | The STex and ALOT bundles, made after FINAL by the code of the manifest, and the dataset manifest extended with them |
| Section 11 of `paper_b_selection/heldback/PROTOCOL.md` | 2026-11-17 and 18 | Every change made after FINAL, with its reason, its time and the new checksum |
| `EXTRA_FILES.sha256` | when this repository was assembled | Nine files that the frozen code or its tests need and that the manifest of the protocol does not list |

The first held-back result was written after all of these changes: each entry of section 11 says "no held-back result
existed".

## The four files that no longer match the manifest of 2026-11-17

`sha256sum -c` on the manifest reports four mismatches among the code files. Each is explained by the records above,
and `tools/verify_frozen.py` checks the explanation instead of trusting it:

- **`heldback/PROTOCOL.md`.** Its change record (section 11) lives in the file itself, so the file changed when the
  record was filled. Put section 11 back to its state at FINAL (the single line `- (none)`) and the file has the
  checksum of the manifest again: sections 1 to 10 are exactly as they were when the protocol became FINAL.
- **`competitors/heldback_board.py` and `competitors/test_board.py`.** An error of the analysis script, found by the
  development check, was fixed on 2026-11-17 at 17:00. Section 11 gives the reason and the new checksums.
- **`heldback/tools/stage3_heldback_run.sh`.** The launcher's scheduling was changed twice on 2026-11-17. Section 11
  gives both changes and the checksum after each.

Two helper files were added after FINAL (`heldback/tools/gpu_shepherd.py` and its test); section 11 records them
too. The dataset manifest (`heldback/data/MANIFEST.json`) was replaced when the last bundles were made; its checksum is
in the additions file.

## The nine files of `EXTRA_FILES.sha256`

The manifest of the protocol lists the files that define the run, but the code imports a few more, and three test
files were not listed. They are here so that the frozen code runs as it is. Their checksums were taken when this
repository was assembled, not at FINAL; their dates of last change are all before the protocol became FINAL.

| File | Last changed | Why it is needed |
|---|---|---|
| `paper_b_selection/rethink/run_proto.py` | 2026-11-11 | imported by `run_proto2.py` |
| `scripts/feature_selection_common.py` | 2026-04-15 | imported by `run_robust_csfs.py` |
| `scripts/evaluate_trace_test_curves.py` | 2026-04-16 | imported by `fs_benchmark.py` |
| `paper_b_selection/tournament/hybrid.py` | 2026-11-15 | a development variant, used by `test_tourney.py` |
| `paper_b_selection/tournament/hybrid3.py` | 2026-11-16 | a development variant, used by `test_tourney.py` |
| `paper_b_selection/tournament/ref_edc.py` | 2026-11-16 | a NumPy reference of a development variant, used by `test_tourney.py` |
| `paper_b_selection/rethink/test_engines.py`, `test_proto2.py` | 2026-11-11 | tests of the engine |
| `paper_b_selection/code/test_fsb.py` | 2026-11-09 | tests of trace-SFS, CSFS and Soft-CSFS |

## What is here but cannot run from this repository

- **The builders of the colour texture features** (`code/bank_heldback.py`, `code/bank_classical.py`,
  `scripts/lbp_family_baselines.py`, `scripts/v13_resnet50_baseline.py`, `scripts/run_classical_lbpu2_baseline.py`).
  They are in the manifest, so they are kept as evidence, but they import the code base of another paper of the
  authors, which is not in this repository (`../docs/DATA.md`).
- **The launch scripts** (`heldback/tools/*.sh`, `gpu_shepherd.py`) and `competitors/dev_board.py`. They hold paths of
  the authors' machine and schedule the run on its single GPU. To run the comparison again, use the package
  (`../heldback/README.md`).

## Reading these files

They are working files of the project and keep its vocabulary: "memo 22" refers to the authors' dated notes (not in
this repository), "Paper B" is this paper, and the names of the development stages are explained in
`../docs/ENGINE_MAP.md`. The record of changes of the protocol quotes the instructions that led to each change.
