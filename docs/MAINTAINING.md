# Maintaining this repository

For the authors and for anyone who takes the code over. The README says what the repository is; this page says how to
change it without breaking what it proves.

## Three rules

1. **Never edit `frozen/` or `exploratory/as_run/`.** Those files are the evidence of the runs; their checksums
   are in the protocol and in the manifest of the exploratory analyses.
2. **Never edit `duelfs/_engine/` or `tests/engine/` by hand.** They are produced from `frozen/` by
   `tools/derive_engine.py`. To change how they are derived, change the tool and run it; it also rewrites
   `docs/ENGINE_DIFF.md`.
3. **New work goes in the public layer**: `duelfs/api.py`, new modules next to it, `tests/`, `examples/`, `docs/`.

After any change:

```bash
python tools/derive_engine.py --check
python tools/verify_frozen.py
python -m unittest discover -s tests -t .
```

## Where things are

| You want to | Look at |
|---|---|
| use a selector | `README.md`, `examples/quickstart.py`, `duelfs/api.py` |
| understand DUEL | `duelfs/_engine/ref_v1.py`, then `duelfs/_engine/duel.py` |
| find something in the engine | `docs/ENGINE_MAP.md` |
| see how the package differs from the frozen files | `docs/ENGINE_DIFF.md` |
| read or rebuild the results of the paper | `heldback/README.md` |
| know what the checksums prove | `frozen/README.md` |
| know about the data | `docs/DATA.md` |
| read the exploratory analyses | `exploratory/README.md` |

## Common tasks

**Add a selector.** Write it in a new module of `duelfs/` (not in the engine), with the signature
`f(X, y, K) -> list of column indices`, where `X` is z-scored and `y` is coded 0 to C-1. Add its name to `METHODS` in
`duelfs/api.py` and route it in `rank` and `Selector.fit`, which today send every name to the engine. Add a test that
it finds planted features (see `tests/engine/test_zoo.py` for the pattern). A selector added this way is not one of the
paper's: say so in its description.

**Rename the package.** The name `duelfs` is in `pyproject.toml`, in the folder name, in `PKG` at the top of
`tools/derive_engine.py`, and in the imports of `tests/` and `examples/`. Change them, run the derivation again, run
the tests.

**Correct an error in a selector of the paper.** Do not touch the engine. The frozen files are what the paper
reports; a corrected version is a new selector with a new name (see above), and the difference is documented.

**Add the data bundles.** Put the `.npz` files in `heldback/data/` (they are ignored by git). `tools/verify_frozen.py`
then checks their checksums too.

## Environment variables

| Variable | Meaning |
|---|---|
| `DUELFS_HELDBACK` | folder of the held-back run (default: `heldback/` at the root of the repository). Needed when the package is installed without `-e`. |
| `DUELFS_DEV_ROOT` | folder that contains `paper_b_selection/` with the development data; two tests are skipped without it |
| `TOURNEY_GPU_CAP` | bytes of GPU memory the engine may take (default 2.4e9) |
| `CUDA_VISIBLE_DEVICES` | set it to an empty string to compute on the CPU |

## Before the repository is made public

- [x] Licence: MIT (`LICENSE`), chosen by the authors on 2026-11-26.
- [ ] Read what will become public and cannot be reworded, because it is part of the frozen record: the paths of the
      authors' machine in ten files of `frozen/`, and the record of changes of `heldback/PROTOCOL.md`, which quotes
      the instructions that led to each change.
- [ ] Decide where the data bundles go, after checking the terms of each dataset (`docs/DATA.md`), and write the
      address in `docs/DATA.md`.
- [ ] Decide whether the plan of the exploratory analyses is added (`exploratory/PLAN.md`: its first 181 lines carry
      the checksums of `exploratory/as_run/exploratory/MANIFEST.sha256`, and `tests/test_exploratory.py` can check
      them). Its header names who wrote and ran these analyses and the journal aimed at, so read it first.
- [ ] Put the address of the repository (https://github.com/medalimoussa/duel-fs) in the paper (Data and code
      availability). It is already in `README.md`.
- [ ] Complete `CITATION.cff` when the paper has a reference.
- [ ] Run the three commands above on a clean clone of the public repository. On the authors' machine the test suite
      passes on the CPU and on the GPU, and the runner gave 212 results of three small bundles identical to the
      stored ones on the GPU.
