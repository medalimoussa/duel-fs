# Every line that differs between the frozen files and the derived files

Written by `tools/derive_engine.py`; do not edit. The frozen files (`frozen/`) are the exact code of the
held-back run. The derived files (`duelfs/_engine/`, `tests/engine/`) are what the package runs. Line numbers
are the same on both sides: no line is added or removed.

**99 changed lines in 32 files.** They are of three kinds: imports of other engine modules,
`sys.path` edits (now `pass`), and the lines listed in `SPECIFIC` in the tool (paths, the child process of the
runner, two docstring lines).

## `duelfs/_engine/duel.py`  (from `frozen/paper_b_selection/tournament/duel.py`): 3 lines

```diff
@@ line 26 @@
-import pairstart as PS
+from . import pairstart as PS
@@ line 27 @@
-import stopping as S
+from . import stopping as S
@@ line 28 @@
-import tourney as T
+from . import tourney as T
```

## `duelfs/_engine/tourney.py`  (from `frozen/paper_b_selection/tournament/tourney.py`): 11 lines

```diff
@@ line 32 @@
-    sys.path.insert(0, str(p))
+    pass
@@ line 33 @@
-import data as DATA  # noqa: E402
+from . import data as DATA  # noqa: E402
@@ line 34 @@
-import engines as E  # noqa: E402
+from . import engines as E  # noqa: E402
@@ line 35 @@
-import fsb  # noqa: E402
+from . import fsb  # noqa: E402
@@ line 36 @@
-import run_rethink as RR  # noqa: E402
+from . import run_rethink as RR  # noqa: E402
@@ line 37 @@
-from l1_readout import l1_acc  # noqa: E402
+from .l1_readout import l1_acc  # noqa: E402
@@ line 38 @@
-from run_proto2 import PairSweep  # noqa: E402
+from .run_proto2 import PairSweep  # noqa: E402
@@ line 45 @@
-OUT = HERE / "out"
+OUT = DATA.PB / "tournament" / "out"
@@ line 1210 @@
-        import jm
+        from . import jm
@@ line 1213 @@
-        import hybrid
+        from . import hybrid
@@ line 1222 @@
-        import pairstart
+        from . import pairstart
```

## `duelfs/_engine/pairstart.py`  (from `frozen/paper_b_selection/tournament/pairstart.py`): 1 line

```diff
@@ line 20 @@
-import tourney as T
+from . import tourney as T
```

## `duelfs/_engine/stopping.py`  (from `frozen/paper_b_selection/tournament/stopping.py`): 1 line

```diff
@@ line 21 @@
-import tourney as T
+from . import tourney as T
```

## `duelfs/_engine/jm.py`  (from `frozen/paper_b_selection/tournament/jm.py`): 1 line

```diff
@@ line 26 @@
-import tourney as T
+from . import tourney as T
```

## `duelfs/_engine/ref_v1.py`  (from `frozen/paper_b_selection/tournament/ref_v1.py`): 0 lines

## `duelfs/_engine/ref_edc.py`  (from `frozen/paper_b_selection/tournament/ref_edc.py`): 0 lines

## `duelfs/_engine/hybrid.py`  (from `frozen/paper_b_selection/tournament/hybrid.py`): 1 line

```diff
@@ line 21 @@
-import tourney as T
+from . import tourney as T
```

## `duelfs/_engine/hybrid3.py`  (from `frozen/paper_b_selection/tournament/hybrid3.py`): 5 lines

```diff
@@ line 2 @@
-"""Decision 3 of memo 20 (the user's go, 2026-11-16): let the classifier choose among DUEL's candidates.
+"""Decision 3 of memo 20 (2026-11-16): let the classifier choose among DUEL's candidates.
@@ line 12 @@
-  wpool    the user's proposal: a forward wrapper (the same classifier) restricted to DUEL's 120-feature list.
+  wpool    a forward wrapper (the same classifier) restricted to DUEL's 120-feature list.
@@ line 29 @@
-import pairstart as PS
+from . import pairstart as PS
@@ line 30 @@
-import stopping as S
+from . import stopping as S
@@ line 31 @@
-import tourney as T
+from . import tourney as T
```

## `duelfs/_engine/data.py`  (from `frozen/paper_b_selection/rethink/data.py`): 1 line

```diff
@@ line 15 @@
-ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")
+ROOT = Path(__import__("os").environ.get("DUELFS_DEV_ROOT", "DUELFS_DEV_ROOT-is-not-set"))
```

## `duelfs/_engine/engines.py`  (from `frozen/paper_b_selection/rethink/engines.py`): 0 lines

## `duelfs/_engine/l1_readout.py`  (from `frozen/paper_b_selection/rethink/l1_readout.py`): 4 lines

```diff
@@ line 17 @@
-sys.path.insert(0, str(HERE))
+pass
@@ line 18 @@
-import data as DATA  # noqa: E402
+from . import data as DATA  # noqa: E402
@@ line 19 @@
-import engines as E  # noqa: E402
+from . import engines as E  # noqa: E402
@@ line 20 @@
-import run_rethink as RR  # noqa: E402
+from . import run_rethink as RR  # noqa: E402
```

## `duelfs/_engine/run_proto.py`  (from `frozen/paper_b_selection/rethink/run_proto.py`): 4 lines

```diff
@@ line 28 @@
-sys.path.insert(0, str(HERE))
+pass
@@ line 29 @@
-import engines as E  # noqa: E402
+from . import engines as E  # noqa: E402
@@ line 30 @@
-import run_rethink as RR  # noqa: E402
+from . import run_rethink as RR  # noqa: E402
@@ line 31 @@
-import fsb  # noqa: E402
+from . import fsb  # noqa: E402
```

## `duelfs/_engine/run_proto2.py`  (from `frozen/paper_b_selection/rethink/run_proto2.py`): 4 lines

```diff
@@ line 33 @@
-sys.path.insert(0, str(HERE))
+pass
@@ line 34 @@
-import engines as E  # noqa: E402
+from . import engines as E  # noqa: E402
@@ line 35 @@
-import run_rethink as RR  # noqa: E402
+from . import run_rethink as RR  # noqa: E402
@@ line 36 @@
-import run_proto as RP  # noqa: E402
+from . import run_proto as RP  # noqa: E402
```

## `duelfs/_engine/run_rethink.py`  (from `frozen/paper_b_selection/rethink/run_rethink.py`): 7 lines

```diff
@@ line 27 @@
-sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE.parent.parent / "scripts"))
+pass; pass; pass
@@ line 28 @@
-import data as DATA  # noqa: E402
+from . import data as DATA  # noqa: E402
@@ line 29 @@
-import engines as E  # noqa: E402
+from . import engines as E  # noqa: E402
@@ line 30 @@
-import fsb  # noqa: E402
+from . import fsb  # noqa: E402
@@ line 32 @@
-OUT = HERE / "out"
+OUT = DATA.PB / "rethink" / "out"
@@ line 43 @@
-    for f in (HERE / "engines.py", HERE / "data.py", HERE / "run_rethink.py", HERE.parent / "code/fsb.py"):
+    for f in (HERE / "engines.py", HERE / "data.py", HERE / "run_rethink.py", HERE / "fsb.py"):
@@ line 109 @@
-            import fs_benchmark as fb
+            from . import fs_benchmark as fb
```

## `duelfs/_engine/zoo.py`  (from `frozen/paper_b_selection/competitors/zoo.py`): 7 lines

```diff
@@ line 40 @@
-        sys.path.insert(0, str(p))
+        pass
@@ line 41 @@
-import tourney as T  # noqa: E402
+from . import tourney as T  # noqa: E402
@@ line 182 @@
-    import fs_benchmark as fb
+    from . import fs_benchmark as fb
@@ line 558 @@
-    import fs_benchmark as fb
+    from . import fs_benchmark as fb
@@ line 563 @@
-    import fsb
+    from . import fsb
@@ line 572 @@
-            import jm
+            from . import jm
@@ line 581 @@
-    import duel
+    from . import duel
```

## `duelfs/_engine/wrapper.py`  (from `frozen/paper_b_selection/competitors/wrapper.py`): 2 lines

```diff
@@ line 19 @@
-import zoo as Z
+from . import zoo as Z
@@ line 71 @@
-    import duel
+    from . import duel
```

## `duelfs/_engine/harness.py`  (from `frozen/paper_b_selection/competitors/harness.py`): 4 lines

```diff
@@ line 19 @@
-import zoo as Z
+from . import zoo as Z
@@ line 20 @@
-import stopping as S
+from . import stopping as S
@@ line 21 @@
-import duel
+from . import duel
@@ line 38 @@
-        import wrapper
+        from . import wrapper
```

## `duelfs/_engine/run_heldback.py`  (from `frozen/paper_b_selection/competitors/run_heldback.py`): 6 lines

```diff
@@ line 31 @@
-HB = HERE.parent / "heldback"
+HB = Path(os.environ.get("DUELFS_HELDBACK", HERE.parent.parent / "heldback"))
@@ line 74 @@
-    import harness as H
+    from . import harness as H
@@ line 75 @@
-    import duel
+    from . import duel
@@ line 76 @@
-    import tourney as T
+    from . import tourney as T
@@ line 146 @@
-    cmd = cmd or [sys.executable, "-B", str(Path(__file__).resolve()), "--child"]
+    cmd = cmd or [sys.executable, "-B", "-m", "duelfs._engine.run_heldback", "--child"]
@@ line 202 @@
-    import harness as H
+    from . import harness as H
```

## `duelfs/_engine/heldback_board.py`  (from `frozen/paper_b_selection/competitors/heldback_board.py`): 3 lines

```diff
@@ line 31 @@
-import harness as H                               # noqa: E402
+from . import harness as H                               # noqa: E402
@@ line 32 @@
-import zoo as Z                                   # noqa: E402
+from . import zoo as Z                                   # noqa: E402
@@ line 34 @@
-HB = Path(__file__).resolve().parent.parent / "heldback"
+HB = Path(os.environ.get("DUELFS_HELDBACK", Path(__file__).resolve().parent.parent.parent / "heldback"))
```

## `duelfs/_engine/fsb.py`  (from `frozen/paper_b_selection/code/fsb.py`): 0 lines

## `duelfs/_engine/fs_benchmark.py`  (from `frozen/scripts/fs_benchmark.py`): 4 lines

```diff
@@ line 28 @@
-import run_robust_csfs as rr
+from . import run_robust_csfs as rr
@@ line 29 @@
-from run_csfs_original import DEFAULT_THRESHOLDS, clustering_trace, long_dependency_clusters
+from .run_csfs_original import DEFAULT_THRESHOLDS, clustering_trace, long_dependency_clusters
@@ line 30 @@
-from evaluate_trace_test_curves import one_nn_euclidean, standardize_from_train
+from .evaluate_trace_test_curves import one_nn_euclidean, standardize_from_train
@@ line 32 @@
-ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")
+ROOT = Path(".")
```

## `duelfs/_engine/run_csfs_original.py`  (from `frozen/scripts/run_csfs_original.py`): 1 line

```diff
@@ line 31 @@
-import run_robust_csfs as rr
+from . import run_robust_csfs as rr
```

## `duelfs/_engine/run_robust_csfs.py`  (from `frozen/scripts/run_robust_csfs.py`): 1 line

```diff
@@ line 27 @@
-from feature_selection_common import (
+from .feature_selection_common import (
```

## `duelfs/_engine/evaluate_trace_test_curves.py`  (from `frozen/scripts/evaluate_trace_test_curves.py`): 1 line

```diff
@@ line 21 @@
-ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")
+ROOT = Path(".")
```

## `duelfs/_engine/feature_selection_common.py`  (from `frozen/scripts/feature_selection_common.py`): 0 lines

## `tests/engine/test_zoo.py`  (from `frozen/paper_b_selection/competitors/test_zoo.py`): 2 lines

```diff
@@ line 10 @@
-import zoo as Z
+from duelfs._engine import zoo as Z
@@ line 147 @@
-        import wrapper as Wm
+        from duelfs._engine import wrapper as Wm
```

## `tests/engine/test_board.py`  (from `frozen/paper_b_selection/competitors/test_board.py`): 2 lines

```diff
@@ line 18 @@
-import heldback_board as B             # noqa: E402
+from duelfs._engine import heldback_board as B             # noqa: E402
@@ line 19 @@
-import run_heldback as R               # noqa: E402
+from duelfs._engine import run_heldback as R               # noqa: E402
```

## `tests/engine/test_tourney.py`  (from `frozen/paper_b_selection/tournament/test_tourney.py`): 12 lines

```diff
@@ line 10 @@
-import tourney as T
+from duelfs._engine import tourney as T
@@ line 335 @@
-        from ref_v1 import ref_select
+        from duelfs._engine.ref_v1 import ref_select
@@ line 352 @@
-        from ref_edc import ref_select_edc
+        from duelfs._engine.ref_edc import ref_select_edc
@@ line 402 @@
-        import pairstart as PS
+        from duelfs._engine import pairstart as PS
@@ line 424 @@
-        from ref_v1 import ref_select
+        from duelfs._engine.ref_v1 import ref_select
@@ line 452 @@
-        import jm
+        from duelfs._engine import jm
@@ line 473 @@
-        import hybrid
+        from duelfs._engine import hybrid
@@ line 505 @@
-        import hybrid3 as H
+        from duelfs._engine import hybrid3 as H
@@ line 506 @@
-        import pairstart as PS
+        from duelfs._engine import pairstart as PS
@@ line 555 @@
-        import duel
+        from duelfs._engine import duel
@@ line 572 @@
-        import hybrid3 as H
+        from duelfs._engine import hybrid3 as H
@@ line 573 @@
-        import pairstart as PS
+        from duelfs._engine import pairstart as PS
```

## `tests/engine/test_fsb.py`  (from `frozen/paper_b_selection/code/test_fsb.py`): 7 lines

```diff
@@ line 9 @@
-ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")
+ROOT = Path(".")
@@ line 10 @@
-sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "paper_b_selection/code"))
+pass; pass
@@ line 11 @@
-import fsb  # noqa: E402
+from duelfs._engine import fsb  # noqa: E402
@@ line 27 @@
-        import fs_benchmark as fb
+        from duelfs._engine import fs_benchmark as fb
@@ line 28 @@
-        import feature_selection_common as fsc
+        from duelfs._engine import feature_selection_common as fsc
@@ line 44 @@
-        import fs_benchmark as fb
+        from duelfs._engine import fs_benchmark as fb
@@ line 60 @@
-        import feature_selection_common as fsc
+        from duelfs._engine import feature_selection_common as fsc
```

## `tests/engine/test_engines.py`  (from `frozen/paper_b_selection/rethink/test_engines.py`): 2 lines

```diff
@@ line 10 @@
-sys.path.insert(0, str(Path(__file__).resolve().parent))
+pass
@@ line 11 @@
-import engines as E  # noqa: E402
+from duelfs._engine import engines as E  # noqa: E402
```

## `tests/engine/test_proto2.py`  (from `frozen/paper_b_selection/rethink/test_proto2.py`): 2 lines

```diff
@@ line 11 @@
-sys.path.insert(0, str(Path(__file__).resolve().parent))
+pass
@@ line 12 @@
-import run_proto2 as P2  # noqa: E402
+from duelfs._engine import run_proto2 as P2  # noqa: E402
```
