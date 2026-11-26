#!/usr/bin/env python3
"""Derive the importable engine (duelfs/_engine) and its tests (tests/engine) from the frozen files (frozen/).

The frozen files are the exact code of the held-back run; their checksums are in the protocol (see frozen/README.md).
They cannot be used as a package as they are: they import each other by bare module names after editing sys.path,
and a few lines hold paths of the authors' machine. This tool rewrites those lines and nothing else:

  1. an import of another engine module becomes a relative import (engine) or an import from duelfs._engine (tests);
  2. a `sys.path.insert(...)` statement becomes `pass`;
  3. the lines listed in SPECIFIC below (machine paths, the folder of the held-back run, the way the runner starts
     its child process, two docstring lines) are replaced.

No line is added or removed, so every line number is the same as in the frozen file, and the numerical code is
untouched. docs/ENGINE_DIFF.md lists every changed line.

Usage:
  python tools/derive_engine.py            write duelfs/_engine, tests/engine and docs/ENGINE_DIFF.md
  python tools/derive_engine.py --check    exit with status 1 if a derived file on disk is not what this tool gives
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / "frozen"
PKG = "duelfs"
ENGINE = REPO / PKG / "_engine"
TESTS = REPO / "tests" / "engine"
PB = "paper_b_selection"

# engine module -> frozen file
ENGINE_FILES = {
    # DUEL and the engine it runs on
    "duel": f"{PB}/tournament/duel.py",
    "tourney": f"{PB}/tournament/tourney.py",
    "pairstart": f"{PB}/tournament/pairstart.py",
    "stopping": f"{PB}/tournament/stopping.py",
    "jm": f"{PB}/tournament/jm.py",
    "ref_v1": f"{PB}/tournament/ref_v1.py",
    "ref_edc": f"{PB}/tournament/ref_edc.py",
    "hybrid": f"{PB}/tournament/hybrid.py",
    "hybrid3": f"{PB}/tournament/hybrid3.py",
    "data": f"{PB}/rethink/data.py",
    "engines": f"{PB}/rethink/engines.py",
    "l1_readout": f"{PB}/rethink/l1_readout.py",
    "run_proto": f"{PB}/rethink/run_proto.py",
    "run_proto2": f"{PB}/rethink/run_proto2.py",
    "run_rethink": f"{PB}/rethink/run_rethink.py",
    # the competitors, the wrapper, the common protocol, the held-back runner and its tables
    "zoo": f"{PB}/competitors/zoo.py",
    "wrapper": f"{PB}/competitors/wrapper.py",
    "harness": f"{PB}/competitors/harness.py",
    "run_heldback": f"{PB}/competitors/run_heldback.py",
    "heldback_board": f"{PB}/competitors/heldback_board.py",
    # selectors reused from the authors' earlier code
    "fsb": f"{PB}/code/fsb.py",
    "fs_benchmark": "scripts/fs_benchmark.py",
    "run_csfs_original": "scripts/run_csfs_original.py",
    "run_robust_csfs": "scripts/run_robust_csfs.py",
    "evaluate_trace_test_curves": "scripts/evaluate_trace_test_curves.py",
    "feature_selection_common": "scripts/feature_selection_common.py",
}
TEST_FILES = {
    "test_zoo": f"{PB}/competitors/test_zoo.py",
    "test_board": f"{PB}/competitors/test_board.py",
    "test_tourney": f"{PB}/tournament/test_tourney.py",
    "test_fsb": f"{PB}/code/test_fsb.py",
    "test_engines": f"{PB}/rethink/test_engines.py",
    "test_proto2": f"{PB}/rethink/test_proto2.py",
}
MACHINE_ROOT = 'ROOT = Path("/home-local/malimoussa/Code/LBP storm idea")'

# frozen file -> {exact line: its replacement}; every line must occur exactly once in its file
SPECIFIC = {
    f"{PB}/rethink/data.py": {
        # the development data are not in this repository: their folder is given by an environment variable
        MACHINE_ROOT: 'ROOT = Path(__import__("os").environ.get("DUELFS_DEV_ROOT", "DUELFS_DEV_ROOT-is-not-set"))',
    },
    "scripts/fs_benchmark.py": {MACHINE_ROOT: 'ROOT = Path(".")'},
    "scripts/evaluate_trace_test_curves.py": {MACHINE_ROOT: 'ROOT = Path(".")'},
    f"{PB}/code/test_fsb.py": {MACHINE_ROOT: 'ROOT = Path(".")'},
    f"{PB}/tournament/tourney.py": {
        # stored development results live with the development data, not inside the package
        'OUT = HERE / "out"': 'OUT = DATA.PB / "tournament" / "out"',
    },
    f"{PB}/tournament/hybrid3.py": {
        # two docstring lines that named a person of the project by a role ("the user"); the wording is made neutral
        '"""Decision 3 of memo 20 (the user\'s go, 2026-11-16): let the classifier choose among DUEL\'s candidates.':
            '"""Decision 3 of memo 20 (2026-11-16): let the classifier choose among DUEL\'s candidates.',
        "  wpool    the user's proposal: a forward wrapper (the same classifier) restricted to DUEL's 120-feature list.":
            "  wpool    a forward wrapper (the same classifier) restricted to DUEL's 120-feature list.",
    },
    f"{PB}/rethink/run_rethink.py": {
        'OUT = HERE / "out"': 'OUT = DATA.PB / "rethink" / "out"',
        '    for f in (HERE / "engines.py", HERE / "data.py", HERE / "run_rethink.py", HERE.parent / "code/fsb.py"):':
            '    for f in (HERE / "engines.py", HERE / "data.py", HERE / "run_rethink.py", HERE / "fsb.py"):',
    },
    f"{PB}/competitors/run_heldback.py": {
        # the folder of the held-back run: heldback/ at the root of the repository, or $DUELFS_HELDBACK
        'HB = HERE.parent / "heldback"':
            'HB = Path(os.environ.get("DUELFS_HELDBACK", HERE.parent.parent / "heldback"))',
        # the child process is started as a module of the package
        '    cmd = cmd or [sys.executable, "-B", str(Path(__file__).resolve()), "--child"]':
            f'    cmd = cmd or [sys.executable, "-B", "-m", "{PKG}._engine.run_heldback", "--child"]',
    },
    f"{PB}/competitors/heldback_board.py": {
        'HB = Path(__file__).resolve().parent.parent / "heldback"':
            'HB = Path(os.environ.get("DUELFS_HELDBACK", Path(__file__).resolve().parent.parent.parent / "heldback"))',
    },
}

LOCAL = set(ENGINE_FILES)
IMPORT_AS = re.compile(r"^(\s*)import (\w+) as (\w+)(.*)$")
IMPORT = re.compile(r"^(\s*)import (\w+)(\s*(?:#.*)?)$")
FROM = re.compile(r"^(\s*)from (\w+) import (.*)$")
SYS_PATH = "sys.path.insert("


def _strip_sys_path(line):
    """Replace every `sys.path.insert(...)` call of the line by `pass` (parentheses are matched)."""
    while SYS_PATH in line:
        a = line.index(SYS_PATH)
        depth, b = 0, a + len(SYS_PATH) - 1
        while True:
            depth += {"(": 1, ")": -1}.get(line[b], 0)
            b += 1
            if depth == 0:
                break
        line = line[:a] + "pass" + line[b:]
    return line


def _imports(line, for_tests):
    m = IMPORT_AS.match(line)
    if m and m.group(2) in LOCAL:
        ind, mod, alias, rest = m.groups()
        return f"{ind}from {PKG + '._engine' if for_tests else '.'} import {mod} as {alias}{rest}"
    m = IMPORT.match(line)
    if m and m.group(2) in LOCAL:
        ind, mod, rest = m.groups()
        return f"{ind}from {PKG + '._engine' if for_tests else '.'} import {mod}{rest}"
    m = FROM.match(line)
    if m and m.group(2) in LOCAL:
        ind, mod, rest = m.groups()
        return f"{ind}from {PKG + '._engine.' if for_tests else '.'}{mod} import {rest}"
    return line


def derive(frozen_rel, for_tests=False):
    """The derived text of one frozen file and the list of its changed lines (number, old, new)."""
    text = (FROZEN / frozen_rel).read_text()
    specific = dict(SPECIFIC.get(frozen_rel, {}))
    lines, changes = text.split("\n"), []
    for old in specific:
        if lines.count(old) != 1:
            raise SystemExit(f"{frozen_rel}: expected exactly one line {old!r}, found {lines.count(old)}")
    out = []
    for i, line in enumerate(lines, 1):
        new = specific[line] if line in specific else _imports(_strip_sys_path(line), for_tests)
        if new != line:
            changes.append((i, line, new))
        out.append(new)
    assert len(out) == len(lines)
    return "\n".join(out), changes


ENGINE_INIT = '''"""The engine: the code of the held-back run, derived from frozen/ by tools/derive_engine.py.

Do not edit these files by hand: change the tool and run it again. Only import lines and paths differ from the frozen
files (docs/ENGINE_DIFF.md lists every changed line); docs/ENGINE_MAP.md says what each module does. The public
interface of the package is duelfs (duelfs/api.py); nothing here is a stable interface.
"""
'''
TESTS_INIT = '"""Tests of the engine, derived from the frozen test files by tools/derive_engine.py (do not edit)."""\n'


def plan():
    """Every derived file: (path on disk, text, frozen source or None, changed lines)."""
    files = [(ENGINE / "__init__.py", ENGINE_INIT, None, []), (TESTS / "__init__.py", TESTS_INIT, None, [])]
    for mod, src in ENGINE_FILES.items():
        text, ch = derive(src)
        files.append((ENGINE / f"{mod}.py", text, src, ch))
    for mod, src in TEST_FILES.items():
        text, ch = derive(src, for_tests=True)
        files.append((TESTS / f"{mod}.py", text, src, ch))
    return files


def diff_doc(files):
    n_lines = sum(len(ch) for _, _, _, ch in files)
    n_files = sum(1 for _, _, src, _ in files if src)
    L = ["# Every line that differs between the frozen files and the derived files", "",
         "Written by `tools/derive_engine.py`; do not edit. The frozen files (`frozen/`) are the exact code of the",
         "held-back run. The derived files (`duelfs/_engine/`, `tests/engine/`) are what the package runs. Line numbers",
         "are the same on both sides: no line is added or removed.", "",
         f"**{n_lines} changed lines in {n_files} files.** They are of three kinds: imports of other engine modules,",
         "`sys.path` edits (now `pass`), and the lines listed in `SPECIFIC` in the tool (paths, the child process of the",
         "runner, two docstring lines).", ""]
    for path, _, src, ch in files:
        if not src:
            continue
        L.append(f"## `{path.relative_to(REPO)}`  (from `frozen/{src}`): {len(ch)} line{'s' if len(ch) != 1 else ''}")
        L.append("")
        if ch:
            L.append("```diff")
            for i, old, new in ch:
                L += [f"@@ line {i} @@", f"-{old}", f"+{new}"]
            L.append("```")
            L.append("")
    return "\n".join(L)


def main(argv):
    files = plan()
    doc = REPO / "docs" / "ENGINE_DIFF.md"
    targets = [(p, t) for p, t, _, _ in files] + [(doc, diff_doc(files))]
    if "--check" in argv:
        bad = [str(p.relative_to(REPO)) for p, t in targets if not p.exists() or p.read_text() != t]
        known = {p for p, _ in targets}
        stray = [str(p.relative_to(REPO)) for d in (ENGINE, TESTS) for p in d.glob("*.py") if p not in known]
        if bad or stray:
            print("not derived from frozen/:", ", ".join(bad + stray))
            return 1
        print(f"{len(targets)} derived files are exactly what tools/derive_engine.py gives")
        return 0
    for p, t in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
    print(f"wrote {len(files) - 2} modules ({sum(len(ch) for _, _, _, ch in files)} changed lines) and {doc.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
