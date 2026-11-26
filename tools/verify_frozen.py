#!/usr/bin/env python3
"""Check the frozen files (frozen/) against the checksums recorded with the protocol of the held-back run.

The protocol became FINAL on 2026-11-17, before any held-back result existed. At that moment the SHA-256 of the
protocol, of the code and of the data bundles were written to heldback/FINAL_MANIFEST.sha256. This tool checks, with
nothing but those records, that the files of this repository are the ones of the run:

  1. every code file of the manifest is in frozen/ with the recorded checksum;
  2. a file changed after FINAL is accepted only if its new checksum is recorded in section 11 of the protocol (the
     change record: three files amended, two helper files added, all before any held-back result existed);
  3. the protocol itself: its sections 1 to 10 give the recorded checksum once section 11 is put back to its state at
     FINAL ("- (none)");
  4. the dataset manifest was replaced when the STex and ALOT bundles were made: its checksum is in
     heldback/FINAL_MANIFEST_ADDITIONS.sha256;
  5. the data bundles are checked when they are present in heldback/data/ (they are not part of the repository);
  6. the files that the frozen code or its tests need but that the manifest does not list (frozen/EXTRA_FILES.sha256,
     written when this repository was assembled) are unchanged, and frozen/ holds no other file;
  7. heldback/PROTOCOL.md and heldback/data/MANIFEST.json, used by the package, are copies of the frozen ones.

Usage: python tools/verify_frozen.py [-q]      (exit status 1 if anything fails)
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / "frozen"
FPB = FROZEN / "paper_b_selection"
HB = FPB / "heldback"
DATA = REPO / "heldback" / "data"
SECTION_11 = "## 11. Implementation fixes after FINAL (the rule of section 9)"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(path):
    """[(checksum, path as written)] of a sha256sum file."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            h, _, name = line.partition("  ")
            rows.append((h.strip(), name.strip()))
    return rows


def verify():
    """Returns (lines of the report, number of failures)."""
    out, fails, seen = [], 0, set()

    def say(status, name, note=""):
        nonlocal fails
        fails += status == "FAIL"
        out.append(f"  {status:8s} {name}" + (f"   ({note})" if note else ""))

    proto = (HB / "PROTOCOL.md").read_text()
    head, sep, record = proto.partition(SECTION_11)
    recorded = set(re.findall(r"\b[0-9a-f]{16}(?=…)", record))          # checksums written in the change record
    additions = dict((name, h) for h, name in manifest(HB / "FINAL_MANIFEST_ADDITIONS.sha256"))

    def bundle(h, name):
        f = DATA / Path(name).name
        if not f.exists():
            say("absent", name, "data bundle, not part of the repository")
        else:
            say("ok" if sha(f) == h else "FAIL", name, "data bundle")

    out.append("1. heldback/FINAL_MANIFEST.sha256 (written at FINAL, 2026-11-17)")
    for h, name in manifest(HB / "FINAL_MANIFEST.sha256"):
        if name.startswith("heldback/data/") and name.endswith(".npz"):
            bundle(h, name)
            continue
        f = (FPB / name).resolve()
        seen.add(f)
        if not f.exists():
            say("FAIL", name, "missing from frozen/")
        elif name == "heldback/PROTOCOL.md":
            at_final = hashlib.sha256((head + sep + "\n\n- (none)\n").encode()).hexdigest() if sep else ""
            say("ok" if at_final == h else "FAIL", name,
                "sections 1 to 10 are as at FINAL; section 11, the change record, was filled afterwards")
        elif name == "heldback/data/MANIFEST.json":
            say("ok" if sha(f) == additions.get(name) else "FAIL", name,
                "replaced when the STex and ALOT bundles were made; checksum of FINAL_MANIFEST_ADDITIONS.sha256")
        elif sha(f) == h:
            say("ok", name)
        elif sha(f)[:16] in recorded:
            say("amended", name, "changed after FINAL; its new checksum is recorded in section 11 of the protocol")
        else:
            say("FAIL", name, "differs from the manifest and from the change record")

    out.append("2. heldback/FINAL_MANIFEST_ADDITIONS.sha256 (bundles made after FINAL by the code of the manifest)")
    for name, h in additions.items():
        if name.endswith(".npz"):
            bundle(h, name)

    out.append("3. files added after FINAL (section 11 of the protocol)")
    for name in ("heldback/tools/gpu_shepherd.py", "heldback/tools/test_gpu_shepherd.py"):
        f = FPB / name
        seen.add(f.resolve())
        say("ok" if f.exists() and sha(f)[:16] in recorded else "FAIL", name, "checksum recorded in section 11")

    out.append("4. snapshot of DUEL at its freeze (frozen/duel_2026-11-16/MANIFEST.sha256, 2026-11-16)")
    for h, name in manifest(FPB / "frozen" / "duel_2026-11-16" / "MANIFEST.sha256"):
        f = FPB / name
        say("ok" if f.exists() and sha(f) == h else "FAIL", name)

    out.append("5. needed by the frozen code or its tests, not listed in the manifest (frozen/EXTRA_FILES.sha256)")
    for h, name in manifest(FROZEN / "EXTRA_FILES.sha256"):
        f = FROZEN / name
        seen.add(f.resolve())
        say("ok" if f.exists() and sha(f) == h else "FAIL", name)
    known = seen | {(HB / n).resolve() for n in ("FINAL_MANIFEST.sha256", "FINAL_MANIFEST_ADDITIONS.sha256")} \
        | {(FROZEN / n).resolve() for n in ("EXTRA_FILES.sha256", "README.md")}
    for f in sorted(p for p in FROZEN.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        if f.resolve() not in known:
            say("FAIL", str(f.relative_to(FROZEN)), "in frozen/ but in no list")

    out.append("6. copies used by the package")
    for a, b in ((REPO / "heldback" / "PROTOCOL.md", HB / "PROTOCOL.md"), (DATA / "MANIFEST.json", HB / "data" / "MANIFEST.json")):
        say("ok" if a.exists() and a.read_bytes() == b.read_bytes() else "FAIL", str(a.relative_to(REPO)),
            f"same as frozen/{b.relative_to(FROZEN)}")
    return out, fails


def main(argv):
    out, fails = verify()
    if "-q" not in argv:
        print("\n".join(out))
    n = sum(1 for line in out if line.startswith("  "))
    print(f"{n} checks, {fails} failure{'s' if fails != 1 else ''}"
          + ("" if fails else ": the frozen files are those recorded with the protocol"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
