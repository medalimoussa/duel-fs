"""The documentation agrees with the code: the names and the counts it quotes are checked here."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import duelfs

REPO = Path(__file__).resolve().parents[1]


class TestDocs(unittest.TestCase):
    def test_readme_lists_every_selector(self):
        readme = (REPO / "README.md").read_text()
        for name in duelfs.METHODS:
            self.assertIn(f"`{name}`", readme, name)

    def test_quoted_number_of_changed_lines(self):
        n = int(re.search(r"\*\*(\d+) changed lines", (REPO / "docs" / "ENGINE_DIFF.md").read_text()).group(1))
        for doc in ("README.md", "docs/ENGINE_MAP.md"):
            quoted = re.search(r"(\d+) lines\s+(?:in\s+all|that)", (REPO / doc).read_text())
            self.assertIsNotNone(quoted, doc)
            self.assertEqual(int(quoted.group(1)), n, doc)

    def test_engine_map_names_every_module(self):
        text = (REPO / "docs" / "ENGINE_MAP.md").read_text()
        for p in (REPO / "duelfs" / "_engine").glob("*.py"):
            if p.name != "__init__.py":
                self.assertIn(f"`{p.name}`", text, p.name)

    def test_versions_agree(self):
        version = re.search(r'^version = "([^"]+)"', (REPO / "pyproject.toml").read_text(), re.M).group(1)
        self.assertEqual(version, duelfs.__version__)


if __name__ == "__main__":
    unittest.main()
