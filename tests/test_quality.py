"""Regression cases for the repository checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.quality.__main__ import ROOT, check
from scripts.quality.structure import scan


class SourceChecks(unittest.TestCase):
    def findings(self, files):
        return list(
            scan(
                {Path(p): v for p, v in files.items()},
                {"max-file-lines": 500, "review-function-lines": 100},
            )
        )

    def test_file_limit_includes_comments_and_blank_lines(self):
        src = "# note\n\n" * 250
        self.assertEqual(self.findings({"x.py": src}), [])
        issues = self.findings({"x.sh": src + "echo ok", "x.py": src + "pass"})
        self.assertEqual([(f.code, f.line) for f in issues], [("TS101", 501)] * 2)

    def test_function_and_mixin_trigger_review_only(self):
        src = (
            "class CacheMixin:\n    async def replay(self):\n" + "        pass\n" * 100
        )
        self.assertEqual(
            {(f.code, f.severity) for f in self.findings({"x.py": src})},
            {("TS201", "review"), ("TS202", "review")},
        )

    def test_cross_package_exports(self):
        files = {
            "pkg/api.py": "from .impl import Model\n",
            "pkg/impl.py": "class Model: pass\n",
            "tests/test_model.py": "from pkg.api import Model as Public\n",
        }
        self.assertEqual([f.code for f in self.findings(files)], ["TS102"])
        for export in (
            "from .impl import Model as Model\n",
            "from .impl import Model\n__all__ = ['Model']\n",
        ):
            files["pkg/api.py"] = export
            self.assertEqual(self.findings(files), [])

    def test_runtime_cycle_excludes_type_only_edges(self):
        files = {
            "pkg/a.py": "from . import b\n",
            "pkg/b.py": "import pkg.c\n",
            "pkg/c.py": "from pkg.a import function\n",
        }
        self.assertEqual([f.code for f in self.findings(files)], ["TS103"])
        files["pkg/c.py"] = (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pkg.a import function\n"
        )
        self.assertFalse(self.findings(files))

    def test_dynamic_module_name(self):
        for load in (
            "import importlib\nimportlib.import_module",
            "from importlib import import_module as load\nload",
            "__import__",
        ):
            self.assertFalse(self.findings({"p.py": load + "(name)"}))
            issues = self.findings({"p.py": load + "('json')"})
            self.assertEqual([f.code for f in issues], ["TS104"])

    def test_type_import_block(self):
        block = "if TYPE_CHECKING:\n    from example import Example\n"
        for source in ("class Model: pass\n" + block, block + "import sys\n"):
            self.assertEqual(
                [f.code for f in self.findings({"p.py": source})], ["TS105"]
            )
        self.assertFalse(
            self.findings({"p.py": "import sys\n" + block + "class Model: pass\n"})
        )

    def test_tool_checks_and_exceptions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_bytes(
                (ROOT / "pyproject.toml").read_bytes()
            )
            (root / "TokenSim").mkdir()
            path = root / "TokenSim/example.py"
            path.write_text(
                "def render():\n"
                "    # deferred optional: Rendering needs the plot extra.\n"
                "    import matplotlib  # noqa: PLC0415\n"
                "    import json  # noqa: PLC0415\n"
                "    return matplotlib, json\n"
            )
            (root / "benchmark.py").write_text("a=1\nimport sys  # noqa\n")
            count, issues = check(root)
            self.assertEqual(count, 2)
            codes = {(item.code, item.line, item.severity) for item in issues}
            self.assertIn(("PLC0415", 3, "exception"), codes)
            self.assertIn(("PLC0415", 4, "error"), codes)
            self.assertIn(("E402", 2, "error"), codes)
            self.assertIn(("F401", 2, "error"), codes)
            self.assertIn(("BLACK", 1, "error"), codes)
