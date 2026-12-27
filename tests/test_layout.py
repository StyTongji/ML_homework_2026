"""Check package boundaries and the commands listed in the run guides."""
import ast
import importlib
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class LayoutTests(unittest.TestCase):
    def test_shared_code_is_independent(self):
        for path in (ROOT / "tutor").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    self.assertNotEqual(module.split(".")[0], "experiments", path)

    def test_documented_commands(self):
        docs = [ROOT / "README.md", ROOT / "experiments/README.md"]
        docs.extend((ROOT / "docs").glob("*/README.md"))
        names = set()
        for doc in docs:
            names.update(re.findall(r"python3? -m ((?:experiments|tutor)\.[\w.]+)", doc.read_text()))
        for package in ("tutor", "experiments"):
            for path in (ROOT / package).rglob("*.py"):
                if "__main__" in path.read_text():
                    module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
                    self.assertIn(module, names, f"Missing command for {path}")
        for name in sorted(names):
            with self.subTest(module=name):
                path = ROOT.joinpath(*name.split(".")).with_suffix(".py")
                self.assertIn("__main__", path.read_text())
                importlib.import_module(name)
