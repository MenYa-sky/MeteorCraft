"""en.json must cover every tr("…") key, keep its placeholders, and hold no dead entries."""
import ast
import json
import string
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((ROOT / "meteor_align/locales/en.json").read_text("utf-8"))


def literals():
    """Every Chinese-bearing string literal in the app: data values shown through tr(variable)."""
    out = set()
    for folder in ("src", "meteor_align"):
        for path in (ROOT / folder).rglob("*.py"):
            if "vendor" not in path.parts:
                out |= {n.value for n in ast.walk(ast.parse(path.read_text("utf-8-sig")))
                        if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return out


def used_keys():
    keys = set()
    for folder in ("src", "meteor_align"):
        for path in (ROOT / folder).rglob("*.py"):
            if "vendor" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text("utf-8-sig"))):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "tr"
                        and node.args and isinstance(node.args[0], ast.Constant)):
                    keys.add(node.args[0].value)
    return keys


def fields(text):
    return sorted((name, spec) for _, name, spec, _ in string.Formatter().parse(text) if name is not None)


class CatalogTests(unittest.TestCase):
    def test_every_used_key_is_translated(self):
        self.assertEqual(sorted(used_keys() - CATALOG.keys()), [])

    def test_no_dead_entries(self):
        self.assertEqual(sorted(CATALOG.keys() - used_keys() - literals()), [])

    def test_placeholders_match(self):
        bad = [k for k, v in CATALOG.items() if fields(k) != fields(v)]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
