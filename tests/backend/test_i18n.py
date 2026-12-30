import json
import os
import tempfile
import unittest
from pathlib import Path

from meteor_align import i18n


class I18nTests(unittest.TestCase):
    def setUp(self):
        self.old = os.environ.get("METEOR_LANG")
        i18n._catalogs.clear()

    def tearDown(self):
        if self.old is None:
            os.environ.pop("METEOR_LANG", None)
        else:
            os.environ["METEOR_LANG"] = self.old
        i18n._catalogs.clear()

    def test_fallback_and_translation(self):
        i18n._catalogs["en"] = {"保存": "Save", "共{n}张": "{n} frames"}
        os.environ["METEOR_LANG"] = "en"
        self.assertEqual(i18n.tr("保存"), "Save")
        self.assertEqual(i18n.tr("共{n}张", n=3), "3 frames")
        self.assertEqual(i18n.tr("未收录"), "未收录")  # missing key keeps Chinese
        os.environ["METEOR_LANG"] = "zh"
        self.assertEqual(i18n.tr("共{n}张", n=3), "共3张")
        os.environ["METEOR_LANG"] = "bogus"
        self.assertEqual(i18n.language(), "zh")

    def test_saved_language_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(i18n.saved_language(folder))
            i18n.save_language(folder, "en")
            self.assertEqual(i18n.saved_language(folder), "en")
            (Path(folder) / "language.txt").write_text("xx")
            self.assertIsNone(i18n.saved_language(folder))
            with self.assertRaises(ValueError):
                i18n.save_language(folder, "xx")

    def test_save_language_creates_the_settings_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder) / "Data" / "settings"  # fresh profile: nothing exists yet
            i18n.save_language(home, "en")
            self.assertEqual(i18n.saved_language(home), "en")

    def test_catalog_shipped_is_valid_json(self):
        data = json.loads((i18n._DIR / "en.json").read_text("utf-8"))
        self.assertIsInstance(data, dict)


class CoupledMessageTests(unittest.TestCase):
    """Code that matches backend message text must still match once the messages are English."""

    def test_progress_prefix_table_matches_english_messages(self):
        import ast
        import json
        import re
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        catalog = json.loads((root / "meteor_align/locales/en.json").read_text("utf-8"))
        table = re.search(r"_PREVIEW_STAGES = \((.*?)\n\)", (root / "src/meteorcraft_ui/stitching.py").read_text("utf-8"), re.S)
        prefixes = [row[0] for row in ast.literal_eval("(" + table[1] + ")")]
        for prefix in prefixes:
            self.assertIn(prefix, catalog, prefix)
            for key, english in catalog.items():
                if key.startswith(prefix):
                    self.assertTrue(english.startswith(catalog[prefix]), (key, english))

    def test_solver_failure_markers_survive_translation(self):
        import json
        from pathlib import Path
        from meteor_align.batch_solver import EDGE_MARKERS, PRECISION_MARKERS
        catalog = json.loads((Path(__file__).resolve().parents[2] / "meteor_align/locales/en.json").read_text("utf-8"))
        for zh, en in (PRECISION_MARKERS, EDGE_MARKERS):
            keys = [k for k in catalog if k.startswith(zh)]
            self.assertTrue(keys, zh)
            for key in keys:
                self.assertTrue(catalog[key].startswith(en), (key, catalog[key]))


class StandaloneScriptTests(unittest.TestCase):
    def test_scripts_import_without_the_app_on_the_path(self):
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[2]
        for name in ("meteorcraft_export_job", "prepare_resources", "update_readme_downloads"):
            with self.subTest(name):
                code = "import runpy, sys; runpy.run_path(sys.argv[1], run_name='imported')"
                run = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(root / "scripts" / (name + ".py"))],
                                     capture_output=True, text=True, timeout=120)
                self.assertEqual(run.returncode, 0, run.stderr)


class StoredStatusTests(unittest.TestCase):
    def test_project_statuses_are_stored_untranslated(self):
        """status / local_status are saved in the project: store the Chinese key, call tr() when showing it."""
        import ast
        root = Path(__file__).resolve().parents[2]
        bad = []
        for folder in ("src/meteorcraft_ui/application", "meteor_align"):
            for path in (root / folder).rglob("*.py"):
                if "vendor" in path.parts:
                    continue
                for node in ast.walk(ast.parse(path.read_text("utf-8-sig"))):
                    pairs = []
                    if isinstance(node, ast.Call):
                        pairs = [(k.arg, k.value) for k in node.keywords]
                    elif isinstance(node, ast.Dict):
                        pairs = [(getattr(k, "value", None), v) for k, v in zip(node.keys, node.values)]
                    elif isinstance(node, ast.Assign):
                        pairs = [(getattr(t.slice, "value", None), node.value)
                                 for t in node.targets if isinstance(t, ast.Subscript)]
                    for key, value in pairs:
                        if key in ("status", "local_status") and any(
                                isinstance(n, ast.Call) and getattr(n.func, "id", "") == "tr" for n in ast.walk(value)):
                            bad.append(f"{path.relative_to(root)}:{value.lineno}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
