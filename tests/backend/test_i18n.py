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

    def test_catalog_shipped_is_valid_json(self):
        data = json.loads((i18n._DIR / "en.json").read_text("utf-8"))
        self.assertIsInstance(data, dict)


if __name__ == "__main__":
    unittest.main()
