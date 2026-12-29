"""Source setup must never replace dependencies or execute stale bytecode."""
from pathlib import Path
import os
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SETUP = Path(__file__).resolve().parents[2] / "scripts/prepare_stitch_runtime.py"
compile_dependencies = runpy.run_path(str(SETUP))["compile_dependencies"]


class StitchRuntimeTests(unittest.TestCase):
    def test_only_virtual_environment_dependencies_are_compiled_and_edits_take_effect(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            target = root / "site-packages"
            target.mkdir()
            shared = root / "shared_example.py"
            shared.write_text("value = 0\n", encoding="utf8")
            source = target / "stitch_example.py"
            source.write_text("value = 12\n", encoding="utf8")
            before = source.stat()
            count, size = compile_dependencies([shared, source], target)
            self.assertEqual(count, 1)
            self.assertFalse((root / "__pycache__").exists())
            cached, = target.rglob("stitch_example.*.pyc")
            data = cached.read_bytes()
            self.assertEqual(len(data), size)
            self.assertEqual(int.from_bytes(data[4:8], "little"), 3)  # checked hash

            def load_value():
                code = (f"import sys; sys.path.insert(0, {str(target)!r}); "
                        "import stitch_example; print(stitch_example.value)")
                return subprocess.check_output(
                    [sys.executable, "-I", "-B", "-c", code],
                    text=True,
                ).strip()

            self.assertEqual(load_value(), "12")
            source.write_text("value = 13\n", encoding="utf8")
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(load_value(), "13")
            self.assertEqual(cached.read_bytes(), data)

    def test_shared_interpreter_is_refused_before_importing_libraries(self):
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c",
             f"import runpy, sys; sys.prefix = sys.base_prefix; runpy.run_path({str(SETUP)!r})['main']()"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dedicated virtual environment", result.stderr)
