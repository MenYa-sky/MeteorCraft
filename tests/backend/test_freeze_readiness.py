import importlib.util
import marshal
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from meteor_align import native29
from meteor_align.desktop_stitch import _decoded_source_bytes, export_requirements
from meteor_align.project import signature
from scripts.prepare_stitch_runtime import compile_dependencies


class ReleaseTests(unittest.TestCase):
    def test_spill_independent_of_output_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.tif" for i in range(3)]
            for path, dtype, compression in zip(paths, ("u1", "u2", "u2"), (None, None, "deflate")):
                tifffile.imwrite(path, np.zeros((100, 100, 3), dtype), photometric="rgb", compression=compression)
            stamps = list(map(signature, paths))
            self.assertEqual([_decoded_source_bytes(tuple(s)) for s in stamps], [60000, 0, 60000])
            model = dict(args=[paths, np.stack([np.eye(3)] * 3), 20., 0., 0., "equi", 32, 16, 360.],
                         mc=np.zeros((16, 32), np.int32), masks=np.ones((3, 16, 32), bool),
                         zones=None, verified22=True)
            data = native29.encode(model, stamps, b"preview")
            for width in (100, 1600, 40000):
                work, _ = export_requirements(data, (40000, 20000), {"width": width})
                self.assertEqual(work, 16000000 + 120000 + 10 * width * (width // 2))

    def test_portable_checked_bytecode(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory).resolve() / "site"
            site.mkdir()
            source = site / "worker.py"
            source.write_text("answer = 42\n")
            outside = site.parent / "private.py"
            outside.write_text("pass\n")
            count, _ = compile_dependencies([source, outside], site, portable=True)
            self.assertEqual(count, 1)
            data = Path(importlib.util.cache_from_source(str(source))).read_bytes()
            self.assertEqual(int.from_bytes(data[4:8], "little"), 3)
            self.assertEqual(data[8:16], importlib.util.source_hash(source.read_bytes()))
            self.assertEqual(marshal.loads(data[16:]).co_filename, "worker.py")


if __name__ == "__main__":
    unittest.main()
