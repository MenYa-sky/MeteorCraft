"""Complete a bytecode-free dependency installation for the local stitch worker."""
from importlib.util import cache_from_source
from pathlib import Path
import py_compile
import sys
import sysconfig


def dependencies():
    # Load only libraries needed by the worker. No models or photos are opened.
    import astroalign
    import cv2
    import imagecodecs
    import numpy
    import tifffile
    from PIL import Image, ImageCms, TiffImagePlugin
    from scipy import ndimage
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    if sys.platform == "win32":
        try:
            import onnxruntime
        except (ImportError, OSError):
            pass  # Optional for small sets.

    return {Path(name) for module in tuple(sys.modules.values())
            if isinstance(name := getattr(module, "__file__", None), str)
            and name.endswith(".py")}


def compile_dependencies(files, site, *, portable=False):
    """Use Python's normal installation layout, never the shared interpreter."""
    count = total = 0
    for source in sorted(files):
        if not source.is_relative_to(site) or source.resolve() != source:
            continue
        path = Path(cache_from_source(str(source)))
        if path.parent != source.parent / "__pycache__" or path.resolve() != path:
            raise ValueError(f"Invalid bytecode destination: {path}")
        py_compile.compile(str(source), cfile=str(path), doraise=True,
                           dfile=source.relative_to(site).as_posix() if portable else None,
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        count += 1
        total += path.stat().st_size
    return count, total


def prepare_payload():
    """Run inside the isolated Windows payload with its own interpreter."""
    runtime = Path(sys.executable).resolve().parent
    config = runtime / f"python{sys.version_info.major}{sys.version_info.minor}._pth"
    if (not config.is_file() or not sys.flags.isolated or not sys.dont_write_bytecode
            or sys.pycache_prefix or runtime != Path.cwd().resolve() / "runtime"):
        raise RuntimeError("Expected the isolated MeteorCraft payload interpreter")
    site = runtime / "Lib/site-packages"
    count, total = compile_dependencies(dependencies(), site, portable=True)
    if not count:
        raise RuntimeError("Missing stitch dependency bytecode")
    print(f"Prepared {count} portable modules ({total:,} bytes)")


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode or sys.pycache_prefix:
        raise SystemExit("Run with python -I -B scripts/prepare_stitch_runtime.py")
    prefix = Path(sys.prefix).resolve()
    site = Path(sysconfig.get_path("purelib")).resolve()
    if prefix == Path(sys.base_prefix).resolve() or not site.is_relative_to(prefix):
        raise SystemExit("Use the project's dedicated virtual environment.")
    count, total = compile_dependencies(dependencies(), site)
    print(f"Prepared {count} dependency modules ({total:,} bytes) in {site}")


if __name__ == "__main__":
    main()
