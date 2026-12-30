"""Freeze reviewed working files and verified Windows dependencies into a new directory."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


REPO = Path(__file__).resolve().parents[2]
RECIPE = Path(__file__).resolve().parent
SOURCE = RECIPE.parent / "payload" if RECIPE.name == "recipe" else REPO
VERSION = re.search(r'^__version__ = "([0-9]+\.[0-9]+\.[0-9]+)"$',
                    (SOURCE / "src/meteorcraft_ui/__init__.py").read_text("utf8"), re.M)[1]
RUNTIME_VERSION = (3, 12, 13)
RUNTIME_BUILD = "20260325"
PYTHON_DLL = f"python{sys.version_info.major}{sys.version_info.minor}"
HUGIN_SHA = "045e304ad231cd6db6836f4395940ca65ab67f0d5d9d6bbee936ff0782a611f6"


def assembly_file_version(version: str) -> str:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", version):
        raise ValueError(f"Expected 2–4 numeric version components: {version!r}")
    parts = [int(part) for part in version.split(".")]
    if any(part > 65534 for part in parts):
        raise ValueError(f"Assembly version components must be at most 65534: {version!r}")
    parts.extend([0] * (4 - len(parts)))
    return ".".join(map(str, parts))


def write_launcher_assembly_info(recipe: Path, version: str) -> Path:
    file_version = assembly_file_version(version)
    source = recipe / "LauncherAssemblyInfo.cs"
    source.write_text(
        "using System.Reflection;\n\n"
        '[assembly: AssemblyTitle("MeteorCraft")]\n'
        '[assembly: AssemblyProduct("MeteorCraft")]\n'
        f'[assembly: AssemblyVersion("{file_version}")]\n'
        f'[assembly: AssemblyFileVersion("{file_version}")]\n'
        f'[assembly: AssemblyInformationalVersion("{version}")]\n',
        encoding="ascii",
    )
    return source


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def distribution_closure():
    pending = ["numpy", "scipy", "opencv-python-headless", "PyQt6", "Pillow", "tifffile",
               "imagecodecs", "sep", "astroalign", "onnxruntime-directml", "rawpy"]
    found = {}
    lock = (REPO / "requirements-lock.txt").read_text("utf8").splitlines()
    locked = {canonicalize_name(r.name): r for line in lock if line.strip() and not line.startswith("#")
              for r in [Requirement(line)]}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in found:
            continue
        dist = metadata.distribution(name)
        if dist.version not in locked[name].specifier:
            raise ValueError(f"Unlocked dependency: {name} {dist.version}")
        found[name] = dist
        for spec in dist.requires or ():
            dependency = Requirement(spec)
            if not dependency.marker or dependency.marker.evaluate({"extra": ""}):
                pending.append(dependency.name)
    return found


def wanted_dependency(path):
    parts = path.parts
    # Imported by numpy.testing during ordinary SciPy spatial initialization.
    if parts == ("numpy", "_core", "tests", "_natype.py"):
        return True
    if {"..", "__pycache__", "tests", "test", "benchmarks", ".pytest_cache"} & set(parts):
        return False
    if path.suffix in {".pyc", ".pyo", ".pdb"} or path.name in {"RECORD", "direct_url.json"}:
        return False
    if parts[:2] == ("skimage", "data") and path.suffix not in {".py", ".pyi"}:
        return False
    if parts[0] == "onnxruntime" and len(parts) > 1 and parts[1] in {"datasets", "transformers", "quantization", "tools"}:
        return False
    if parts[0] == "PyQt6":
        if len(parts) == 2:
            return path.name in {"__init__.py", "sip" + sysconfig.get_config_var("EXT_SUFFIX"), "sip.pyd",
                                 "QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd", "QtSvg.pyd"}
        if parts[1:3] == ("Qt6", "bin"):
            return path.name in {"Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll", "Qt6Svg.dll",
                                 "Qt6Network.dll", "d3dcompiler_47.dll",
                                 "opengl32sw.dll"}
        return parts[1:3] == ("Qt6", "plugins") and parts[3] in {"imageformats", "iconengines", "platforms", "styles"}
    return True


def render_windows_icon(svg, ico):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PIL import Image
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QGuiApplication, QImage, QPainter
    from PyQt6.QtSvg import QSvgRenderer

    qt = QGuiApplication([])
    renderer = QSvgRenderer(str(svg))
    if not renderer.isValid():
        raise ValueError(f"Could not render SVG icon: {svg}")

    sizes = [(side, side) for side in (16, 24, 32, 48, 64, 128, 256)]
    frames = []
    for width, height in sizes:
        image = QImage(width * 4, height * 4, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            renderer.render(painter)
        finally:
            painter.end()
        pixels = image.constBits().asstring(image.sizeInBytes())
        frame = Image.frombytes("RGBA", (image.width(), image.height()), pixels)
        frames.append(frame.resize((width, height), Image.Resampling.LANCZOS))

    frames[-1].save(ico, format="ICO", sizes=sizes, append_images=frames[:-1])
    if not ico.stat().st_size:
        raise ValueError(f"Empty Windows icon: {ico}")


def application_files(root):
    """Collect desktop sources and only the reviewed native Windows libraries."""
    for pkg in ("meteor_align", "src/meteorcraft_ui"):
        for source in (root / pkg).rglob("*"):
            if source.is_file() and source.suffix in {".py", ".svg"}:
                yield source
    engine = root / "meteor_align/sky_engine"
    manifest = engine / "windows-x64.json"
    libraries = json.loads(manifest.read_text("utf8"))
    if not libraries or not isinstance(libraries, dict):
        raise ValueError("Missing native stitch library inventory")
    yield manifest
    for name, expected in libraries.items():
        source = engine / name
        if (not re.fullmatch(r"mc_[a-z0-9_]+\.dll", name)
                or not source.resolve().is_relative_to(root.resolve())
                or source.is_symlink() or not source.is_file() or digest(source) != expected):
            raise ValueError(f"Missing or modified native stitch library: {name}")
        yield source


def freeze(destination):
    destination.mkdir(parents=True, exist_ok=False)
    app = destination / "payload"
    def copy(source, target):
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Invalid release input: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != digest(source):
                raise ValueError(f"Conflicting release inputs for {target}")
        else:
            shutil.copyfile(source, target)

    for name in ("launch.py", "THIRD_PARTY_NOTICES.md"):
        copy(REPO / name, app / name)
    for name in ("pyproject.toml", "requirements-lock.txt"):
        copy(REPO / name, destination / "recipe" / name)
    for name in ("freeze.py", "make_msi.py", "make_setup.py", "Launcher.cs", "Setup.cs", "README.md"):
        copy(RECIPE / name, destination / "recipe" / name)
    assembly_info = write_launcher_assembly_info(destination / "recipe", VERSION)
    prepare = destination / "recipe/prepare_stitch_runtime.py"
    copy(REPO / "scripts/prepare_stitch_runtime.py", prepare)
    for source in application_files(REPO):
        copy(source, app / source.relative_to(REPO))
    for name in ("assist_local_intake", "check_meteor_coverage", "meteorcraft_meteor_job", "meteorcraft_export_job"):
        copy(REPO / "scripts" / (name + ".py"), app / "scripts" / (name + ".py"))
    for source in (REPO / "licenses").glob("*.txt"):
        copy(source, app / "licenses" / source.name)
    sources = REPO / "docs/development/第三方来源与资源清单.md"
    copy(sources, app / "licenses/component-sources.md")
    resources = json.loads(sources.read_text("utf8").split("<!-- RESOURCE_MANIFEST -->")[1].split("```json")[1].split("```")[0])
    for item in resources:
        source = REPO / item["path"]
        if not source.resolve().is_relative_to(REPO / "resources") or digest(source) != item["sha256"]:
            raise ValueError(f"Invalid resource: {source}")
        copy(source, app / item["path"])

    base = Path(sys.base_prefix)
    if (sys.implementation.name != "cpython" or sysconfig.get_platform() != "win-amd64"
            or sys.version_info[:3] != RUNTIME_VERSION or not (base / "BUILD").is_file()
            or (base / "BUILD").read_text().strip() != RUNTIME_BUILD):
        version = ".".join(map(str, RUNTIME_VERSION))
        raise ValueError(f"Expected the project CPython {version} x64 runtime (Astral {RUNTIME_BUILD})")
    runtime = app / "runtime"
    for name in ("python.exe", "pythonw.exe", "python3.dll", f"{PYTHON_DLL}.dll", "LICENSE.txt", "BUILD"):
        copy(base / name, runtime / name)
    for folder in ("Lib", "DLLs"):
        for source in (base / folder).rglob("*"):
            parts = source.relative_to(base).parts
            if not source.is_file() or set(parts) & {"site-packages", "__pycache__", "test", "tests", "idlelib", "ensurepip", "tkinter"}:
                continue
            if source.suffix in {".pyc", ".pyo", ".pdb"} or source.name.startswith(("_test","_tkinter","tcl86","tk86")):
                continue
            copy(source, runtime.joinpath(*parts))
    (runtime / f"{PYTHON_DLL}._pth").write_text("Lib\nDLLs\n.\nLib/site-packages\n..\n../src\n", "ascii")
    deps = distribution_closure()
    for name, dist in deps.items():
        for relative in dist.files or ():
            rel = Path(relative)
            if rel.is_absolute() or not wanted_dependency(rel):
                continue
            source = Path(dist.locate_file(relative))
            # Codec extensions are loaded on demand. A partial wheel can pass UI startup.
            if name == "imagecodecs" or source.is_file():
                copy(source, runtime / "Lib/site-packages" / rel)

    upstream = REPO / ".cache/hugin-baseline/hugin.msi"
    if digest(upstream) != HUGIN_SHA:
        raise ValueError("Unexpected upstream Hugin MSI")
    proof = REPO / ".cache/release-1.0-hugin-proof"
    hugin = REPO / ".local/project-dependencies/hugin-2026"
    def copy_vendor(source, dest):
        if digest(source) != digest(proof / source.relative_to(hugin)):
            raise ValueError(f"Hugin file differs from upstream: {source.name}")
        copy(source, dest)
    tools = set("autooptimiser checkpto cpclean cpfind enblend hugin_executor linefind nona pano_modify pano_trafo pto_gen celeste_standalone icpfind vig_optimize".split())
    for source in (hugin / "Hugin").rglob("*"):
        rel = source.relative_to(hugin / "Hugin")
        if not source.is_file():
            continue
        if ((len(rel.parts) == 2 and rel.parts[0] == "bin" and (source.suffix == ".dll" or source.stem in tools))
                or rel.parts[:3] == ("share","hugin","data") or rel.parts[:1] == ("doc",) and len(rel.parts)<=3):
            copy_vendor(source, app / hugin.relative_to(REPO) / "Hugin" / rel)
    for source in (hugin / "System64").glob("*.dll"):
        copy_vendor(source, app / hugin.relative_to(REPO) / "Hugin/bin" / source.name)
        copy_vendor(source, runtime / source.name)
    ico = destination / "recipe/MeteorCraft.ico"
    render_windows_icon(app / "src/meteorcraft_ui/assets/meteorcraft-icon.svg", ico)
    csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(csc), "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/reference:System.Windows.Forms.dll",
                    "/win32icon:" + str(ico), "/out:" + str(app / "MeteorCraft.exe"),
                    str(destination / "recipe/Launcher.cs"), str(assembly_info)], check=True)
    # Compile only verified dependencies. Never ship the development machine's caches.
    subprocess.run([str(runtime / "python.exe"), "-I", "-B", "-c",
                    "import runpy,sys; runpy.run_path(sys.argv[1])['prepare_payload']()", str(prepare.resolve())],
                   cwd=app, check=True)
    subprocess.run([str(runtime / "python.exe"), "-I", "-B", "-c",
                    "from meteorcraft_ui.app import ProjectController; import meteor_align.project, "
                    "meteor_align.desktop_stitch, meteor_align.auto_target_sky, meteor_align.stitch_meteor, "
                    "meteor_align.ha_panorama, meteor_align.ha_recipe, meteor_align.ha_adoption, "
                    "meteorcraft_ui.application.edit_history, rawpy; "
                    "from meteor_align.sky_engine import main6, render10, job13, read6; "
                    "job13.install_reader(read6)"],
                   cwd=app, check=True)
    subprocess.run([str(runtime / "python.exe"), "-I", "-B", "-c",
                    "import imagecodecs as codecs\n"
                    "assert codecs.cms_profile('srgb')\n"
                    "assert codecs.lzw_decode(codecs.lzw_encode(b'MeteorCraft')) == b'MeteorCraft'"],
                   cwd=app, check=True)
    manifest = {"version": VERSION, "python": sys.version.split()[0], "python_build": RUNTIME_BUILD,
                "base_commit": subprocess.check_output(["git","rev-parse","HEAD"], cwd=REPO,text=True).strip(),
                "wheels": {name: dist.version for name,dist in sorted(deps.items())}, "hugin_msi_sha256": HUGIN_SHA,
                "files": {p.relative_to(destination).as_posix(): digest(p) for p in sorted(destination.rglob("*")) if p.is_file()}}
    manifest_file = destination / "manifest.json"
    manifest_file.write_text(json.dumps(manifest,sort_keys=True,indent=2,ensure_ascii=False)+"\n","utf8")
    print(f"Frozen {len(manifest['files'])} files. Manifest SHA256 {digest(manifest_file)}", flush=True)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]).resolve())
