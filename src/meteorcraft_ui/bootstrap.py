"""Explicit, process-local configuration and interpreter selection."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import diagnostics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def installed_runtime():
    return (ROOT / "runtime" / "python310._pth").is_file()


def _path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MeteorCraft")
    parser.add_argument("--config", type=Path, default=ROOT / "meteorcraft.local.json")
    parser.add_argument("--backend-root", help="Override the bundled meteor_align source root")
    parser.add_argument("--python", dest="python_executable", help="Python 3.10 with backend dependencies")
    parser.add_argument("--project", type=Path, help="Open a project after startup")
    parser.add_argument("--check", action="store_true", help="Check configuration without opening a window")
    args = parser.parse_args(argv)
    try:
        config_path = args.config.expanduser().resolve()
        config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}
        if not isinstance(config, dict):
            raise ValueError("本地配置必须是 JSON 对象。")
        backend_value = args.backend_root or config.get("backend_root")
        if backend_value is not None and (not isinstance(backend_value, str) or not backend_value.strip()):
            raise ValueError("backend_root 必须是非空路径字符串。")
        backend_root = _path(backend_value, config_path.parent) if backend_value is not None else ROOT
        if not (backend_root / "meteor_align" / "project.py").is_file():
            raise ValueError(f"后端目录不包含 meteor_align/project.py：{backend_root}")
        python_value = args.python_executable or config.get("python_executable")
        if python_value is not None and (not isinstance(python_value, str) or not python_value.strip()):
            raise ValueError("python_executable 必须是非空路径字符串。")
        python = (
            _path(python_value, config_path.parent)
            if python_value is not None
            else ROOT / "runtime" / "python.exe" if installed_runtime()
            else Path(sys.executable) if sys.platform == "darwin"
            else ROOT / ".venv" / "Scripts" / "python.exe"
        )
        if not python.is_file():
            raise ValueError(f"找不到 Python 解释器：{python}。请按 README.md 准备项目运行环境。")
        if os.path.normcase(str(python.resolve())) != os.path.normcase(str(Path(sys.executable).resolve())):
            command = [str(python), "-B", str(ROOT / "launch.py"), *(argv if argv is not None else sys.argv[1:])]
            return subprocess.call(command)
        if sys.version_info[:2] != (3, 10):
            raise ValueError("当前后端需要 Python 3.10，请修正 python_executable。")
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        if sys.platform == "darwin":
            tools = ROOT / "Hugin/tools_mac"
            if tools.is_dir():
                os.environ["HUGIN_BIN"] = str(tools)
                os.environ["PATH"] = os.pathsep.join((str(tools), os.environ.get("PATH", os.defpath)))
            config_home = Path.home() / "Library/Application Support/MeteorCraft"
            cache_root = Path.home() / "Library/Caches/MeteorCraft"
        elif installed_runtime():
            profile = Path(os.environ["LOCALAPPDATA"]) / "MeteorCraft" / "Data"
            config_home, cache_root = profile / "settings", profile / "cache"
        else:
            config_home = ROOT / ".local" / "runtime"
            cache_root = ROOT / ".cache"
        os.environ["METEOR_CONFIG_HOME"] = str(config_home)
        os.environ["METEOR_CACHE_ROOT"] = str(cache_root)
        # Never inherit an old application's active project data directory.
        os.environ.pop("METEOR_PROJECT_DATA", None)
        from .application.session import ProjectError, ProjectSession
        try:
            session = ProjectSession(backend_root)
        except ProjectError as error:
            raise RuntimeError(str(error)) from error
        if args.check:
            from PyQt5.QtCore import PYQT_VERSION_STR, qVersion
            print(json.dumps({"python": sys.version.split()[0], "pyqt": PYQT_VERSION_STR,
                              "qt": qVersion(), "backend_root": str(backend_root),
                              "config_home": str(config_home), "cache_root": str(cache_root)}, ensure_ascii=False, indent=2))
            session.close()
            return 0
        from . import __version__
        with diagnostics.capture_uncaught():
            from .app import run
            diagnostics.record("启动", f"MeteorCraft {__version__} · Python {sys.version.split()[0]}")
            return run(session, args.project)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        if not args.check:
            diagnostics.record("启动失败", error, error.__traceback__)
        print(f"MeteorCraft 启动失败：{error}", file=sys.stderr)
        return 1
