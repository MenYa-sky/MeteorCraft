"""Qt runtime discovery that preserves non-ASCII installation paths."""
import os
from pathlib import Path

# Qt can load its older MSVC runtime before DirectML. Prefer the bundled
# interpreter directory or System32, without changing the process DLL path.
if os.name == "nt":
    import ctypes

    try:
        _msvc = ctypes.WinDLL("msvcp140.dll", winmode=0x0200 | 0x0800)
    except OSError:
        # Qt still provides its own runtime on machines without the VC redist.
        pass

from PyQt6 import QtCore


def prepare_qt() -> Path:
    """Use the installed binding's plugins, never an inherited Qt prefix.

    Avoid inheriting a different Qt installation on Windows.
    A QString passed through PyQt preserves the actual module path.
    """
    plugins = Path(QtCore.__file__).resolve().parent / "Qt6" / "plugins"
    if not (plugins / "platforms").is_dir():
        raise RuntimeError(f"Qt 平台插件目录不存在：{plugins}")
    QtCore.QCoreApplication.setLibraryPaths([str(plugins)])
    if os.name == 'nt' and os.environ.get('QT_QPA_PLATFORM') == 'offscreen':
        fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
        if fonts.is_dir():
            os.environ.setdefault('QT_QPA_FONTDIR', str(fonts))
    return plugins
