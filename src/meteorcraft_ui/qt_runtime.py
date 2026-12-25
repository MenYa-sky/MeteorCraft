"""Qt runtime discovery that preserves non-ASCII installation paths."""
from meteor_align.i18n import tr
import os
from pathlib import Path

from PyQt5 import QtCore


def prepare_qt() -> Path:
    """Use the installed binding's plugins, never an inherited Qt prefix.

    Qt 5.15.2's inferred prefix can lose Chinese characters on Windows.
    A QString passed through PyQt preserves the actual module path.
    """
    plugins = Path(QtCore.__file__).resolve().parent / "Qt5" / "plugins"
    if not (plugins / "platforms").is_dir():
        raise RuntimeError(tr("Qt 平台插件目录不存在：{plugins}", plugins=plugins))
    QtCore.QCoreApplication.setLibraryPaths([str(plugins)])
    if os.name == 'nt' and os.environ.get('QT_QPA_PLATFORM') == 'offscreen':
        fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
        if fonts.is_dir():
            os.environ.setdefault('QT_QPA_FONTDIR', str(fonts))
    return plugins
