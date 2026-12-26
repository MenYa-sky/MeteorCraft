"""Decode validated panorama display artifacts away from the GUI thread."""
from meteor_align.i18n import tr
from pathlib import Path

from PyQt5.QtCore import QThread
from PyQt5.QtGui import QImageReader


class PanoramaImageThread(QThread):
    def __init__(self, paths, artifacts, root, parent=None):
        super().__init__(parent)
        self.paths = paths
        self.artifacts = artifacts
        self.root = Path(root)
        self.images = {}
        self.error = ""

    def run(self):
        try:
            for key, name in self.paths.items():
                path = Path(name)
                if (not path.is_absolute() or not path.is_relative_to(self.root)
                        or self.root.resolve(strict=True) != self.root or path.resolve(strict=True) != path):
                    raise ValueError(tr("预览图片不属于当前工程任务目录。"))
                before = path.stat()
                expected = next((item for item in self.artifacts
                                 if isinstance(item, list) and len(item) == 3 and item[0] == str(path)), None)
                if expected != [str(path), before.st_size, before.st_mtime_ns]:
                    raise ValueError(tr("预览文件已变化或缺少验证记录，请重新生成。"))
                reader = QImageReader(str(path))
                size = reader.size()
                if not size.isValid() or size.width() * size.height() > 16_000_000:
                    raise ValueError(tr("预览图片尺寸无效或超出查看限制。"))
                image = reader.read()
                after = path.stat()
                if image.isNull():
                    raise ValueError(reader.errorString())
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size, after.st_mtime_ns, after.st_ino,
                ):
                    raise ValueError(tr("读取期间预览文件已变化，请重新生成。"))
                self.images[key] = image
        except Exception as error:
            self.images.clear()
            self.error = str(error)
