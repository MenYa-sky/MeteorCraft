"""Load native codecs on demand and translate missing TIFF codec errors."""
from .i18n import tr
from contextlib import contextmanager


_UNAVAILABLE = (
    tr("无法加载图像编解码组件 imagecodecs。请稍后重新启动 MeteorCraft。"
    "若仍失败，请检查安全软件的隔离记录并修复安装。")
)


def require_codec(name):
    try:
        import imagecodecs

        # The package can import successfully with stubs for missing extensions.
        if getattr(imagecodecs, name).available:
            return imagecodecs
    except (ImportError, AttributeError, OSError) as error:
        raise ValueError(_UNAVAILABLE) from error
    raise ValueError(_UNAVAILABLE)


@contextmanager
def tiff_codec_errors():
    """tifffile reports missing optional codecs on either lookup or first use."""
    try:
        yield
    except (KeyError, ValueError, ImportError) as error:
        if ("requires the 'imagecodecs' package" in str(error)
                or (isinstance(error, ImportError) and "imagecodecs" in str(error))):
            raise ValueError(_UNAVAILABLE) from error
        raise
