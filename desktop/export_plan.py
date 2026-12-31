"""Stage 8.2 advanced panorama selection, space estimates and output verification."""
from hashlib import sha256
from io import BytesIO
import json
import re
from pathlib import Path
import shutil
import sys


PRESET = 1
DEFAULT_FORMAT = "tiff"
FORMATS = {"tiff": "TIFF", "png": "PNG", "jpeg": "JPEG"}
RESERVE = 256 * 1024**2


def delivery_source(doc):
    if doc.get("output",{}).get("preset") != PRESET:
        return None
    base = doc.get("base")
    if not base:
        return doc.get("pano")
    if base["origin"] == "pano":
        return base.get("adopted_pano") or doc.get("pano")
    return None


def preferences(doc):
    value = doc["output"].get("panorama")
    return value if isinstance(value, dict) else {}


def depth(doc):
    value = preferences(doc).get("bits")
    return value if type(value) is int and value in (8, 16) else doc["bits"]


def options(doc):
    output = doc["output"]
    settings = preferences(doc)
    scale = output["scale"]
    percent = settings.get("percent", (25, 50, 100, 100)[scale])
    width = settings.get("width", (output["width"] or None) if scale == 3 else None)
    fmt = settings.get("format", DEFAULT_FORMAT)
    color = settings.get("color", "source")
    acceleration = settings.get("acceleration", "auto")
    quality = settings.get("quality", 95)
    background = settings.get("background", "#000000")
    if not isinstance(background, str) or re.fullmatch(r"#[0-9A-Fa-f]{6}", background) is None:
        background = "#000000"
    return dict(percent=percent if percent in (25, 50, 100) else 100,
                width=width if type(width) is int and 2 <= width <= 500_000 else None,
                format=fmt if isinstance(fmt, str) and fmt in FORMATS else DEFAULT_FORMAT,
                bits=8 if fmt in ("png", "jpeg") else depth(doc),
                color=color if color in ("source", "srgb") else "source",
                acceleration=acceleration if acceleration in ("auto", "cpu") else "auto",
                quality=quality if type(quality) is int and 1 <= quality <= 100 else 95,
                background=background.upper())


def source_signature(pano):
    # Portable projects rename their attachments while preserving sizes and timestamps.
    return dict(preview=pano["stamp"][1:], geometry=(pano.get("geometry_stamp") or [])[1:],
                native=list(pano["native"]))


def result(doc):
    pano = delivery_source(doc)
    record = doc.get("pano_export")
    if pano and record and record.get("delivery") and record.get("directory"):
        if record.get("source") in (source_signature(pano),pano["stamp"]) and record.get("options") == options(doc):
            return record
    return None


def size(native, settings):
    width, height = native
    target = settings["width"] or max(2, round(width * settings["percent"] / 100))
    return target, max(2, round(target * height / width))


def existing_parent(directory):
    directory = Path(directory)
    if not directory.is_absolute():
        raise ValueError("全景导出需要绝对目录")
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    if not directory.is_dir():
        raise ValueError("全景导出位置不是目录")
    return directory


def disk_budget(work, destination, estimates):
    """Reserve the working image and the single output staged on its final volume."""
    work, destination = map(existing_parent, (work, destination))
    work_bytes, output_bytes = estimates
    needed, locations = {}, {}
    for path, requirement in ((work, work_bytes), (destination, output_bytes)):
        device = path.stat().st_dev
        needed[device] = needed.get(device, 0) + requirement
        locations[device] = path
    free = {device: shutil.disk_usage(path).free for device, path in locations.items()}
    short = next((locations[device] for device, required in needed.items()
                  if free[device] < required + RESERVE), None)
    return free[work.stat().st_dev], free[destination.stat().st_dev], short


def verify_output(target, settings, dimensions, source_path):
    from PIL import Image, ImageCms
    import tifffile

    with tifffile.TiffFile(source_path) as tif:
        source_icc = tif.pages[0].tags.valueof(34675)
    fmt = settings["format"]
    channels = 3 if fmt == "jpeg" else 4
    if fmt == "tiff":
        with tifffile.TiffFile(target) as tif:
            page = tif.pages[0]
            icc = page.tags.valueof(34675)
            valid = (len(tif.pages) == 1 and (page.imagewidth, page.imagelength) == dimensions
                     and page.bitspersample == settings["bits"] and page.samplesperpixel == channels
                     and page.compression.name == "LZW"
                     and tuple(tag.name for tag in page.extrasamples) == ("UNASSALPHA",))
    else:
        # Only trusted files just written by the renderer enter this private worker.
        limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(target) as image:
                icc = image.info.get("icc_profile")
                valid = (image.size == dimensions and image.format == FORMATS[fmt]
                         and image.mode == ("RGB" if fmt == "jpeg" else "RGBA")
                         and (fmt != "jpeg" or image.bits == 8))
        finally:
            Image.MAX_IMAGE_PIXELS = limit
        if fmt == "png":
            with target.open("rb") as stream:
                valid = valid and stream.read(26)[24:26] == b"\x08\x06"
    if not valid or not icc or not source_icc:
        raise ValueError("全景成片的格式、尺寸、位深、透明度或 ICC 核验失败")
    color = ImageCms.ImageCmsProfile(BytesIO(icc))
    profile = ImageCms.getProfileDescription(color).strip()
    if color.profile.xcolor_space.strip() != "RGB" or (settings["color"] == "source" and icc != source_icc):
        raise ValueError("全景成片的 ICC 与所选色彩空间不符")
    if settings["color"] == "srgb" and profile not in ("sRGB built-in", "sRGB IEC61966-2.1"):
        raise ValueError("全景成片未嵌入 sRGB ICC")
    return dict(format=fmt, channels=channels, icc=profile, profile=sha256(icc).hexdigest())


def _estimate_session():
    """Evaluate the pinned formal estimator without running renders in the GUI."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from processing import ENGINE
    sys.path[:0] = [str(ENGINE / "src"), str(ENGINE)]
    from meteor_align.desktop_stitch import export_requirements

    pano, geometry = None, None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            current = request["pano"]
            if current != pano:
                from processing import stamp
                path = Path(current["geometry"])
                before = stamp(path)
                signed = current["geometry_stamp"]
                if signed is not None and before != signed:
                    raise ValueError("拼接几何已变化，请重新生成全景")
                data = path.read_bytes()
                if stamp(path) != before:
                    raise ValueError("读取期间拼接几何已变化")
                pano, geometry = current, data
            estimates = export_requirements(geometry, pano["native"], request["settings"])
            reply = dict(estimates=estimates)
        except (OSError, ValueError, KeyError, TypeError) as error:
            reply = dict(error=str(error))
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    _estimate_session()
