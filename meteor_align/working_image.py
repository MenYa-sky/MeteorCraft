"""显式生成位深或 ICC 色彩工作副本，原 TIFF 只读。"""
from .i18n import tr
from pathlib import Path
import json
import numpy as np
import tifffile
from PIL import Image
from .image_input import associated_alpha, normalize, validate_page
from .project import signature


def prepare_working_image(source, destination):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if destination.exists() or source==destination:
        raise FileExistsError(tr('拒绝覆盖原图或已有工作副本'))
    before=signature(source)
    with tifffile.TiffFile(source) as image:
        page=image.pages[0]
        validate_page(page)
        if page.dtype != np.uint8:
            raise ValueError(tr('此适配器只处理 8 位 RGB TIFF'))
        orientation=page.tags.get(274)
        if orientation and orientation.value!=1:raise ValueError(tr('非标准朝向需先明确处理，不能静默旋转'))
        data=page.asarray()
        extras=page.extrasamples
        tags=[]
        for code in (34675,700):
            tag=page.tags.get(code)
            if tag:
                value=tag.value
                if isinstance(value,str):value=value.encode('utf-8')
                tags.append((code,'B',len(value),value,False))
    with Image.open(source) as image:
        exif=dict(image.getexif());exif.update(image.getexif().get_ifd(34665))
    record=dict(source=str(source),source_signature=before,source_bits=8,container_bits=16,
                operation='uint16 = uint8 * 257; no added precision or colour conversion',
                capture_time=str(exif.get(36867,'')),timezone_known=False,
                camera=str(exif.get(272,'')),focal_mm=str(exif.get(37386,'')))
    if signature(source)!=before:raise ValueError(tr('读取期间源文件变化'))
    destination.parent.mkdir(parents=True,exist_ok=True)
    # 排他创建，避免并发或重复运行覆盖结果。
    with destination.open('xb') as stream:
        tifffile.imwrite(stream,data.astype(np.uint16)*257,photometric='rgb',metadata=None,extrasamples=extras,
                         description=json.dumps(record,ensure_ascii=True),extratags=tags)
    with tifffile.TiffFile(destination) as check:
        if not np.array_equal(check.asarray(),data.astype(np.uint16)*257):raise ValueError(tr('工作副本像素核对失败'))
    return record

def _capture_exif(source):
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    # Keep capture fields with self-contained values. Maker notes, thumbnails,
    # and other source-file offsets cannot be copied into a different TIFF.
    capture_tags = (
        33434, 33437, 34850, 34855, 34864, 34865, 34866, 34867,
        36864, 36867, 36868, 36880, 36881, 36882, 37121, 37377, 37378,
        37379, 37380, 37381, 37382, 37383, 37384, 37385, 37386, 37520,
        37521, 37522, 40962, 40963, 41483, 41484, 41486, 41487, 41488,
        41492, 41493, 41495, 41728, 41729, 41730, 41985, 41986, 41987,
        41988, 41989, 41990, 41991, 41992, 41993, 41994, 41996, 42016,
        42032, 42033, 42034, 42035, 42036, 42037,
    )
    dest_exif = ImageFileDirectory_v2(group=34665)
    with Image.open(source) as image:
        headers = image.getexif()
        if 34665 in headers:
            image.fp.seek(0)
            original = ImageFileDirectory_v2(image.fp.read(8), group=34665)
            image.fp.seek(headers[34665])
            original.load(image.fp)
            for code in capture_tags:
                if code in original:
                    dest_exif.tagtype[code] = original.tagtype[code]
                    dest_exif[code] = original[code]
    dest_exif[40961] = 1  # The resulting pixels use sRGB.
    return dest_exif


def _write_srgb_tiff(stream, data, profile, tags, exif, record):
    import struct

    # tifffile reserves ExifTag for its reader. Write an adjacent placeholder,
    # then attach the Pillow-serialized IFD with correctly relocated offsets.
    placeholder = 34664
    tifffile.imwrite(stream, data, byteorder='<', photometric='rgb', metadata=None,
                     extrasamples='unassalpha' if data.shape[2] == 4 else (),
                     iccprofile=profile, description=json.dumps(record, ensure_ascii=True),
                     extratags=[*tags, (placeholder, 'I', 1, 0, False)])
    stream.seek(0)
    with tifffile.TiffFile(stream) as image:
        tag = image.pages[0].tags[placeholder]
        entry_offset = tag.offset
    stream.seek(0, 2)
    if stream.tell() % 2:
        stream.write(b'\0')
    exif_offset = stream.tell()
    stream.write(exif.tobytes(exif_offset))
    stream.seek(entry_offset)
    stream.write(struct.pack('<HHII', 34665, 4, 1, exif_offset))


def adobe_rgb_profile(path):
    """Check the embedded profile without decoding the source pixels."""
    import io
    from PIL import ImageCms

    with tifffile.TiffFile(path) as image:
        tag = image.pages[0].tags.get(34675)
        if tag is None:
            return False
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(tag.value))
            return (ImageCms.getProfileDescription(profile).strip() == 'Adobe RGB (1998)'
                    and profile.profile.xcolor_space.strip() == 'RGB')
        except (OSError, ValueError, ImageCms.PyCMSError) as error:
            raise ValueError(tr("{path} 的 ICC 无法读取，请从显影软件重新导出带有效 ICC 的 TIFF。", path=path)) from error


def create_srgb_working_copy(source, destination):
    """Publish one persistent 16-bit RGB TIFF from its embedded Adobe RGB ICC."""
    import hashlib
    import io
    import os
    from tempfile import NamedTemporaryFile

    import imagecodecs
    from PIL import ImageCms

    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if source == destination or destination.exists():
        raise FileExistsError(tr('拒绝覆盖原图或已有工作副本'))
    if destination.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError(tr('颜色工作副本须使用 TIFF 扩展名'))
    before = signature(source)
    with tifffile.TiffFile(source) as image:
        if len(image.pages) != 1:
            raise ValueError(tr('颜色工作副本只支持单页 TIFF'))
        page = image.pages[0]
        height, width, channels = validate_page(page)
        if height * width * channels * 2 >= 4_000_000_000:
            raise ValueError(tr('色彩工作副本超出当前普通 TIFF 大小限制'))
        source_bits = int(page.bitspersample)
        try:
            description = json.loads(page.description or '{}')
        except ValueError:
            description = {}
        if isinstance(description, dict) and description.get('producer') == 'meteorcraft_srgb_working_copy_v1':
            raise ValueError(tr('此文件已是颜色工作副本，请使用原片进行转换'))
        icc_tag = page.tags.get(34675)
        if icc_tag is None:
            raise ValueError(tr('原片缺少嵌入 ICC，不能确定输入色彩空间'))
        source_icc = icc_tag.value
        source_profile = ImageCms.ImageCmsProfile(io.BytesIO(source_icc))
        profile_name = ImageCms.getProfileDescription(source_profile).strip()
        if profile_name != 'Adobe RGB (1998)' or source_profile.profile.xcolor_space.strip() != 'RGB':
            raise ValueError(tr('此转换入口需要 Adobe RGB (1998) 嵌入 ICC'))
        tags = [(code, page.tags[code].dtype, page.tags[code].count,
                 page.tags[code].value, False) for code in (271, 272, 274, 306)
                if code in page.tags]
        data = normalize(page.asarray(), associated=associated_alpha(page))
    exif = _capture_exif(source)
    target_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    source_digest = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            source_digest.update(block)
    clipped_pixels = 0
    clipped_below_rgb = np.zeros(3, dtype=np.int64)
    clipped_above_rgb = np.zeros(3, dtype=np.int64)
    for top in range(0, height, 256):
        rows = data[top:top + 256, :, :3]
        converted = imagecodecs.cms_transform(
            np.ascontiguousarray(rows), source_icc, target_icc, colorspace='RGB',
            outcolorspace='RGB', outdtype='float32',
            intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC, flags=imagecodecs.CMS.FLAGS.NOOPTIMIZE)
        if not np.isfinite(converted).all():
            raise ValueError(tr('ICC 转换产生无效像素值'))
        below = converted < 0
        above = converted > 1
        clipped_pixels += int(np.count_nonzero((below | above).any(axis=2)))
        clipped_below_rgb += np.count_nonzero(below, axis=(0, 1))
        clipped_above_rgb += np.count_nonzero(above, axis=(0, 1))
        np.clip(converted, 0, 1, out=converted)
        np.rint(converted * np.float32(65535), out=converted)
        rows[:] = converted

    record = dict(
        producer='meteorcraft_srgb_working_copy_v1', original_path=str(source),
        source_signature=before, source_sha256=source_digest.hexdigest(),
        source_icc_sha256=hashlib.sha256(source_icc).hexdigest(),
        target_icc_sha256=hashlib.sha256(target_icc).hexdigest(),
        source_profile=profile_name, color_encoding='srgb', source_bits=source_bits, container_bits=16,
        operation='LittleCMS unoptimized relative colorimetric RGB; clip [0,1]; round to uint16',
        size=[width, height], clipped_pixels=clipped_pixels,
        clipped_channels=int(clipped_below_rgb.sum() + clipped_above_rgb.sum()),
        clipped_below_rgb=clipped_below_rgb.tolist(), clipped_above_rgb=clipped_above_rgb.tolist(),
    )
    if signature(source) != before:
        raise ValueError(tr('转换期间原片发生变化'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix='.srgb-', suffix='.tiff',
                                mode='w+b', delete=False) as stream:
            staged = Path(stream.name)
            _write_srgb_tiff(stream, data, target_icc, tags, exif, record)
        with tifffile.TiffFile(staged) as check:
            page = check.pages[0]
            if (validate_page(page, allow_associated=False) != data.shape or page.dtype != np.uint16
                    or page.tags[34675].value != target_icc or page.tags.get(34665) is None):
                raise ValueError(tr('颜色工作副本的尺寸、格式或元数据核对失败'))
        if signature(source) != before:
            raise ValueError(tr('写入期间原片发生变化'))
        if os.name == 'nt':
            staged.rename(destination)  # Windows rename does not replace an existing file.
        else:
            os.link(staged, destination)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return record
