"""Select a compatible, independently validated lens prior for one wide-field retry."""
from .i18n import tr
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from .astrometry import bound_model
from .display_color import matching_blend_profiles
from .project import signature


@dataclass(frozen=True)
class WideProfilePrior:
    source_id: str
    path: str
    record: dict
    target_signature: list
    reference_signature: list


def optical_identity(path, metadata):
    before = signature(path)
    with Image.open(path) as image:
        top = image.getexif()
        exif = top.get_ifd(34665)
        camera = (str(top.get(271, '')).strip(), str(top.get(272, '')).strip())
        lens = str(exif.get(42036, '')).strip()
        focal = float(exif.get(37386, 0))
        equivalent = float(exif.get(41989, 0))
        aperture = float(exif.get(33437, 0))
        software = str(top.get(305, '')).strip()
        if (not camera[1] or not lens or not all(math.isfinite(v) and v > 0 for v in (focal, equivalent, aperture))
                or not (software or metadata.get('producer'))):
            raise ValueError(tr('缺少相机、镜头、焦距或处理流程标识'))
        identity = (camera, str(exif.get(42033, '')).strip(), lens, str(exif.get(42037, '')).strip(),
                    focal, equivalent, aperture, tuple(image.size), int(top.get(274, 1)), software)
    with tifffile.TiffFile(path) as image:
        page = image.pages[0]
        tag = page.tags.get(34675)
        icc = tag.value if tag is not None else None
    if signature(path) != before:
        raise ValueError(tr('读取镜头信息期间输入图像已变化'))
    processing = tuple(metadata.get(key) for key in ('producer', 'processing', 'operation', 'color_encoding',
                                                      'source_profile', 'source_bits', 'container_bits'))
    return identity, processing, icc


def compatible_optics(first, second):
    return first[:2] == second[:2] and matching_blend_profiles(first[2], second[2])


def wide_validated(record):
    validation = record.get('validation')
    if not isinstance(validation, dict):
        return False
    p95, maximum, heldout = (validation.get(key) for key in ('p95_px', 'max_px', 'heldout'))
    quadrants = validation.get('edge_holdout_quadrants')
    required = validation.get('edge_expected_quadrants')
    return (
        all(isinstance(value, (int, float)) and math.isfinite(value) for value in (p95, maximum, heldout))
        and 0 <= p95 <= 3 and 0 <= maximum <= 8 and heldout >= 12
        and isinstance(quadrants, list) and len(quadrants) == 4
        and all(isinstance(count, int) and count >= 0 for count in quadrants) and sum(quadrants) >= 12
        and isinstance(required, list) and required
        and all(isinstance(q, int) and 0 <= q < 4 and quadrants[q] > 0 for q in required)
    )


def training_footprint(item, record):
    # A prior must be a full-image catalogue solution on an expressly sky-only
    # source. A regional or imported model cannot establish lens-wide coverage.
    if (item.get('content_role') != 'sky' or item.get('_provisional_sky')
            or item.get('sky_edge_exclusion_required') or record.get('sky_region')
            or item.get('calibration_sky_region') or not wide_validated(record)):
        return None
    if sorted(record['validation']['edge_expected_quadrants']) != [0, 1, 2, 3]:
        return None
    payload = record.get('payload') or {}
    fit_metadata = payload.get('fit_metadata') if isinstance(payload, dict) else None
    if not isinstance(fit_metadata, dict) or fit_metadata.get('solver') != 'wide_catalog_v1':
        return None
    path = item['path']
    model = bound_model(record, path)
    if model.camera_calibration_profile.base_projection_type != 'rectilinear':
        return None
    width, height = model.image_width_px, model.image_height_px
    pairs = payload.get('fit_pairs')
    if not isinstance(pairs, list):
        return None
    coordinates = {}
    for pair in pairs:
        if not isinstance(pair, dict) or pair.get('heldout') is not False:
            continue
        hip = pair.get('hip')
        if not isinstance(hip, int) or hip <= 0 or hip % 4 == 0 or hip in coordinates:
            return None
        x, y = pair.get('pixel', ())
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height):
            return None
        coordinates[hip] = (x, y)
    if len(coordinates) < 30 or len(coordinates) != record['validation'].get('fit'):
        return None
    pixels = np.asarray(tuple(coordinates.values()), np.float32) / np.array([width, height], np.float32)
    return cv2.contourArea(cv2.convexHull(pixels))


def not_same_source(item, other):
    source = item.get('original_path') or item['path']
    other_source = other.get('original_path') or other['path']
    return (Path(source).resolve() != Path(other_source).resolve()
            and not Path(item['path']).samefile(other['path']))
