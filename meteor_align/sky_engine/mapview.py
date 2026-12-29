"""MeteorCraft 隔离投影原型。直接执行本模块可运行内存自测。"""

import math
import operator
import os
from dataclasses import dataclass

import cv2
import numpy as np


_TILE_WIDTH = 1024
_TILE_HEIGHT = 128
_SEAM_TEMPERATURE = 0.004


@dataclass
class _Source:
    pixels: np.ndarray
    world_to_camera: np.ndarray
    focal: float
    k1: float
    k2: float
    turn_radius_squared: float
    color_scale: float
    premultiplied: bool


def _first_turn_radius_squared(k1, k2):
    # 令 t = r²。正向半径的导数为 1 + 3*k1*t + 5*k2*t²。
    # 只保留从光轴出发的第一段单调分支。重根不改变单调性。
    normalization = max(1.0, abs(k1), abs(k2))
    a = 5.0 * (k2 / normalization)
    b = 3.0 * (k1 / normalization)
    c = 1.0 / normalization

    if a == 0.0:
        return -c / b if b < 0.0 else math.inf
    if a > 0.0 and b >= 0.0:
        return math.inf

    discriminant = b * b - 4.0 * a * c
    if discriminant <= 0.0:
        return math.inf

    root = math.sqrt(discriminant)
    if b <= 0.0:
        return 2.0 * c / (-b + root)
    return (-b - root) / (2.0 * a)


def _read_tiff(path):
    filename = os.fsdecode(path)
    if filename.isascii():
        pixels = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
    else:
        # Windows 上用 NumPy 打开 Unicode 路径，再交给 OpenCV 解码。
        encoded = np.fromfile(filename, dtype=np.uint8)
        pixels = (
            cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if encoded.size
            else None
        )
    if pixels is None:
        raise OSError(f"无法读取 TIFF {filename}")
    return pixels


def _prepare_source(pixels, rotation, focal, k1, k2):
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError("输入 TIFF 必须为无符号 8 位或 16 位")

    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[..., 0]
    if pixels.ndim == 2:
        channels = 1
    elif pixels.ndim == 3 and pixels.shape[2] in (2, 3, 4):
        channels = pixels.shape[2]
    else:
        raise ValueError("输入 TIFF 必须为灰度、灰度加透明度、BGR 或 BGRA")

    height, width = pixels.shape[:2]
    if not (0 < height < 32767 and 0 < width < 32767):
        raise ValueError("输入 TIFF 的宽高须在 OpenCV remap 支持的范围内")

    max_value = np.iinfo(pixels.dtype).max
    color_scale = 255.0 / max_value
    premultiplied = False

    if channels in (2, 4):
        alpha_pixels = pixels[..., -1]
        colors = pixels[..., :-1]
        if np.all(alpha_pixels == max_value):
            pixels = colors[..., 0] if channels == 2 else colors
        else:
            premultiplied = True
            alpha = alpha_pixels.astype(np.float32) / max_value
            pixels = np.empty((height, width, 4), dtype=np.float32)
            pixels[..., :3] = colors.astype(np.float32) * (
                color_scale * alpha[..., None]
            )
            pixels[..., 3] = alpha

    return _Source(
        pixels=np.ascontiguousarray(pixels),
        world_to_camera=np.ascontiguousarray(rotation.T),
        focal=focal,
        k1=k1,
        k2=k2,
        turn_radius_squared=_first_turn_radius_squared(k1, k2),
        color_scale=color_scale,
        premultiplied=premultiplied,
    )


def _world_rays(mode, x, y):
    rays = np.empty((y.size, x.size, 3), dtype=np.float64)
    if mode == "stereo":
        # x、y 是单位球立体投影坐标，离中心的半径为 tan(theta / 2)。
        u = x[None, :]
        v = y[:, None]
        radius_squared = u * u + v * v
        inverse = 1.0 / (1.0 + radius_squared)
        rays[..., 0] = 2.0 * u * inverse
        rays[..., 1] = 2.0 * v * inverse
        rays[..., 2] = (1.0 - radius_squared) * inverse
    else:
        longitude = x[None, :]
        latitude_down = y[:, None]
        horizontal = np.cos(latitude_down)
        rays[..., 0] = horizontal * np.sin(longitude)
        rays[..., 1] = np.sin(latitude_down)
        rays[..., 2] = horizontal * np.cos(longitude)
        rays[np.abs(y) > math.pi / 2.0, :, :] = 0.0
    return rays


def _camera_map(source, rays):
    camera = cv2.transform(rays, source.world_to_camera)
    facing = camera[..., 2]
    in_front = facing > 0.0
    if not np.any(in_front):
        return None

    height, width = source.pixels.shape[:2]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        x = np.divide(
            camera[..., 0], facing, out=np.zeros_like(facing), where=in_front
        )
        y = np.divide(
            camera[..., 1], facing, out=np.zeros_like(facing), where=in_front
        )
        radius_squared = x * x + y * y
        on_branch = (
            in_front
            & np.isfinite(radius_squared)
            & (radius_squared <= source.turn_radius_squared)
        )
        if not np.any(on_branch):
            return None

        radius_squared[~on_branch] = 0.0
        radial = 1.0 + radius_squared * (
            source.k1 + source.k2 * radius_squared
        )
        x = x * radial * source.focal + (width - 1) * 0.5
        y = y * radial * source.focal + (height - 1) * 0.5

    # 留出线性插值在边界外的一个像素支撑范围。
    valid = (
        on_branch
        & (radial > 0.0)
        & (x > -1.0)
        & (x < width)
        & (y > -1.0)
        & (y < height)
    )
    rows = np.flatnonzero(valid.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(valid.any(axis=0))
    region = (
        slice(int(rows[0]), int(rows[-1]) + 1),
        slice(int(cols[0]), int(cols[-1]) + 1),
    )

    included = valid[region]
    coordinates = np.full(included.shape + (2,), -2.0, dtype=np.float32)
    coordinates[..., 0][included] = x[region][included]
    coordinates[..., 1][included] = y[region][included]
    return region, coordinates, facing[region]


def _accumulate(source, rays, color_sum, weight_sum, coverage):
    projected = _camera_map(source, rays)
    if projected is None:
        return

    region, coordinates, facing = projected
    height, width = source.pixels.shape[:2]
    x = coordinates[..., 0]
    y = coordinates[..., 1]
    horizontal_edge = np.minimum(x + 0.5, width - 0.5 - x)
    vertical_edge = np.minimum(y + 0.5, height - 0.5 - y)
    edge_distance = np.minimum(horizontal_edge, vertical_edge)

    if source.premultiplied:
        sampled = cv2.remap(
            source.pixels,
            coordinates,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        alpha = np.clip(sampled[..., 3], 0.0, 1.0)
        premultiplied_color = sampled[..., :3]
    else:
        sampled = cv2.remap(
            source.pixels,
            coordinates,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        alpha = np.clip(horizontal_edge + 0.5, 0.0, 1.0) * np.clip(
            vertical_edge + 0.5, 0.0, 1.0
        )
        if sampled.ndim == 2:
            sampled = sampled[..., None]
        premultiplied_color = sampled.astype(np.float32) * (
            source.color_scale * alpha[..., None]
        )

    # 优先使用近光轴且远离源图边缘的样本。只在评分接近处混合。
    edge_band = max(1.0, min(24.0, 0.05 * min(width, height)))
    edge_fraction = np.clip(edge_distance / edge_band, 0.0, 1.0)
    score = (
        np.clip(facing, 0.0, 1.0)
        - 0.22 * (1.0 - edge_fraction) ** 2
        - 0.30 * (1.0 - alpha)
    )
    weight = np.exp((score - 1.0) / _SEAM_TEMPERATURE)
    color_sum[region] += premultiplied_color * weight[..., None]
    weight_sum[region] += alpha * weight
    np.maximum(coverage[region], alpha, out=coverage[region])


def _render_sources(sources, mode, width, height, hfov_radians):
    output = np.zeros((height, width, 4), dtype=np.uint8)
    if not sources:
        return output

    if mode == "stereo":
        step = 2.0 * math.tan(hfov_radians / 4.0) / width
    else:
        step = hfov_radians / width

    # 视场边界位于最外侧像素边缘，采样位于像素中心。
    x_axis = (np.arange(width, dtype=np.float64) - (width - 1) * 0.5) * step
    y_axis = (np.arange(height, dtype=np.float64) - (height - 1) * 0.5) * step

    for top in range(0, height, _TILE_HEIGHT):
        bottom = min(top + _TILE_HEIGHT, height)
        for left in range(0, width, _TILE_WIDTH):
            right = min(left + _TILE_WIDTH, width)
            rays = _world_rays(mode, x_axis[left:right], y_axis[top:bottom])
            shape = rays.shape[:2]
            color_sum = np.zeros(shape + (3,), dtype=np.float64)
            weight_sum = np.zeros(shape, dtype=np.float64)
            coverage = np.zeros(shape, dtype=np.float32)

            for source in sources:
                _accumulate(source, rays, color_sum, weight_sum, coverage)

            np.divide(
                color_sum,
                weight_sum[..., None],
                out=color_sum,
                where=weight_sum[..., None] > 0.0,
            )
            target = output[top:bottom, left:right]
            target[..., 3] = np.rint(coverage * 255.0).astype(np.uint8)
            rgb = np.rint(np.clip(color_sum[..., ::-1], 0.0, 255.0))
            rgb[target[..., 3] == 0] = 0.0
            target[..., :3] = rgb.astype(np.uint8)

    return output


def _lens_values(value, count, name):
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(count, float(values), dtype=np.float64)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"{name} 必须是有限标量或与输入 TIFF 等长的一维数组")
    return values


def render(paths, R, f, k1, k2, mode, width, height, hfov_deg):
    """把 TIFF 渲染为形状 (height, width, 4) 的 uint8 RGBA 数组。

    R 的每个矩阵把相机列向量变换到世界坐标。输出以世界 +Z 居中，
    +X 向右，+Y 向下。f 以输入图像像素为单位。
    f、k1、k2 可以是全图共用的标量，也可以每张图各给一个值。
    """
    width = operator.index(width)
    height = operator.index(height)
    if width <= 0 or height <= 0:
        raise ValueError("输出宽高必须为正整数")

    if mode not in ("stereo", "equi"):
        raise ValueError("mode 必须为 'stereo' 或 'equi'")
    hfov_deg = float(hfov_deg)
    if (
        not 0.0 < hfov_deg <= 360.0
        or (mode == "stereo" and hfov_deg == 360.0)
    ):
        raise ValueError("equi 横向视场须在 (0, 360]，stereo 须在 (0, 360)")

    paths = list(paths)
    count = len(paths)
    rotations = np.asarray(R, dtype=np.float64)
    if count == 0 and rotations.size == 0:
        rotations = rotations.reshape(0, 3, 3)
    if rotations.shape != (count, 3, 3) or not np.isfinite(rotations).all():
        raise ValueError("R 必须为有限的 N×3×3 相机到世界旋转矩阵数组")

    focal = _lens_values(f, count, "f")
    if np.any(focal <= 0.0):
        raise ValueError("焦距必须大于零")
    first = _lens_values(k1, count, "k1")
    second = _lens_values(k2, count, "k2")
    sources = [
        _prepare_source(_read_tiff(path), rotation, focal_px, radial1, radial2)
        for path, rotation, focal_px, radial1, radial2 in zip(
            paths, rotations, focal, first, second
        )
    ]
    return _render_sources(sources, mode, width, height, math.radians(hfov_deg))


def _self_test():
    identity = np.eye(3)
    red = np.zeros((33, 33, 3), dtype=np.uint8)
    red[..., 2] = 255
    blue = np.zeros_like(red)
    blue[..., 0] = 255

    center = red.copy()
    center[16, 16] = [7, 31, 201]
    front = _prepare_source(center, identity, 12.0, 0.0, 0.0)
    for mode in ("stereo", "equi"):
        result = _render_sources([front], mode, 5, 5, math.radians(70))
        assert result.shape == (5, 5, 4) and result.dtype == np.uint8
        assert tuple(result[2, 2]) == (201, 31, 7, 255)

    back = _prepare_source(red, np.diag([-1.0, 1.0, -1.0]), 12.0, 0.0, 0.0)
    result = _render_sources([back], "stereo", 5, 5, math.radians(70))
    assert not result.any()
    result = _render_sources([back], "equi", 9, 5, math.tau)
    assert result[2, 4, 3] == 0
    assert np.array_equal(result[2, 0], result[2, -1])
    assert result[2, 0, 3] == 255

    # 两个转折点外侧的导数重新为正，仍须排除外侧分支。
    folded = _prepare_source(red, identity, 12.0, -1.0, 0.25)
    result = _render_sources([folded], "equi", 7, 1, math.radians(140))
    assert tuple(result[0, :, 3]) == (0, 0, 255, 255, 255, 0, 0)
    assert math.isinf(_first_turn_radius_squared(-2.0 / 3.0, 0.2))

    def yaw(angle_deg):
        angle = math.radians(angle_deg)
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        return np.array(
            [[cos_angle, 0.0, sin_angle],
             [0.0, 1.0, 0.0],
             [-sin_angle, 0.0, cos_angle]]
        )

    left = _prepare_source(red, yaw(-20), 12.0, 0.0, 0.0)
    right = _prepare_source(blue, yaw(20), 12.0, 0.0, 0.0)
    result = _render_sources([left, right], "equi", 161, 1, math.radians(80))
    assert tuple(result[0, 50]) == (255, 0, 0, 255)
    assert tuple(result[0, 110]) == (0, 0, 255, 255)
    assert 127 <= int(result[0, 80, 0]) <= 128
    assert 127 <= int(result[0, 80, 2]) <= 128
    assert np.all(np.diff(result[0, :, 0].astype(np.int16)) <= 0)
    assert np.all(result[0, :, 3] == 255)
    reverse = _render_sources([right, left], "equi", 161, 1, math.radians(80))
    assert np.array_equal(result, reverse)

    alpha_pixels = np.array(
        [[[65535, 20000, 0, 32768], [0, 0, 65535, 0]]], dtype=np.uint16
    )
    alpha_source = _prepare_source(alpha_pixels, identity, 12.0, 0.0, 0.0)
    result = _render_sources([alpha_source], "stereo", 1, 1, math.radians(30))
    assert tuple(result[0, 0]) == (0, 78, 255, 64)
