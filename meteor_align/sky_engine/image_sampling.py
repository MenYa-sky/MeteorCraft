import ctypes as ct
from pathlib import Path

import cv2
import numpy as np

_dll = ct.CDLL(str(Path(__file__).resolve().with_name("mc_image_sampling.dll")))
_dll.mc_box5_u16.argtypes = [
    ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p,
]
_dll.mc_box5_u16.restype = ct.c_int
_dll.mc_gray16_u8.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
_dll.mc_gray16_u8.restype = None


def reduce5(raw):
    """输入为原生 uint16 灰度或 RGB，返回缩小后的 gray16、gray8。"""
    if raw.dtype != np.uint16 or not (
        raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] == 3)
    ):
        raise ValueError("输入须为原生 uint16 灰度或 RGB 数组")

    h, w = raw.shape[:2]
    if not h or not w or h % 5 or w % 5:
        raise ValueError("宽高须为 5 的正整数倍")

    src = np.require(raw, requirements=("C", "A"))
    reduced = np.empty((h // 5, w // 5, *src.shape[2:]), dtype=np.uint16)
    channels = 1 if src.ndim == 2 else 3
    if _dll.mc_box5_u16(src.ctypes.data, w, h, channels, reduced.ctypes.data) != 1:
        raise RuntimeError("mc_box5_u16 failed")

    return reduced
