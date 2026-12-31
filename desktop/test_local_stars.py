"""Regression cases for accepting and abstaining from local star corrections."""
from contextlib import contextmanager
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import local_stars


_SIZE = 1024
_SOURCE = Path("source.tif")
_TARGET = Path("base.tif")
_POLYGON = np.array([[484, 502], [542, 503], [541, 520], [485, 518]], dtype=float)
_CENTER = np.array([512., 512.])
_LINEAR = np.array([[1.002, -.001], [.001, .999]])
_SHIFT = np.array([4.1, -2.6])


def _mapped(points):
    return (points - _CENTER) @ _LINEAR.T + _CENTER + _SHIFT


def _stars(seed):
    return np.random.default_rng(seed).uniform(424, 601, size=(100, 2))


def _image(stars, noise_seed):
    rng = np.random.default_rng(noise_seed)
    pixels = rng.integers(795, 806, size=(_SIZE, _SIZE), dtype=np.uint16)
    for x, y in stars:
        a, b = int(x), int(y)
        cy, cx = np.mgrid[b-4:b+5, a-4:a+5]
        signal = rng.integers(850, 1850) * np.exp(-((cx - x)**2 + (cy - y)**2) / 3.)
        pixels[b-4:b+5, a-4:a+5] += signal.astype(np.uint16)
    return np.repeat(pixels[..., None], 3, axis=2)


def _region(polygon=_POLYGON, predicted=None, supported=False):
    if predicted is None:
        predicted = polygon + [39, -46]
    return dict(polygon=polygon.tolist(), predicted=predicted.tolist(), supported=supported)


def _check(first, second, regions, *, mask=None, cancelled=lambda: False):
    inputs = {_SOURCE: first, _TARGET: second}

    @contextmanager
    def read(path):
        yield inputs[path]

    with (patch.object(local_stars, "_size", side_effect=lambda path: inputs[path].shape[:2][::-1]),
          patch.object(local_stars, "_image", side_effect=read),
          patch.object(local_stars, "_read_mask", return_value=mask)):
        return local_stars.check_frame(_SOURCE, _TARGET, regions, cancelled)


class LocalStarChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stars = _stars(23)
        cls.source = _image(stars, 80)
        cls.target = _image(_mapped(stars), 81)

    def test_affine_correction_and_verification_are_per_region(self):
        miss = _region()
        unusable = _region(predicted=np.empty((0, 2)))
        accurate = _region(predicted=_mapped(_POLYGON), supported=True)
        conflict = _region(supported=True)
        corrected, invalid, verified, disagreed = _check(
            self.source, self.target, [miss, unusable, accurate, conflict])
        self.assertEqual(corrected["status"], "corrected")
        self.assertGreaterEqual(corrected["matches"], 8)
        self.assertLessEqual(corrected["p95"], 3)
        self.assertLessEqual(corrected["cross_px"], 3)
        matrix = np.asarray(corrected["matrix"])
        mapped = _POLYGON @ matrix[:2, :2].T + matrix[:2, 2]
        self.assertLess(np.linalg.norm(mapped - _mapped(_POLYGON), axis=1).max(), .5)
        self.assertEqual(verified["status"], "verified")
        self.assertLessEqual(verified["delta_px"], 3)
        self.assertEqual(invalid["status"], "uncertain")
        self.assertEqual(disagreed["status"], "uncertain")
        self.assertIsNone(verified["matrix"])
        self.assertIsNone(disagreed["matrix"])

    def test_static_landscape_and_unrelated_point_fields_abstain(self):
        stationary = _image(_stars(23), 82)
        unrelated = _image(_stars(350), 83)
        points = _stars(23)
        rotation = np.array([[.92, -.39], [.39, .92]])
        different_view = _image((points - _CENTER) @ rotation + _CENTER, 84)
        for target in (stationary, unrelated, different_view):
            with self.subTest(target=target.shape):
                result, = _check(self.source, target, [_region()])
                self.assertEqual(result["status"], "uncertain")
                self.assertIsNone(result["matrix"])

    def test_periodic_points_do_not_identify_a_unique_translation(self):
        y, x = np.mgrid[432:601:24, 432:601:24]
        repeated = np.column_stack((x.ravel(), y.ravel())).astype(float)
        first = _image(repeated, 134)
        second = _image(repeated + _SHIFT, 135)
        result, = _check(first, second, [_region()])
        self.assertEqual(result["status"], "uncertain")
        self.assertIsNone(result["matrix"])

    def test_distant_stars_do_not_support_the_polygon(self):
        polygon = _POLYGON + [0, -73]
        stars = np.random.default_rng(61).uniform([430, 488], [599, 601], size=(95, 2))
        first = _image(stars, 84)
        second = _image(_mapped(stars), 85)
        result, = _check(first, second, [_region(polygon)])
        self.assertEqual(result["status"], "uncertain")
        self.assertIsNone(result["matrix"])

    def test_mask_filters_all_points_outside_the_sky(self):
        region = _region()
        region["sky_mask"] = Path("landscape.png")
        mask = np.zeros((_SIZE, _SIZE), dtype=np.uint8)
        result, = _check(self.source, self.target, [region], mask=mask)
        self.assertEqual(result["status"], "uncertain")
        self.assertIsNone(result["matrix"])

    def test_different_pixel_grids_abstain(self):
        result, = _check(self.source, self.target[5:], [_region()])
        self.assertEqual(result["status"], "uncertain")
        self.assertIsNone(result["matrix"])

    def test_cancelled_operation_is_not_an_uncertain_result(self):
        checks = iter([False, False, False, True])
        with self.assertRaises(InterruptedError):
            _check(self.source, self.target, [_region()], cancelled=lambda: next(checks))


if __name__ == "__main__":
    unittest.main()
