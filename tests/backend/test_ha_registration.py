"""Independent star validation on the real TIFF coordinate grids."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from meteor_align import ha_registration as registration
from meteor_align.stitch_meteor import forward


def stars(size, points, flux, rng):
    width, height = size
    image = np.zeros((height, width), np.float32)
    for (x, y), amplitude in zip(points, flux):
        ix, iy = round(x), round(y)
        if 4 <= ix < width-4 and 4 <= iy < height-4:
            yy, xx = np.mgrid[iy-4:iy+5,ix-4:ix+5]
            image[iy-4:iy+5,ix-4:ix+5] += amplitude*np.exp(-((xx-x)**2+(yy-y)**2)/2.8)
    return (np.clip(image+rng.normal(120, 5, image.shape), 0, 65535)).astype(np.uint16)


class HaRegistration(unittest.TestCase):
    def test_star_measurement_cache_checks_content_even_with_preserved_timestamp(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {
            'METEOR_CACHE_ROOT': str(Path(temp)/'cache'), 'METEOR_CONFIG_HOME': str(Path(temp)/'config')
        }):
            path = Path(temp)/'sample.tif'
            tifffile.imwrite(path, np.zeros((16, 16), dtype=np.uint16))
            stat = path.stat()
            def measure(pixels, cancelled, limit):
                return np.array([[float(pixels[0, 0]), 5.]])
            with patch.object(registration, '_catalog', side_effect=measure) as catalog:
                def read():
                    return registration._measured_catalog(path, (16, 16), 'ha', lambda: False)
                np.testing.assert_equal(read(), [[0., 5.]])
                np.testing.assert_equal(read(), [[0., 5.]])
                self.assertEqual(catalog.call_count, 1)
                tifffile.imwrite(path, np.ones((16, 16), dtype=np.uint16))
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                np.testing.assert_equal(read(), [[1., 5.]])
                self.assertEqual(catalog.call_count, 2)

    def test_process_start_failure_retries_serial_measurements_and_honors_cancellation(self):
        plane = np.broadcast_to(np.uint16(0), (4096, 4096))
        with patch.object(registration, 'workers', return_value=2), \
                patch.object(registration, 'ProcessPoolExecutor', side_effect=PermissionError), \
                patch.object(registration, 'native_star_tile', return_value=None) as measure:
            found = registration._catalog(plane, lambda: False, 1600)
            self.assertEqual(found.shape, (0, 2))
            self.assertEqual(measure.call_count, 16)
            with self.assertRaises(InterruptedError):
                registration._catalog(plane, lambda: True, 1600)

    def test_catalog_precision_is_checked_after_local_refinement(self):
        # This small frame provides no independent windows for local refinement.
        # Only a catalog solution that passes at native pitch may be used directly.
        chart = dict(kind=0, center=[160, 128], scale=300., size=[320, 256])
        camera = dict(size=[320, 256], kind='rectilinear', focal=300.,
                      params=[0]*8, orientation=np.eye(3).tolist())
        sphere = dict(chart=chart, camera=camera, holdout=[
            dict(source=p) for p in ([30, 30], [280, 30], [280, 210], [30, 210], [150, 125])])
        metrics = dict(holdout_stars=5, holdout_median_px=.25, holdout_p95_px=.5)
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/'ha.tif'
            tifffile.imwrite(src, np.zeros((256, 320), np.uint16))
            target = registration._Target(src, (1280, 1024), {}, chart, pitch=.25, field=object())
            with patch.object(registration.stitch_meteor, 'solve', return_value=(sphere, metrics)), \
                    patch.object(registration.stitch_meteor, 'geometry', return_value=None):
                _, accepted = registration.register(src, target)
                self.assertEqual(accepted['holdout_p95_px'], 2.)
                metrics['holdout_p95_px'] = 1.
                # Four native pixels exceeds the gate. Image matching also lacks stars.
                with self.assertRaisesRegex(ValueError, '可辨星点不足'):
                    registration.register(src, target)
                # The same catalog solution can still guide a successful local fit.
                local = ({'kind': 'local_warp'}, {'holdout_p95_px': 1.6})
                with patch.object(registration, '_refine', return_value=local):
                    self.assertIs(registration.register(src, target), local)

    def test_nearby_seeds_require_matching_star_identities(self):
        # Two slightly different coarse maps can lead back to the same stars.
        # A double exposure gives both maps real support at different star positions.
        rng = np.random.default_rng(216)
        size = (1550, 1200)
        points = rng.uniform((15, 15), (1535, 1185), (2800, 2))
        flux = rng.uniform(1600, 24000, len(points))
        photo = stars(size, points, flux, rng)
        reference = np.zeros((1400, 1750), dtype=np.uint16)
        reference[90:1290, 70:1620] = photo
        coarse = np.array([[1., 0., 70.], [0., 1., 90.], [0., 0., 1.]])
        near = coarse.copy()
        with TemporaryDirectory() as temp:
            src, base = Path(temp) / 'ha.tif', Path(temp) / 'base.tif'
            tifffile.imwrite(src, photo)
            def select():
                tifffile.imwrite(base, np.repeat(reference[..., None], 3, axis=2), photometric='rgb')
                return registration._select_verified_seed(
                    [coarse, near], src, registration.prepare_target(base),
                    points[::6], size, lambda: False)
            near[0, 2] += 10.
            _, (a, b, aa, bb) = select()
            self.assertGreater(len(a), 20)
            self.assertGreater(len(aa), 5)
            errors = np.linalg.norm(np.vstack((b-a, bb-aa)) - [70., 90.], axis=1)
            self.assertLess(np.percentile(errors, 95), 1.)
            near[0, 2] = 135.
            reference[90:1290, 135:1685] = np.maximum(reference[90:1290, 135:1685], photo)
            with self.assertRaisesRegex(ValueError, "多个可能"):
                select()

    def test_repeated_constellation_needs_manual_disambiguation(self):
        stars_xy = np.random.default_rng(24).uniform([40,40],[360,300],(72,2))
        target = registration._Target(None, (1200,500))
        target.stars = np.vstack((stars_xy+[80,50], stars_xy+[620,55]))
        candidates = registration._seed_candidates(stars_xy, target, lambda: False)
        self.assertEqual(len(candidates), 2)
        with self.assertRaisesRegex(ValueError, "多个可能"):
            registration._select_verified_seed(candidates, None, target, stars_xy, (400, 340), lambda: False)

    def test_rotated_narrow_red_crop_with_distractors_on_external_panorama(self):
        rng = np.random.default_rng(12)
        size = [400, 340]
        points = rng.uniform([22, 22], [375, 312], (110, 2))
        rot = cv2.getRotationMatrix2D((0, 0), 28, 1.23)[:, :2]
        target = points @ rot.T + [450, 280]
        target[:, 1] += 2*((points[:, 0]-200)/200)**2
        field_size = [1300, 720]
        extras = rng.uniform([20,20], [1280,700], (550,2))
        flux = rng.uniform(3000, 32000, len(points))
        base = stars(field_size, np.vstack((target, extras)), np.r_[flux,rng.uniform(3000,32000,len(extras))], rng)
        red = stars(size, points, flux, rng)
        wrong = stars(size, rng.uniform([20,20],[380,320],(180,2)), np.full(180, 40000), rng)
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            reference, source = directory/'base.tif', directory/'red.tif'
            tifffile.imwrite(reference, np.repeat(base[...,None], 3, axis=2), photometric='rgb')
            alpha = np.full(red.shape, 32768, np.uint16)
            alpha[:12] = 0
            rgb = np.stack((red, wrong, wrong), axis=2)
            stored = np.rint(rgb * (alpha[..., None] / 65535)).astype(np.uint16)
            for data, photometric, extras in ((rgb, 'rgb', ()),
                                              (np.dstack((stored[..., 0], alpha)), 'minisblack', (1,)),
                                              (np.dstack((stored, alpha)), 'rgb', (1,))):
                tifffile.imwrite(source, data, photometric=photometric, extrasamples=extras)
                model, metrics = registration.register(source, registration.prepare_target(reference))
                mapped = np.stack(registration.inverse_map(model, target[:,0], target[:,1]), axis=1)
                self.assertGreaterEqual(metrics['holdout_stars'], 5)
                self.assertLess(np.percentile(np.linalg.norm(mapped-points, axis=1),95), 1.)
            # Geometry is rectilinear in this fixture. With no astrometric catalog,
            # native measured stars still fit a camera on the adopted PTO chart.
            target_geometry = registration.prepare_target(reference)
            target_geometry.record = {}
            target_geometry.chart = dict(kind=0, center=[700,350], scale=2200., size=field_size)
            with patch.object(registration.stitch_meteor, "prepare", side_effect=ValueError("无星表")), \
                    patch.object(registration.stitch_meteor, "geometry", return_value=None):
                model, metrics = registration.register(source, target_geometry)
            self.assertEqual(metrics['method'], 'project_relative_stars')
            self.assertEqual(model['kind'], 'sphere')
            tifffile.imwrite(source, np.zeros((340,400), np.uint16))
            with self.assertRaisesRegex(ValueError, "星点不足"):
                registration.register(source, registration.prepare_target(reference))

    def test_native_project_manual_spherical_block_and_bad_pairs(self):
        rng = np.random.default_rng(4)
        chart = dict(kind=4, center=[330.5, 190.5], scale=250., size=[700, 410])
        camera = dict(size=[420,300], kind="rectilinear", focal=200., params=[0]*8,
                      orientation=np.eye(3).tolist())
        points = np.stack(np.meshgrid(np.linspace(20,400,9), np.linspace(20,280,5)), axis=-1).reshape(-1,2)
        points += rng.uniform(-4,4, points.shape)
        observed = forward(points,dict(camera=camera, chart=chart))
        pitch, offset = .25, np.array([.15,-.48])
        native = (observed-offset)/pitch
        pairs = [dict(source=a.tolist(),target=b.tolist()) for a,b in zip(points,native)]
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/'gray.tif'
            tifffile.imwrite(src, np.zeros((300,420),np.uint16))
            target = registration._Target(Path(tmp)/'native.tif', (2800,1640), {}, chart, pitch, tuple(offset))
            model, metrics = registration.register(src,target,pairs=pairs)
            sx, sy = registration.inverse_map(model,native[:,0].reshape(5,9),native[:,1].reshape(5,9))
            np.testing.assert_allclose(np.column_stack((sx.ravel(),sy.ravel())),points,atol=.02)
            self.assertLess(metrics['holdout_p95_px'], .02)
            pairs[1]['source'] = pairs[0]['source']
            with self.assertRaisesRegex(ValueError, '过近'):
                registration.register(src,target,pairs=pairs)


if __name__ == '__main__':
    unittest.main()
