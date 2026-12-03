"""Small-sample meteor delivery: untouched sky and normal straight-alpha composition."""
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import ImageCms
from PIL import Image
from io import BytesIO
import tifffile

from meteor_align.project import binding, signature
from meteor_align.stitch_meteor_layer import export
from meteor_align.target_sky import reviewed_mask
from meteor_align import target_sky, formal_meteor_export as formal
from meteor_align import stitch_meteor_layer as meteor_layer


class StitchLayerTest(unittest.TestCase):
    def test_confirmed_trail_only_and_exact_composite(self):
        self.check_confirmed_trail(None)

    def test_sky_fit_and_resampling_use_source_opacity(self):
        polygon = np.array([[16, 24], [50, 24], [50, 40], [16, 40]])
        rgba = np.full((64, 64, 4), 12000, np.uint16)
        rgba[..., 3] = 21845
        rgba[:, :30, :3] = 65535
        rgba[:, :30, 3] = 0
        rgba[30:33, 35:45, :3] = 42000
        signal, support = meteor_layer._sky_signal(rgba, polygon, False)
        self.assertFalse(signal[:, :30].any())
        self.assertFalse(support[:, :30].any())
        self.assertFalse(signal[25, 32].any())
        self.assertTrue((signal[31, 40] > 0).all())
        with patch.object(meteor_layer, 'forward', side_effect=lambda xy, _: xy):
            tiles = meteor_layer._resample(polygon, rgba, {'chart': {'kind': 0}}, None, None,
                                           False, (64, 64), lambda: False)
            coverage = np.zeros((64, 64))
            flux = np.zeros((64, 64, 3))
            for box, alpha, light in tiles:
                coverage[box], flux[box] = alpha, light
        self.assertFalse(flux[:, :29].any())
        self.assertFalse(coverage[:, :29].any())
        self.assertAlmostEqual(coverage[31, 40], 1/3, places=6)
        np.testing.assert_allclose(flux[31, 40], signal[31, 40] / 3, atol=1e-6)

    def test_astrometric_export_fits_sky_with_partial_source_opacity(self):
        from meteor_align import final_export

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            size = 192
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            base = out / 'base.tif'
            source = out / 'meteor.tif'
            background = np.full((size, size, 3), 16000, np.uint16)
            tifffile.imwrite(base, background, photometric='rgb', iccprofile=profile)
            rgba = np.full((size, size, 4), 12000, np.uint16)
            rgba[..., 3] = 21845
            rgba[90:94, 50:140, :3] = 36000
            rgba[:, 94:99, 3] = 0
            camera = SimpleNamespace(image_width_px=size, image_height_px=size,
                                     camera_calibration_profile=SimpleNamespace(base_projection_type='rectilinear'))
            mapping = SimpleNamespace(source=camera, target=camera, forward=np.asarray, inverse=np.asarray)
            project = dict(reference=str(base), reference_astrometry={}, sources=[
                dict(id='meteor', path=str(source), polygons=[[[50, 85], [140, 85], [140, 98], [50, 98]]],
                     feather_px=0)])
            for tag in ('assocalpha', 'unassalpha'):
                stored = rgba.copy()
                if tag == 'assocalpha':
                    stored[..., :3] = np.rint(stored[..., :3] * (rgba[..., 3:] / 65535))
                stored[:, 94:99, :3] = 65535
                tifffile.imwrite(source, stored, photometric='rgb', iccprofile=profile, extrasamples=tag)
                with patch.object(final_export, 'mapping_factory', return_value=lambda _: mapping), \
                     patch('meteor_align.astrometry.bound_model', return_value=camera), \
                     patch('meteor_align.meteor_coverage.inspect_canvas', return_value={'blocked': False}), \
                     patch('meteor_align.meteor_coverage.summary', return_value=''):
                    result = final_export.export_final(project, out / tag, background=True)
                layer = tifffile.imread(result['files'][1])
                self.assertEqual(result['selection_coverage'], {'blocked': False})
                self.assertGreaterEqual(result['sources'][0]['background']['sample_cells'], 20)
                self.assertEqual(layer[91, 80, 3], 21845)
                self.assertFalse(layer[:, 94:99].any())

    def test_transparent_sources_in_layer_and_formal_export(self):
        for alpha_type in ('unassalpha', 'assocalpha'):
            with self.subTest(alpha_type=alpha_type):
                self.check_confirmed_trail(alpha_type)

    def check_confirmed_trail(self, alpha_type):
        root = Path(os.getenv("METEORCRAFT_TEST_CACHE_ROOT", ".cache/meteor-layer-tests"))
        root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=root) as folder:
            out = Path(folder).resolve()
            source, target, pto = out/"photo.tif", out/"base.tif", out/"geometry.pto"
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            def write(path, rgb):
                tifffile.imwrite(path,rgb,photometric="rgb",iccprofile=profile)
            base = np.full((64,64,3),18000,np.uint16)
            photo = np.full_like(base,28000)
            photo[30:33,18:46] = 48000
            if alpha_type:
                alpha = np.full(photo.shape[:2], 32768, np.uint16)
                alpha[:, :10] = 0
                alpha[:, 36:42] = 0
                if alpha_type == 'assocalpha':
                    photo = np.rint(photo * (alpha[..., None] / 65535)).astype(np.uint16)
                photo[alpha == 0] = 65535
                tifffile.imwrite(source, np.dstack((photo, alpha)), photometric='rgb',
                                 extrasamples=alpha_type, iccprofile=profile)
            else:
                write(source,photo)
            write(target,base)
            pto.write_text("test",encoding="utf8")
            geometry = signature(pto)
            candidate = dict(source=[[16,28],[47,28],[47,34],[16,34]],decision="rejected")
            chart = dict(size=[64,64],center=[31.5,31.5],scale=40,kind=0)
            camera = dict(size=[64,64],focal=40,params=[0]*8,kind="rectilinear",orientation=np.eye(3).tolist())
            model = dict(chart=chart,camera=camera,geometry_signature=geometry,candidates=[candidate])
            row = dict(id="meteor",usage="meteor",path=str(source),binding=binding(source,target),stitch_alignment=model)
            record = dict(image=str(target),image_signature=signature(target),flavor="desktop_stitch",
                          size=[64,64],stitch_geometry={"pto":geometry})
            project = dict(reference=str(target),sources=[row],meteorcraft_ui=dict(selected_reference=record))
            sky = np.full((64,64), 255, np.uint8)
            sky[:,19:26] = 0
            png = BytesIO()
            Image.fromarray(sky).save(png, format="PNG")
            project["meteorcraft_ui"]["target_sky_mask"] = reviewed_mask(record, png.getvalue())
            with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[geometry])):
                with self.assertRaisesRegex(ValueError,"至少一个"):
                    export(project,out)
                candidate["decision"]="accepted"
                result=export(project,out)
            layer=tifffile.imread(result/"流星透明层.tif")
            combined=tifffile.imread(result/"流星合成图.tif")
            active=layer[...,3]>0
            self.assertTrue(active[31,32])
            if alpha_type:
                self.assertFalse(active[:, 37:41].any())
            self.assertFalse(active[:,19:26].any())
            self.assertFalse(active[:28].any())
            self.assertFalse(active[35:].any())
            np.testing.assert_array_equal(combined[~active,:3],base[~active])
            alpha=layer[...,3:4].astype(np.float64)/65535
            recomposed=np.rint(base*(1-alpha)+layer[...,:3]*alpha)
            np.testing.assert_array_equal(combined[...,:3],recomposed)

            # Exercise the actual strip writer at the same pixel grid.
            composition = (b'p f0 w64 h64 v60 S0,64,0,64\n' +
                           b'# meteorcraft-render {"bounds":[[0,0],[63,63]],"layers":[],"wrap":false}\n')
            rgba = np.dstack((base, np.full(base.shape[:2],65535,np.uint16)))
            formal_base = out/"formal-base.tif"
            tifffile.imwrite(formal_base,rgba,photometric="rgb",extrasamples="unassalpha",
                             compression="lzw",iccprofile=profile,rowsperstrip=8)
            # JSON round trip checks the reviewed matte travels with the project.
            restored = json.loads(json.dumps(project))
            plan = formal.PairPlan(composition, (64,64), chart, [], [],
                                   [(source, model, [candidate["source"]])], target_sky.load_mask(restored))
            for blocked in (False, True):
                if blocked:
                    plan.sky = np.zeros_like(sky)
                stage = out/f"formal-{blocked}"
                stage.mkdir()
                formal.write_pair(formal_base,plan,{"percent":100},out,stage,lambda _:None,lambda:False)
                np.testing.assert_array_equal(tifffile.imread(stage/"流星合成图.tif"), rgba if blocked else combined)
                np.testing.assert_array_equal(tifffile.imread(stage/"流星透明层.tif"),
                                              np.zeros_like(layer) if blocked else layer)
            restored["meteorcraft_ui"]["selected_reference"]["stitch_geometry"]["pto"][1] += 1
            with self.assertRaisesRegex(ValueError,"这版底图"):
                target_sky.load_mask(restored)

            from meteor_align.stitch_meteor_layer import preview_composite
            from meteor_align.display_color import display_pixels
            with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[geometry])):
                transparent = preview_composite(project, lambda: False, layer_only=True)
            np.testing.assert_array_equal(transparent, display_pixels(layer, False, profile))
            project["meteorcraft_ui"]["target_sky_mask"] = target_sky.automatic_mask(
                record, np.zeros_like(sky), np.zeros_like(sky))
            occluded = []
            with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[geometry])):
                preview_composite(project,lambda:False,occluded=occluded)
            self.assertEqual(occluded,["meteor · 流星"])
            self.assertEqual(candidate["decision"],"accepted")


    def test_projection_clips_crossing_and_skips_disjoint(self):
        from meteor_align.stitch_meteor_layer import projected_box
        with patch("meteor_align.stitch_meteor_layer.forward", side_effect=lambda points, _: points):
            size = (64, 64)
            model = {"chart": {"kind": 0}}
            crossing = [[-10, 20], [75, 20], [75, 30], [-10, 30]]
            low, high = projected_box(crossing, model, size)
            self.assertEqual((low[0], high[0]), (0, 64))
            for polygon in (
                [[-20, 12], [-8, 12], [-8, 20], [-20, 20]],
                [[-10, 4], [4, -10], [4, -8], [-8, 4]],
                [[-.5, 10], [-.5, 20], [-5, 20], [-5, 10]],
            ):
                low, high = projected_box(polygon, model, size)
                np.testing.assert_array_equal(low, high)
        for coordinate in (np.nan, -100.0):
            with patch("meteor_align.stitch_meteor_layer.forward",
                       side_effect=lambda points, _: np.full_like(points, coordinate)):
                with self.assertRaisesRegex(ValueError, "投影奇点"):
                    projected_box([[1, 1], [2, 2], [3, 1]], model, size)

        # A stereographic antipode inside the selection may map its entire *boundary* off canvas.
        camera = dict(size=[64,64], focal=40, params=[0]*8, kind="rectilinear",
                      orientation=np.diag([-1,1,-1]).tolist())
        chart = dict(kind=4, scale=20, center=[-720,32], size=[64,64])
        with self.assertRaisesRegex(ValueError, "投影奇点"):
            projected_box([[17,28],[47,28],[47,35],[17,35]], dict(camera=camera,chart=chart), size)

    def test_reframing_rechecks_canvas_without_changing_decisions(self):
        from meteor_align.geometry_migration import _track_candidates
        from meteor_align.stitch_meteor_layer import projected_box
        candidate = dict(source=[[16,28],[47,28],[47,34],[16,34]], decision="accepted")
        model = dict(camera=dict(size=[64,64],focal=40,params=[0]*8,kind="rectilinear",
                                 orientation=np.eye(3).tolist()), candidates=[candidate])
        for center, on_canvas in ((11.5, True), (-25, False), (31.5, True)):
            model["chart"] = dict(size=[64,64], center=[center,31.5], scale=40, kind=0)
            _track_candidates(model, np.ones((64,64), bool))
            low, high = projected_box(candidate["source"], model, (64,64))
            self.assertEqual(bool(np.all(high > low)), on_canvas)
            self.assertEqual(candidate["decision"], "accepted")

    def test_preview_and_formal_export_preserve_only_visible_sky(self):
        from meteor_align.stitch_meteor_layer import preview_composite
        from meteor_align.meteor_viewport import MeteorViewportSource
        from meteor_align.display_color import display_pixels
        with TemporaryDirectory() as folder:
            out = Path(folder).resolve()
            source, target, pto = out/"photo.tif", out/"base.tif", out/"geometry.pto"
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            base = np.full((64,64,4),18000,np.uint16)
            base[...,3] = 65535
            base[:, 3, 3] = 0
            base[:, 4, 3] = 32768
            photo = np.full((64,64,3),10000,np.uint16)
            photo[30:33,17:46] = 50000
            tifffile.imwrite(source, photo, photometric="rgb", iccprofile=profile)
            tifffile.imwrite(target, base, photometric="rgb", extrasamples="unassalpha",
                             compression="lzw", iccprofile=profile, rowsperstrip=8)
            composition = (b'p f0 w64 h64 v60 S0,64,0,64\n'
                           b'# meteorcraft-render {"bounds":[[0,0],[63,63]],"layers":[],"wrap":false}\n')
            pto.write_bytes(composition)
            stamp = signature(pto)
            chart = dict(size=[64,64],center=[11.5,31.5],scale=40,kind=0)
            camera = dict(size=[64,64],focal=40,params=[0]*8,kind="rectilinear",orientation=np.eye(3).tolist())
            cross = dict(id="edge", decision="accepted", source=[[16,28],[47,28],[47,34],[16,34]])
            outside = dict(id="outside", decision="accepted", source=[[2,25],[9,25],[9,32],[2,32]])
            model = dict(chart=chart,camera=camera,geometry_signature=stamp,candidates=[outside,cross])
            row = dict(id="meteor",usage="meteor",path=str(source),binding=binding(source,target),stitch_alignment=model)
            record = dict(image=str(target),image_signature=signature(target),flavor="desktop_stitch",
                          size=[64,64],stitch_geometry={"pto":stamp})
            sky = np.full((64,64), 255, np.uint8)
            sky[:, 7:12] = 0
            mask = target_sky.automatic_mask(record, sky, np.zeros_like(sky))
            project = dict(reference=str(target),sources=[row],
                           meteorcraft_ui=dict(selected_reference=record,target_sky_mask=mask))
            sliver = dict(id="sliver", decision="accepted",
                          source=[[5,27],[19.51,27],[19.51,34],[5,34]])
            dark = dict(id="dark-edge", decision="accepted",
                        source=[[5,12],[25,12],[25,17],[5,17]])
            ground = dict(id="ground", decision="accepted",
                          source=[[28,12],[30,12],[30,17],[28,17]])
            for case, candidates in enumerate(([outside,cross], [outside], [outside,sliver], [outside,dark],
                                                [outside,ground])):
                model["candidates"] = candidates
                exclusions = []
                with patch("meteor_align.stitch_meteor_layer.geometry",return_value=(chart,pto,[stamp])):
                    preview = preview_composite(project, lambda:False, outside=exclusions)
                self.assertEqual(exclusions, ["meteor · outside"])
                self.assertTrue(all(c["decision"] == "accepted" for c in candidates))
                stage = out/f"formal-{case}"
                stage.mkdir()
                plan = formal.PairPlan(composition, (64,64), chart, [], [],
                                       [(source, model, [c["source"] for c in candidates])], sky)
                formal.write_pair(target,plan,{"percent":100},out,stage,lambda _:None,lambda:False)
                layer = tifffile.imread(stage/"流星透明层.tif")
                composite = tifffile.imread(stage/"流星合成图.tif")
                np.testing.assert_array_equal(preview, display_pixels(composite, False, profile))
                # Supply the known panorama tile; exercise the actual HD meteor compositor on a viewport ROI.
                seams = Mock()
                seams.renderer.return_value = SimpleNamespace()
                with patch.object(formal, "geometry", return_value=(chart,pto,[stamp,signature(target)])):
                    for layer_only in (False, True):
                        viewport = MeteorViewportSource(project, preview_seams=seams, layer_only=layer_only)
                        renderer = viewport.renderer(composition, (64,64), [target])
                        bounds = (0, 27, 22, 37)
                        actual = renderer.composite_window(base[27:37,:22], bounds, profile, lambda: False)
                        expected = layer if layer_only else composite
                        np.testing.assert_array_equal(actual, display_pixels(expected[27:37,:22], False, profile))
                if cross in candidates:
                    self.assertGreater(layer[31,0,3], 0)
                    self.assertGreater(layer[31,16,3], 0)
                    self.assertFalse(layer[:,7:12,3].any())
                    self.assertFalse(layer[:,3:5,3].any())
                    np.testing.assert_array_equal(composite[:,3:5], base[:,3:5])
                else:
                    self.assertFalse(layer.any())
                    np.testing.assert_array_equal(composite, base)

            # Bind a native 2x gain plane to this cropped panorama, then compare three independent outputs.
            from meteor_align.ha_adoption import reference_binding
            native = np.zeros((128, 128), np.uint16)
            native[36:88, 16:78] = 32000
            plane = out / "gain.tif"
            tifffile.imwrite(plane, native)
            pitch, offset = target_sky.coordinates(composition, (128,128))
            effect = dict(plane=signature(plane), size=[128,128], grid=[pitch, list(offset)],
                          reference=reference_binding(record))
            project["meteorcraft_ui"]["ha_adoption"] = effect
            model["candidates"] = [cross]
            plan = formal.PairPlan(composition, (64,64), chart, [], [],
                                   [(source, model, [cross["source"]])], sky, ha_effect=effect)
            stage = out/"ha"
            stage.mkdir()
            formal.write_pair(target, plan, {"percent":100}, out, stage, lambda _:None, lambda:False, include_base=True)
            enhanced = tifffile.imread(stage/"全景底图.tif")
            composite = tifffile.imread(stage/"流星合成图.tif")
            layer = tifffile.imread(stage/"流星透明层.tif")
            self.assertGreater(enhanced[23,30,0], base[23,30,0])
            np.testing.assert_array_equal(layer, tifffile.imread(out/"formal-0"/"流星透明层.tif"))
            np.testing.assert_array_equal(np.rint(enhanced[...,:3]*(1-layer[...,3:]/65535) +
                                                  layer[...,:3]*(layer[...,3:]/65535)), composite[...,:3])
            with patch("meteor_align.stitch_meteor_layer.geometry", return_value=(chart,pto,[stamp])):
                np.testing.assert_array_equal(preview_composite(project, lambda:False), display_pixels(composite,False,profile))
            with patch.object(formal, "geometry", return_value=(chart,pto,[stamp,signature(target)])):
                viewport = MeteorViewportSource(project, preview_seams=seams)
                renderer = viewport.renderer(composition, (64,64), [target])
                actual = renderer.composite_window(base[19:39,7:41], (7,19,41,39), profile, lambda:False)
                np.testing.assert_array_equal(actual, display_pixels(composite[19:39,7:41],False,profile))


class LongitudeSeamTest(unittest.TestCase):
    def setUp(self):
        self.size = (128, 64)
        self.chart = dict(size=list(self.size), center=[63.5, 31.5], scale=128/(2*np.pi), kind=2)
        self.camera = dict(size=[64, 64], focal=32, params=[0]*8, kind="rectilinear",
                           orientation=np.diag([-1, 1, -1]).tolist())
        self.polygon = [[11, 26], [51, 26], [51, 38], [11, 38]]
        self.candidate = dict(source=self.polygon, decision="accepted")
        self.model = dict(camera=self.camera, chart=self.chart, candidates=[self.candidate])
        self.photo = np.full((64, 64, 3), 10000, np.uint16)
        self.photo[29:34, 13:51] = np.linspace(42000, 56000, 38, dtype=np.uint16)[None, :, None]

    def test_bounds_clipping_review_and_migration(self):
        from meteor_align.geometry_migration import _track_candidates
        size = self.size
        for kind in (1, 2, 5):
            with self.subTest(kind=kind):
                self.chart["kind"] = kind
                boxes, clipped = meteor_layer.projected_regions(self.polygon, self.model, size)
                self.assertFalse(clipped)
                (left, left_end), (right, right_end) = boxes
                self.assertEqual((left[0], right_end[0]), (0, size[0]))
                self.assertLess(left_end[0], 32)
                self.assertGreater(right[0], 96)
                low, high = meteor_layer.projected_box(self.polygon, self.model, size)
                np.testing.assert_array_equal(low, np.minimum(left, right))
                np.testing.assert_array_equal(high, np.maximum(left_end, right_end))
                # Narrower or shorter canvases genuinely cut the track.
                for crop in ((120, 64), (128, 32)):
                    pieces, clipped = meteor_layer.projected_regions(self.polygon, self.model, crop)
                    self.assertTrue(clipped)
                    self.assertTrue(pieces)
                _track_candidates(self.model, np.ones(size[::-1], bool))
                self.assertEqual(self.candidate["decision"], "accepted")
                np.testing.assert_array_equal(self.candidate["target"], meteor_layer.forward(self.polygon, self.model))

        project = dict(sources=[dict(usage="meteor", id="M", stitch_alignment=self.model)])
        flags = np.zeros(size[::-1], np.uint8)
        flags[:, 64] = 255
        self.assertEqual(target_sky.review_regions(project, flags), [])
        for column, index in ((0, 0), (-1, 1)):
            flags[:, column] = 255
            low, high = boxes[index]
            self.assertEqual(target_sky.review_regions(project, flags), [("M", (*low, *high))])
            flags[:, column] = 0

    def test_polar_singularity(self):
        for sign in (-1, 1):
            self.camera["orientation"] = [[1, 0, 0], [0, 0, -sign], [0, sign, 0]]
            with self.assertRaisesRegex(ValueError, "选区经过投影奇点"):
                meteor_layer.projected_regions(self.polygon, self.model, self.size)

    def test_seam_samples_equal_the_same_track_on_the_central_meridian(self):
        def sample(model):
            signal = np.zeros((*self.size[::-1], 4), np.float32)
            for area, alpha, flux in meteor_layer._resample(
                    self.polygon, self.photo, model, None, None, False, self.size, lambda: False):
                signal[area] = np.dstack((alpha, flux))
            return signal

        for kind in (1, 2, 5):
            with self.subTest(kind=kind):
                self.chart["kind"] = kind
                central = dict(self.model, camera=dict(self.camera, orientation=np.eye(3).tolist()))
                expected = np.roll(sample(central), self.size[0]//2, axis=1)
                self.assertTrue(expected[31, [0, -1], 1].all())
                np.testing.assert_array_equal(sample(self.model), expected)

    def test_delivery_on_both_edges(self):
        for external in (False, True):
            with self.subTest(external=external), TemporaryDirectory() as folder:
                self._verify_delivery(Path(folder).resolve(), external)

    def _verify_delivery(self, folder, external):
        from meteor_align.display_color import display_pixels
        from meteor_align.meteor_viewport import MeteorViewportSource
        from meteor_align.stitch_meteor import geometry

        size = self.size
        photo, target = folder/"meteor.tif", folder/"base.tif"
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        base = np.full((*size[::-1], 4), 18000, np.uint16)
        base[..., 3] = 65535
        tifffile.imwrite(photo, self.photo, photometric="rgb", iccprofile=profile)
        tifffile.imwrite(target, base, photometric="rgb", extrasamples="unassalpha", iccprofile=profile,
                         compression="lzw", tile=(16, 32))
        record = dict(image=str(target), image_signature=signature(target), size=list(size))
        if external:
            chart = dict(self.chart, pose=np.eye(3).tolist(), image_signature=signature(target),
                         verification=dict(training_stars=24, holdout_stars=6, holdout_median_px=.1, holdout_p95_px=.2))
            record.update(flavor="external", external_chart=chart)
        else:
            pto = folder/"panorama.pto"
            pto.write_bytes(b'p f2 w128 h64 v360\ni w64 h64 f0 v60 n"meteor.tif"\n'
                            b'# meteorcraft-render {"bounds":[[0,0],[127,63]],"layers":[[64,64]],"wrap":true}\n')
            record.update(flavor="desktop_stitch", stitch_geometry=dict(pto=signature(pto), sources=[signature(photo)]))
        chart, _, deps = geometry(record)
        model = dict(self.model, chart=chart, geometry_signature=deps[0])
        if external:
            model["correction"] = [[.25, .14], [.004, -.006], [0, .03], [0, 0], [.01, 0], [0, 0]]
        row = dict(id="M", usage="meteor", path=str(photo), binding=binding(photo, target), stitch_alignment=model)
        sky = np.full(size[::-1], 255, np.uint8)
        project = dict(reference=str(target), sources=[row], meteorcraft_ui=dict(
            selected_reference=record, target_sky_mask=target_sky.reviewed_mask(record, target_sky.png_bytes(sky))))

        inverse = meteor_layer._inverse
        def edge_inverse(points, *args, **kwargs):
            self.assertFalse(np.any((points[:, 0] >= 32) & (points[:, 0] < 96)))
            return inverse(points, *args, **kwargs)

        with patch.object(meteor_layer, "_inverse", side_effect=edge_inverse):
            output = export(project, folder)
            plan = formal.reviewed_plan(project)
            plan.native_size = size
            if not external:
                boxes, _ = meteor_layer.projected_regions(self.polygon, model, size)
                with patch.object(formal.stitch, "export_requirements", return_value=(0, 0)):
                    work, _ = formal.requirements(plan, {"percent": 100, "bits": 16})
                self.assertEqual(work, 16 * sum(np.prod(high-low) for low, high in boxes))
            formal.write_pair(target, plan, {"percent": 100}, folder, folder, lambda _: None, lambda: False)
            seams = Mock()
            seams.renderer.return_value = SimpleNamespace()
            for layer_only, filename in ((True, "流星透明层.tif"), (False, "流星合成图.tif")):
                pixels = tifffile.imread(output/filename)
                with tifffile.TiffFile(folder/filename) as tif:
                    self.assertTrue(tif.is_bigtiff)
                    np.testing.assert_array_equal(tif.asarray(), pixels)
                unchanged = np.zeros_like(base) if layer_only else base
                np.testing.assert_array_equal(pixels[:, 32:96], unchanged[:, 32:96])
                self.assertTrue((pixels[31, [0, -1], 0] > 18000).all())
                display = display_pixels(pixels, False, profile)
                preview = meteor_layer.preview_composite(project, lambda: False, layer_only=layer_only)
                np.testing.assert_array_equal(preview, display)
                viewport = MeteorViewportSource(project, native_size=size, preview_seams=seams, layer_only=layer_only)
                renderer = viewport.renderer(*viewport.context)
                for left, right in ((0, 7), (122, 128), (60, 68)):
                    bounds = (left, 28, right, 35)
                    area = np.s_[28:35, left:right]
                    if external:
                        _, actual = renderer.render(folder, bounds, lambda: False)
                    else:
                        actual = renderer.composite_window(base[area], bounds, profile, lambda: False)
                    np.testing.assert_array_equal(actual, display[area])
