"""Cloud attenuation on a finished panorama, independent of meteor decisions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import auto_target_sky as auto, cloud_occlusion as cloud, target_sky as sky
from meteor_align import desktop_framing as framing
from meteor_align import formal_meteor_export as formal, project, stitch_meteor
from meteor_align.display_color import display_pixels
from meteor_align.meteor_viewport import MeteorViewportSource
from meteor_align.panorama_output import normalize
from meteor_align.stitch_meteor_layer import preview_composite


def running():
    return False


def _field(width=512, height=256):
    """A diffuse cloud interrupting a uniform star field and a foreground strip."""
    rand = np.random.default_rng(14)
    y, x = np.indices((height, width))
    stars = (rand.random(x.shape) < .04) * 150
    sky_rgb = np.array([42, 47, 58]) + stars[..., None]
    bank = np.clip((38 - np.abs(x - width/2))/19, 0, 1)[..., None]
    pixels = np.uint16((sky_rgb*(1-bank) + bank*[118, 98, 69])*257)
    terrain = np.uint8(y < height-28)*255
    pixels[terrain == 0] = 3500
    return pixels, terrain


class CloudTests(unittest.TestCase):
    def test_full_turn_has_cloud_on_both_sides_of_the_cut(self):
        image, ground = _field(512, 208)
        for kind in (1, 2, 5):
            with self.subTest(kind=kind):
                chart = dict(kind=kind, size=[512, 208], center=[255.5, 103.5], scale=512/(2*np.pi))
                t = cloud.transmission(np.roll(image, 256, axis=1), ground.astype('f')/255, chart, running)
                self.assertLess(max(t[80, 0], t[80, -1]), .6)
                self.assertLess(abs(t[80, 0]-t[80, -1]), .04)
                self.assertGreater(t[80, 120], .95)

    def test_new_frame_samples_the_projected_cloud_not_old_pixel_positions(self):
        image, ground = _field()
        rgba = np.dstack((image, np.full(ground.shape, 65535, np.uint16)))
        stars = [[80., 90.], [256., 90.], [400., 90.]]
        for kind in (0, 1, 2, 4, 5, 6):
            with self.subTest(kind=kind):
                raw = (f'p f{kind} w512 h256 v100\ni f0\n'.encode() +
                       b'# meteorcraft-render {"bounds":[[0,0],[511,255]],"layers":[[512,256]],"wrap":false}\n')
                values = dict(framing.DEFAULT, pitch=5., roll=-6., rotation=17.)
                spec = framing.make_spec(raw, (2048, 1024), framing.outline(rgba[..., 3]), values)
                chart = spec["target"]
                size = chart["size"]
                maps = framing.maps(spec, size, (0, 0, *size), (512, 256), native_canvas=False)
                output = framing.remap(framing.premultiplied(rgba), *maps, rgba.dtype)
                valid = (output[..., 3] == 65535) & (maps[1] < 228)
                weight = cloud.transmission(output, valid.astype('f'), chart, running)
                rays = stitch_meteor.chart_rays(stars, spec["base"])
                x, y = np.rint(stitch_meteor.chart_pixels(rays, chart)).astype(int).T
                left, cloud_center, right = weight[y, x]
                self.assertLess(cloud_center, min(left, right)-.1)
                self.assertFalse(weight[~valid].any())

    def test_projection_density_tracks_actual_ray_area_and_roll(self):
        pts = np.array([[160., 100.], [236., 44.], [86., 124.]])
        image, land = _field(320, 200)
        for kind in (0, 1, 2, 4, 5, 6):
            with self.subTest(kind=kind):
                chart = dict(kind=kind, size=[320, 200], center=[160, 100], scale=148.,
                             axes=[[.8, -.6], [.6, .8]], pose=[[1, 0, 0], [0, 0, 1], [0, -1, 0]])

                def derivative(delta):
                    rays = stitch_meteor.chart_rays
                    return rays(pts+delta, chart)-rays(pts-delta, chart)

                area = np.linalg.norm(np.cross(derivative([.001, 0]), derivative([0, .001])), axis=1)
                density = cloud._density_factor(land.shape, chart)[tuple(pts.astype(int).T[::-1])]
                np.testing.assert_allclose(density, area[0]/area, rtol=1e-5)
                t = cloud.transmission(image, land.astype('f')/255, chart, running)
                self.assertEqual(t.shape, land.shape)
                self.assertTrue(np.all((0 <= t) & (t <= 1)))
                self.assertFalse(t[land == 0].any())
                self.assertLess(t[100, 160], t[100, 68])

    def test_edges_keep_mass_only_steep_transitions_change(self):
        t = np.tile(np.array([0., .02, .13, .25, .75, .84, .98, 1.], 'f'), (32, 5))
        after = cloud._refine(t, np.ones_like(t))
        self.assertGreater(abs(t-after).max(), 0.)
        self.assertLessEqual(abs(t-after).max(), .065001)
        fixed = (t < .03) | (t > .97)
        np.testing.assert_array_equal(t[fixed], after[fixed])
        self.assertAlmostEqual(t.sum(dtype=float), after.sum(dtype=float), places=4)

    def test_no_stars_keeps_terrain_and_cancel_stops_processing(self):
        image, terrain = _field()
        original = terrain.astype('f')/255
        np.testing.assert_array_equal(cloud.transmission(image*0, original, None, running), original)
        with self.assertRaises(InterruptedError):
            cloud.transmission(image, original, None, lambda: True)

    def test_large_external_mask_grid_and_stale_composition(self):
        image, terrain = _field(3201, 128)
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder) / "external.tif"
            tifffile.imwrite(path, image, photometric="rgb")
            record = dict(image=str(path), size=[3201, 128], flavor="external",
                          image_signature=project.signature(path))
            old = sky.automatic_mask(record, terrain, np.zeros_like(terrain))
            with patch.object(auto, "_whole", side_effect=AssertionError("unexpected segmentation")):
                new = auto.meteor_mask(record, running, old)
            self.assertEqual(new["clouds"]["size"], [3000, 120])
            meta = dict(selected_reference=record, target_sky_mask=new)
            scene = dict(meteorcraft_ui=meta)
            result = sky.load_meteor_mask(scene)
            self.assertEqual(result.shape, terrain.shape)
            self.assertFalse(result[terrain == 0].any())
            np.testing.assert_array_equal(sky.load_mask(scene), terrain)
            self.assertTrue(sky.clouds_ready(record, new))
            new["clouds"]["digest"] = "corrupt"
            self.assertFalse(sky.clouds_ready(record, new))
            with self.assertRaisesRegex(ValueError, "损坏"):
                sky.load_meteor_mask(scene)
            manual = sky.reviewed_mask(record, sky.png_bytes(terrain))
            self.assertIs(auto.meteor_mask(record, running, manual), manual)
            record["image_signature"] = ["changed", 0, 1]
            with self.assertRaises(ValueError):
                auto.meteor_mask(record, running, manual)
            record.update(flavor="desktop_stitch", stitch_geometry={"pto": ["before", 100, 1]})
            mask = sky.automatic_mask(record, terrain, np.zeros_like(terrain))
            meta["target_sky_mask"] = sky.with_clouds(record, mask, terrain)
            self.assertTrue(sky.matches(scene))
            record["stitch_geometry"]["pto"][0] = "rotated"
            self.assertFalse(sky.matches(scene))
            with self.assertRaises(ValueError):
                sky.load_meteor_mask(scene)

    def test_automatic_cloud_across_trail_preview_hd_and_tiff(self):
        pixels, terrain = _field()
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            base, source = root / "fused.tif", root / "meteor.tif"
            icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            photo = np.full_like(pixels, 12000)
            photo[126:130, 60:450] = 54000
            tifffile.imwrite(source, photo, photometric="rgb", iccprofile=icc)
            tifffile.imwrite(base, pixels, photometric="rgb", iccprofile=icc)
            stamp = project.signature(base)
            size = [512, 256]
            chart = dict(kind=0, center=[255.5, 127.5], scale=320, size=size, pose=np.eye(3).tolist(),
                         image_signature=stamp, verification=dict(training_stars=40, holdout_stars=11,
                                                                  holdout_median_px=.1, holdout_p95_px=.18))
            record = dict(image=str(base), flavor="external", size=size, dependencies=[],
                          image_signature=stamp, external_chart=chart)
            old = sky.automatic_mask(record, terrain, np.zeros_like(terrain))
            mask = auto.meteor_mask(record, running, old)
            camera = dict(size=size, kind="rectilinear", params=[0]*8, focal=320, orientation=np.eye(3).tolist())
            candidate = dict(id="M1", source=[[54, 121], [456, 121], [456, 135], [54, 135]], decision="accepted")
            model = dict(chart=chart, camera=camera, candidates=[candidate],
                         base_identity=stitch_meteor.base_identity(record, chart, [stamp]))
            row = dict(id="source", usage="meteor", path=str(source), binding=project.binding(source, base),
                       stitch_alignment=model)
            scene = dict(schema_version=1, sources=[row], reference=str(base),
                         meteorcraft_ui=dict(selected_reference=record, target_sky_mask=mask))
            document = root / "scene.json"
            project.save_project(document, scene)
            restored = project.load_project(document)
            self.assertEqual(restored["sources"][0]["stitch_alignment"], model)
            opacity = sky.load_meteor_mask(restored)
            self.assertLess(opacity[128, 256], 125)
            self.assertGreater(opacity[128, 80], 245)
            preview = preview_composite(restored, running)
            detail = MeteorViewportSource(restored)
            box = (44, 92, 460, 164)
            _, tile = detail.renderer(*detail.context).render(None, box, running)
            plan = formal.plan_export(restored, root)
            out = formal.export_pair(plan, normalize({"bits": 16}), root, None, lambda _: None,
                                     running, include_base=True)
            background, layer, merged = (tifffile.imread(out / (name+".tif"))
                                         for name in ("全景底图", "流星透明层", "流星合成图"))
            np.testing.assert_array_equal(background[..., :3], pixels)
            np.testing.assert_array_equal(preview, display_pixels(merged, False, icc))
            np.testing.assert_array_equal(tile, preview[92:164, 44:460])
            self.assertGreater(layer[128, 80, 3], 0)
            self.assertLess(layer[128, 256, 3], .6 * layer[128, 80, 3])
            alpha = layer[..., 3:] / 65535.
            np.testing.assert_array_equal(merged[..., :3],
                                          np.rint(pixels*(1-alpha) + layer[..., :3]*alpha))
