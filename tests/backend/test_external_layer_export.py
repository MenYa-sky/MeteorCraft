"""Exercise external-native, resized and untagged TIFF delivery without a stitch."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import formal_meteor_export as formal, project, target_sky
from meteor_align.display_color import display_pixels
from meteor_align.panorama_output import normalize
from meteor_align.stitch_meteor import base_identity
from meteor_align.stitch_meteor_layer import preview_composite


class ExternalLayerExportTests(unittest.TestCase):
    def test_roundtrip_mask_trim_alpha_and_native_or_custom_width(self):
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(root / "settings")}), \
                    patch.object(formal.stitch, "render_export", side_effect=AssertionError("unexpected stitch")):
                self._verify_pair(root)

    def test_premultiplied_base_in_preview_and_formal_layers(self):
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            self._verify_pair(Path(directory).resolve(), associated=True)

    def test_ha_adoption_reaches_preview_viewport_and_both_delivery_depths(self):
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            self._verify_pair(Path(directory), with_ha=True)

    def _verify_pair(self, root, *, associated=False, with_ha=False):
        width, height = 81, 64
        size = [width, height]
        source, target = root / "source.tif", root / "external.tif"
        source_icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        # Same RGB colorants and TRC, with a third-party profile description.
        icc = source_icc.replace("sRGB built-in".encode("utf-16be"), "Other RGB ICC".encode("utf-16be"))
        base = np.full((height, width, 4), 60, np.uint8)
        base[..., 3] = 255
        base[:, 20:22, 3] = 0
        base[:, 22, 3] = 130
        photo = np.full((height, width, 3), 12000, np.uint16)
        photo[30:33, 16:50] = 50000
        tifffile.imwrite(source, photo, photometric="rgb", iccprofile=source_icc)
        stored = base.copy()
        if associated:
            base[:, 20:22, :3] = 0
            base[:, 22, 3] = 85  # 60 at one-third opacity is stored exactly as 20.
            stored = base.copy()
            stored[..., :3] = base[..., :3].astype(np.uint16) * base[..., 3:] // 255
        tifffile.imwrite(target, stored, photometric="rgb", extrasamples="assocalpha" if associated else "unassalpha",
                         iccprofile=icc, compression="deflate", tile=(32, 32), predictor=True)
        stamp = project.signature(target)
        chart = dict(kind=0, center=[40, 31.5], scale=40, size=size, pose=np.eye(3).tolist(),
                     image_signature=stamp, verification=dict(training_stars=40, holdout_stars=11,
                                                              holdout_median_px=.1, holdout_p95_px=.18))
        record = dict(image=str(target), flavor="external", size=size, dependencies=[],
                      image_signature=stamp, external_chart=chart)
        sky = np.full((height, width), 255, np.uint8)
        sky[:, 30:34] = 0
        matte = target_sky.reviewed_mask(record, target_sky.png_bytes(sky))
        camera = dict(size=size, kind="rectilinear", params=[0]*8, focal=40, orientation=np.eye(3).tolist())
        candidate = dict(id="M1", source=[[14,27],[58,27],[58,35],[14,35]], decision="accepted",
                         outline=[[14,27],[42,27],[42,35],[14,35]])
        model = dict(chart=chart, camera=camera, candidates=[candidate], base_identity=base_identity(record,chart,[stamp]))
        row = dict(id="frame", usage="meteor", path=str(source), binding=project.binding(source,target),
                   stitch_alignment=model)
        scene = dict(schema_version=1, sources=[row], reference=str(target),
                     meteorcraft_ui=dict(selected_reference=record, target_sky_mask=matte))
        document = root / "project.json"
        project.save_project(document, scene)
        restored = project.load_project(document)
        self.assertEqual(restored["sources"][0]["stitch_alignment"], model)
        if with_ha:
            from meteor_align.ha_adoption import reference_binding
            from meteorcraft_ui.ui.ha_jobs import adopt_effect
            original_plan = formal.plan_export(restored, root)
            ha_path, mask_path = root / "ha.tif", root / "sky.tif"
            signal = np.zeros((height, width), np.uint16)
            signal[12:46, 8:64] = 49000
            tifffile.imwrite(ha_path, signal)
            tifffile.imwrite(mask_path, sky)
            layer = dict(path=str(ha_path), mode="identity", signature=project.signature(ha_path)[1:])
            settings = dict(strength=80, protection=0, mask_path=str(mask_path), suppress_background=False, overlap="max")
            effect = adopt_effect(target, [layer], settings, None, reference_binding(record), root, "draft", lambda: False)
            restored["meteorcraft_ui"]["ha_adoption"] = effect
            self._shared_export(root, restored, layer, settings, signal)
        plan = formal.plan_export(restored, root)
        self.assertEqual(plan.native_size, tuple(size))
        preview = preview_composite(restored, lambda: False)
        from meteor_align.meteor_viewport import MeteorViewportSource
        detail = MeteorViewportSource(restored)
        self.assertEqual(detail.context, (None, tuple(size), (target,)))
        for bits, custom_width in ((16, None), (8, None), (16, 56)):
            with self.subTest(bits=bits, width=custom_width):
                options = normalize({"bits": bits, "width": custom_width})
                output = formal.export_pair(plan, options, root, None, lambda _:None, lambda:False, include_base=True)
                if with_ha:
                    original_output = formal.export_pair(original_plan, options, root, None, lambda _:None,
                                                         lambda:False, include_base=True)
                    np.testing.assert_array_equal(tifffile.imread(output / "流星透明层.tif"),
                                                  tifffile.imread(original_output / "流星透明层.tif"))
                arrays = []
                for name in ("全景底图", "流星透明层", "流星合成图"):
                    with tifffile.TiffFile(output/f"{name}.tif") as tif:
                        page = tif.pages[0]
                        self.assertEqual(page.bitspersample, bits)
                        self.assertEqual(page.tags[34675].value, icc)
                        self.assertEqual(tuple(map(int, page.extrasamples)), (2,))
                        self.assertEqual(page.shape, (round((custom_width or width)*height/width), custom_width or width, 4))
                        arrays.append(page.asarray())
                background, layer, composite = arrays
                if bits == 16:
                    renderer = detail.renderer(None, composite.shape[1::-1], (target,))
                    # Across clear pixels, partial alpha, the sky mask and a trimmed meteor.
                    box = (9, 11, 48, 37)
                    with patch.object(tifffile.TiffPage, "asarray", side_effect=AssertionError("full TIFF decode")):
                        bounds, pixels = renderer.render(None, box, lambda: False)
                    self.assertEqual(box, bounds)
                    expected = display_pixels(composite[11:37,9:48], False, icc)
                    np.testing.assert_allclose(pixels, expected, rtol=0, atol=int(bool(custom_width)))
                    if with_ha and not custom_width:
                        for mode, expected_layer in (("base_only", background), ("layer_only", layer)):
                            source_view = MeteorViewportSource(restored, **{mode: True})
                            viewport = source_view.renderer(*source_view.context)
                            _, tile = viewport.render(None, box, lambda: False)
                            np.testing.assert_array_equal(tile, display_pixels(expected_layer[11:37,9:48], False, icc))
                maximum = (1 << bits) - 1
                alpha = layer[..., 3:] / maximum
                self.assertTrue(alpha.any())
                np.testing.assert_array_equal(composite[..., 3], background[..., 3])
                recomposed = np.rint(background[..., :3]*(1-alpha) + layer[..., :3]*alpha)
                np.testing.assert_array_equal(recomposed, composite[..., :3])
                if not custom_width:
                    expected = base.astype(background.dtype)*(257 if bits==16 else 1)
                    if with_ha:
                        self.assertGreater(background[24, 42, 0], expected[24, 42, 0])
                        np.testing.assert_array_equal(background[..., 1:], expected[..., 1:])
                        np.testing.assert_array_equal(background[:10], expected[:10])
                    else:
                        np.testing.assert_array_equal(background, expected)
                    self.assertFalse(alpha[:,20:23].any())
                    self.assertFalse(alpha[:,30:34].any())
                    self.assertFalse(alpha[:,44:].any())
                    if bits == 16:
                        np.testing.assert_array_equal(preview, display_pixels(composite,False,icc))

    def _shared_export(self, root, scene, layer, ha_settings, signal):
        from meteorcraft_ui.application.session import ProjectSession
        from tests.frontend.package_fixture import write_project
        from meteorcraft_ui.application.export import HA_OUTPUTS
        record = scene["meteorcraft_ui"]["selected_reference"]
        other = root / "other" / Path(layer["path"]).name
        other.parent.mkdir()
        tifffile.imwrite(other, np.full_like(signal, 31000))
        ready = {**layer, "model": {"kind": "identity"}, "status": "ready"}
        scene["meteorcraft_ui"]["ha"] = dict(
            base=dict(kind="external", path=record["image"], signature=record["image_signature"][1:]),
            settings=ha_settings, layers=[ready, {**ready, "path": str(other),
                                                  "signature": project.signature(other)[1:], "include": False}])
        path = root / "组合.mcproj"
        write_project(path, scene)
        session = ProjectSession(Path(__file__).resolve().parents[2])
        try:
            session.open(path)
            session.set_export_settings(dict(output_directory=str(root), **dict.fromkeys(HA_OUTPUTS, True)))
            for include in (True, False):
                session.set_export_settings({"include_meteors": include})
                for kind in ("export_inspect", "export_preview", "export_run"):
                    req = session.create_processing_request(kind)
                    self.assertEqual(req["ha_only"], not include)
                    result = session.run_processing_request(req)
                    self.assertEqual(result["state"], "completed", result.get("message"))
                    result = session.apply_processing_result(req, result)
                    self.assertEqual(result["state"], "completed", result.get("message"))
                    if kind == "export_inspect":
                        self.assertTrue(result["inspection"]["can_export"], result["message"])
                products = {p["key"]: Path(p["path"]) for p in result["delivery"]["files"]}
                self.assertEqual(set(products), set(HA_OUTPUTS) | ({"meteors", "composite"} if include else set()))
                independent = [p for p in result["delivery"]["files"] if p["key"] == "ha_aligned"]
                self.assertEqual(len({p["filename"] for p in independent}), 2)
                np.testing.assert_array_equal(tifffile.imread(independent[0]["path"])[..., 0], signal)
                np.testing.assert_array_equal(tifffile.imread(independent[1]["path"])[..., 0], 31000)
                np.testing.assert_array_equal(tifffile.imread(products["ha_merged"]), signal)
                self.assertEqual(tifffile.imread(products["ha_rgb"]).shape[:2], signal.shape)
            for bits, include in ((16, True), (8, False)):
                if not include:
                    session.set_ha_adoption(None)
                session.set_export_settings(dict(include_meteors=include, percent=50, bits=bits))
                for kind in ("export_inspect", "export_run"):
                    req = session.create_processing_request(kind)
                    result = session.apply_processing_result(req, session.run_processing_request(req))
                    self.assertEqual(result["state"], "completed", result.get("message"))
                    if kind == "export_inspect":
                        self.assertEqual(tuple(result["inspection"]["size"]), (40, 32))
                for product in result["delivery"]["files"]:
                    with tifffile.TiffFile(product["path"]) as tif:
                        page = tif.pages[0]
                        self.assertEqual((page.imagewidth, page.imagelength), (40,32))
                        self.assertEqual((page.bitspersample, page.compression.name), (bits, "LZW"))
                        self.assertTrue(page.asarray().any())
            pending = session.create_processing_request("export_run")
            staged = session.run_processing_request(pending)
            stage = Path(staged["staging_directory"])
            self.assertTrue(stage.is_dir())
            session.set_ha_state({**scene["meteorcraft_ui"]["ha"], "layers": []})
            self.assertEqual(session.apply_processing_result(pending, staged)["state"], "stale")
            self.assertFalse(stage.exists())
        finally:
            session.close()

    def test_untagged_rgb_and_rounded_height_scaling(self):
        from meteor_align.external_tiff import prepare_base
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory).resolve()
            rgb = np.full((65, 121, 3), 31119, np.uint16)
            path = root/"rgb.tif"
            tifffile.imwrite(path, rgb, photometric="rgb", metadata=None)
            prepare_base(path, root/"resized.tif", (60,32), root, lambda:False)
            with tifffile.TiffFile(root/"resized.tif") as tif:
                self.assertNotIn(34675, tif.pages[0].tags)
                rgba = tif.asarray()
            np.testing.assert_array_equal(rgba[..., :3], 31119)
            np.testing.assert_array_equal(rgba[..., 3], 65535)
