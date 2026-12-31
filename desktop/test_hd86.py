"""View coverage, level choice and alpha replacement regressions."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main

from PyQt6.QtGui import QImage

from high_detail import DetailCache, intersection, plan, visible_box
from pano_view import PanoramaInteraction


class DetailViewTests(TestCase):
    def test_view_requests_only_uncovered_area(self):
        visible = visible_box((0,0,1,0,0,40,100),(1,1,0,0),(500,500),120,alignment=1)
        self.assertEqual(visible,(40,0,140,120))
        prior = (20,0,75,120)
        boxes = plan(visible,[prior],48)
        self.assertEqual(boxes[0],prior)
        covered = sum((r-l)*(b-t) for l,t,r,b in (intersection(box,visible) for box in boxes))
        self.assertEqual(covered,100*120)
        self.assertTrue(all(max(r-l,b-t) <= 48 for l,t,r,b in boxes[1:]))

    def test_zoom_returns_to_cached_exact_level(self):
        image = QImage(7,7,QImage.Format.Format_RGBA64)
        box = (0,0,7,7)
        cache = DetailCache(800)
        cache.put(1,box,(box,image),{(1,box)})
        cache.put(2,box,(box,image),{(2,box)})
        self.assertEqual(cache.entries(1)[box][1].cacheKey(),image.cacheKey())
        self.assertEqual(cache.entries(2)[box][1].cacheKey(),image.cacheKey())
        cache.put(3,box,(box,image),{(1,box),(3,box)})
        self.assertFalse(cache.entries(2))
        self.assertIn(box,cache.entries(1))
        self.assertLessEqual(cache.bytes,cache.limit)

    def test_resolution_uses_device_zoom_without_rounding_native_stop_down(self):
        path = Path("overview.tif")
        physical = 4.68
        device_ratio = 1.25
        geometry = lambda key: (-400,-200,physical/device_ratio,0,0,0,1894)
        source = SimpleNamespace(path=path)
        loader = SimpleNamespace(source=source,loading=False,problem=None)
        canvas = SimpleNamespace(devicePixelRatioF=lambda:device_ratio,
                                 dimensions=lambda key:(1600,1600),height=lambda:1026,geometry_for=geometry)
        levels = [([edge,edge],1600/edge,0,0) for edge in (15821,11188,7911,5594,3955,2797)]
        view = SimpleNamespace(host=SimpleNamespace(task=None),_context=lambda:True,changing=False,
            canvas=canvas,record=dict(width=1600,height=1600,native=[22375]*2),levels=levels,level=0,
            detail_loader=loader,display_path=path,key="file",detail_cache=DetailCache(),failed_levels={},detail_jobs=1,
            detail_maximum=None,active=None,_detail_mapping=lambda:(1600/22375,1600/22375,0,0))
        PanoramaInteraction._detail_boxes(view)
        self.assertEqual(levels[view.level-1][0],[7911]*2)
        physical = 3.48
        PanoramaInteraction._detail_boxes(view)
        self.assertEqual(levels[view.level-1][0],[5594]*2)
        physical = 22375/1600
        PanoramaInteraction._detail_boxes(view)
        self.assertEqual(view.level,0)

    def test_transparent_detail_is_premultiplied_in_linear_space(self):
        value = bytes([255,0,0,0,255,0,0,128,255,0,0,255])
        encoded = PanoramaInteraction._image(dict(raw=value,image_box=[0,0,3,1]))
        texture = PanoramaInteraction._gpu_image(encoded)
        self.assertEqual(texture.pixelColor(0,0).getRgb(),(0,0,0,0))
        self.assertEqual(texture.pixelColor(1,0).getRgb(),(128,0,0,128))
        self.assertEqual(texture.pixelColor(2,0).getRgb(),(255,0,0,255))


if __name__ == "__main__":
    main()
