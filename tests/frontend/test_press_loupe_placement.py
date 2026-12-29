"""The offset loupe stays inside the panorama viewport and clears its anchor."""
import unittest

from PyQt6.QtCore import QPoint, QRect, QSize
from meteorcraft_ui.press_loupe import lens_geometry


class LensPlacementTests(unittest.TestCase):
    def test_prefers_upper_right_and_flips_at_each_edge(self):
        size = QSize(900, 700)
        for (x, y), (left, top) in (
                ((400, 350), (412, 18)), ((1, 1), (13, 13)),
                ((898, 1), (566, 13)), ((898, 698), (566, 366)),
                ((1, 698), (13, 366))):
            with self.subTest(x=x, y=y):
                self.assertEqual(lens_geometry(QPoint(x, y), size), QRect(left, top, 320, 320))

    def test_narrow_canvas_shrinks_the_lens(self):
        size = QSize(220, 180)
        anchor = QPoint(110, 90)
        lens = lens_geometry(anchor, size)
        self.assertEqual(lens.size(), QSize(78, 78))
        self.assertTrue(QRect(QPoint(), size).contains(lens))
        self.assertFalse(lens.contains(anchor))
