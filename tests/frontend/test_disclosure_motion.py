import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.materials import detail_group


class DisclosureMotionTests(unittest.TestCase):
    def setUp(self):
        prepare_qt()
        self.app = QApplication.instance() or QApplication([])
        previous = self.app.property("meteorcraftReducedMotion")
        self.addCleanup(self.app.setProperty, "meteorcraftReducedMotion", previous)
        self.app.setProperty("meteorcraftReducedMotion", False)

    def test_reverse_in_flight_focus_and_programmatic_restore(self):
        card, fields = detail_group("展开参数")
        self.addCleanup(card.close)
        entry = QLineEdit()
        fields.addWidget(entry)
        card.show()
        card.activateWindow()
        entry.setFocus()
        QTest.qWait(30)
        toggle = card.layout().itemAt(0).widget()
        body = fields.parentWidget()
        viewport = body.parentWidget()
        expanded_height = body.height()
        expanded_viewport = viewport.height()
        QTest.keyClick(toggle, Qt.Key.Key_Space)
        self.assertTrue(toggle.hasFocus())
        QTest.qWait(50)
        self.assertTrue(body.isVisible())
        self.assertEqual(body.height(), expanded_height)
        self.assertLess(viewport.height(), expanded_viewport)
        toggle.click()
        QTest.qWait(340)
        self.assertTrue(body.isVisible())
        self.assertEqual(body.maximumHeight(), 16777215)
        toggle.setChecked(False)
        self.assertFalse(body.isVisible())
        self.app.setProperty("meteorcraftReducedMotion", True)
        toggle.click()
        self.assertTrue(body.isVisible())
        self.assertEqual(body.maximumHeight(), 16777215)

    def test_ha_scrollbar_and_width_change_keep_form_uncompressed(self):
        from meteorcraft_ui.ui.ha import HaPage

        page = HaPage()
        self.addCleanup(page.inspector.close)
        scroll = page.inspector_details
        page.inspector.resize(280, 700)
        page.inspector.show()
        scroll.show()
        self.app.processEvents()
        toggle = page.advanced_card.layout().itemAt(0).widget()
        # Put the scrollbar threshold inside the reveal, independent of font and theme.
        scroll.setFixedHeight(scroll.widget().minimumSizeHint().height() + 60)
        self.app.processEvents()
        initial_width = scroll.viewport().width()
        toggle.click()
        for _ in range(30):
            QTest.qWait(8)
            if scroll.verticalScrollBar().isVisible():
                break
        body = page.sample_button.parentWidget()
        viewport = body.parentWidget()
        self.assertLess(scroll.viewport().width(), initial_width)
        self.assertLess(viewport.height(), body.height())
        last_row_y = page.preview_button.y()
        self.assertGreater(last_row_y, viewport.height())
        page.inspector.resize(305, page.inspector.height())
        self.app.processEvents()
        self.assertLess(viewport.height(), body.height())
        QTest.qWait(340)
        self.assertEqual(page.preview_button.y(), last_row_y)
        self.assertGreaterEqual(viewport.height(), body.height())
        toggle.click()
        QTest.qWait(340)
        self.assertFalse(body.isVisible())
        self.assertFalse(scroll.verticalScrollBar().isVisible())
