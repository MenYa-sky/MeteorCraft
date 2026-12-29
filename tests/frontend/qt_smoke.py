"""Shared Qt lifecycle for standalone frontend smoke exercises."""
from contextlib import contextmanager

from PyQt6 import QtCore, QtWidgets


@contextmanager
def smoke_window(controller, *, idle=None):
    """Close the controller before Qt dismantles its platform plugin."""
    window = controller.window
    try:
        yield
    finally:
        try:
            if idle is not None:
                controller.processing.cancel()
                idle()
        finally:
            try:
                for widget in QtWidgets.QApplication.topLevelWidgets():
                    if isinstance(widget, QtWidgets.QDialog):
                        widget.reject()
                controller._close_window()
            finally:
                # These scripts run nested event loops, not app.run()'s finalizer.
                window.deleteLater()
                QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
