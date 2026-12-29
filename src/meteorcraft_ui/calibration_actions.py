"""Shared cancellable worker for reference and alignment operations."""
from threading import Event

from PyQt6 import QtCore


class CalibrationThread(QtCore.QThread):
    def __init__(self, operation, complete, captured, message, parent):
        super().__init__(parent)
        self.operation = operation
        self.complete = complete
        self.captured = captured
        self.message = message
        self.cancelled = Event()
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.operation(self.cancelled.is_set)
        except Exception as error:
            self.error = str(error) or type(error).__name__
