"""Policy checks for selecting and qualifying export GPUs."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from meteor_align import gpu_export_color as gpu
from meteor_align.discrete_gpu import Candidate


class DiscreteColorTests(unittest.TestCase):
    def test_selects_fastest_passing_device_and_handles_empty_inventory(self):
        slow, wrong, fast = [Candidate(i, name, "1", name) for i, name in enumerate(("slow", "wrong", "fast"))]
        with patch.object(gpu, "export_devices", return_value=[]) as devices, \
                patch.object(gpu, "_assessment") as assess, patch.object(gpu, "OpenCLTransform") as create:
            self.assertIsNone(gpu._choose_device(40_000_000, b"s", b"t", None))
            assess.assert_not_called()
            devices.return_value = [slow, wrong, fast]
            assess.side_effect = [dict(verified=True, setup=1, cpu=0.1, gpu=0.04),
                                  dict(verified=False), dict(verified=True, setup=1, cpu=0.1, gpu=0.01)]
            self.assertIs(gpu._choose_device(40_000_000, b"s", b"t", None), create.return_value)
            create.assert_called_once_with(b"s", b"t", fast)

    def test_new_driver_requires_calibration_but_same_driver_reuses_result(self):
        device = Candidate(10, "GPU", "1", "hardware-id")
        with TemporaryDirectory() as folder, patch.object(gpu.storage, "cache_root", return_value=Path(folder)), \
                patch.object(gpu, "_calibrate", side_effect=lambda *args: dict(verified=False)) as calibrate:
            for candidate in (device, device, replace(device, driver="2")):
                self.assertFalse(gpu._assessment(candidate, b"source", b"target", Mock())["verified"])
            self.assertEqual(calibrate.call_count, 2)
