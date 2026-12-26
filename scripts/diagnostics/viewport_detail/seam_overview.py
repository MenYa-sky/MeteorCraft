"""Prepare the opt-in zoom overview at seam resolution, after the normal preview."""
from meteor_align.i18n import tr
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from meteor_align import desktop_stitch as stitch, partitioned_panorama as partition
from meteor_align.panorama_encoding import display_output_window
from meteor_align.project import signature


@dataclass(frozen=True)
class PreviewIdentity:
    composition: str
    sources: tuple
    detail_size: tuple
    ownership: str

    def matches(self, composition, size, paths):
        return (sha256(composition).hexdigest() == self.composition
                and tuple(size) == self.detail_size
                and tuple(tuple(signature(path)) for path in paths) == self.sources)


def prepare_overview(folder, composition, size, paths, cancelled, budget):
    """Build a display-only RGBA image in a caller-owned temporary directory.

    Render at the ownership grid's native resolution. Each blend block uses
    the same source labels, halo, exposure and output color as a detail tile.
    """
    paths = tuple(map(Path, paths))
    signatures = tuple(tuple(signature(path)) for path in paths)
    _, profile = stitch._input_details(paths)
    owners, seam = partition._seams(folder, composition, size, paths, profile, cancelled, budget)
    if seam.wrap:
        raise ValueError(tr("实验浏览底图仅支持非周期画布。"))
    height, width = owners.shape
    native, layout, files, geometry = partition._remap(
        folder, 'overview', composition, (width, height), paths, profile, cancelled, False, budget)
    if layout.crop != seam.crop:
        raise ValueError(tr("浏览底图和接缝的画布不一致。"))
    output = np.empty((height, width, 4), np.uint8)
    with ExitStack() as stack:
        layers = [(x, y, stack.enter_context(partition._mapped(path, folder)))
                  for path, (x, y, _, _) in zip(files, geometry)]
        for top in range(0, height, partition.CORE):
            for left in range(0, width, partition.CORE):
                stitch._check_cancelled(cancelled)
                right = min(left + partition.CORE, width)
                bottom = min(top + partition.CORE, height)
                x, y = max(0, left-partition.HALO), max(0, top-partition.HALO)
                r, b = min(width, right+partition.HALO), min(height, bottom+partition.HALO)
                block = partition._window(layers, owners[y:b, x:r].copy(), x+layout.crop[0],
                                          y+layout.crop[2], (0,), cancelled)
                output[top:bottom, left:right] = display_output_window(
                    block[top-y:bottom-y, left-x:right-x], False, profile,
                    dict(format='png', bits=8, color='srgb'))
            native.check_space()
    identity = PreviewIdentity(sha256(composition).hexdigest(), signatures, tuple(size),
                               sha256(owners.tobytes()).hexdigest())
    if not identity.matches(composition, size, paths):
        raise ValueError(tr("生成浏览底图期间原片发生变化。"))
    return identity, output
