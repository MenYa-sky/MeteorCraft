"""Bind source sky protection independently of the adopted target matte."""
import numpy as np


class SourceSkyError(ValueError):
    """A kept selection cannot be delivered with the current source evidence."""


def required(row):
    return bool(row.get("content_role") == "mixed"
                or row.get("sky_edge_exclusion_required")
                or row.get("calibration_sky_region") is not None)


def _source(row, path):
    return dict(row, path=str(path), sky_edge_exclusion_required=True)


def _resources(manual):
    if manual is None:
        from resources import activate
        activate(stars=False)


def fit_region(row, path):
    """Restrict ICRS fitting and independent star checks to the same region."""
    if not required(row):
        return None, None
    from meteor_align.sky_region import make_sky_region
    manual = row.get("calibration_sky_region")
    _resources(manual)
    mask, evidence = make_sky_region(path, manual)
    return mask, dict(sky_region=evidence, region_input=manual)


def delivery_region(row, path, method):
    """Validate a stored ICRS model binding, or independently check source pixels."""
    from processing import classification_block
    if reason := classification_block(row):
        raise SourceSkyError(reason)
    camera = (row.get("alignment") or {}).get("camera", {})
    record = camera.get("source_astrometry") if method == "icrs" else None
    regional = required(row)
    if not regional and not (record or {}).get("sky_region"):
        return None
    from meteor_align.sky_region import make_sky_region, rendering_region
    manual = row.get("calibration_sky_region")
    try:
        if method == "icrs":
            if not regional or not record or record.get("region_input") != manual:
                raise ValueError("天空区域与定位模型未绑定，请核对原片天空区域并重新定位")
            _resources(manual)
            return rendering_region(dict(_source(row, path), astrometry=record))
        _resources(manual)
        mask, _ = make_sky_region(path, manual)
        return mask
    except (ValueError, OSError, RuntimeError) as exc:
        raise SourceSkyError(str(exc)) from exc


def window(mask, extent, bounds):
    """Expand the conservative region using 1.3.1's original pixel indexing."""
    width, height = extent
    left, top, right, bottom = bounds
    xs = np.arange(left, right) * mask.shape[1] // width
    ys = np.arange(top, bottom) * mask.shape[0] // height
    return mask[ys[:, None], xs] > 0


def check_selection(mask, extent, bounds, selection):
    if mask is not None and np.any((selection != 0) & ~window(mask, extent, bounds)):
        raise SourceSkyError("流星选区或外扩覆盖了已排除的原片天空边缘／地景区域")
