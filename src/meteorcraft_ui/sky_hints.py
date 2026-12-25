"""Optional broad plate-solving hints shared by the settings dialog and worker."""

from meteor_align.i18n import tr

UNKNOWN_SKY = "不知道，自动识别"
DEFAULT_RADIUS = 15.0

# These are broad search centers. In particular, the winter Milky Way
# spans multiple regions and must not be reduced to its first center.
REGIONS = {
    "猎户座": ((84, 0),),
    "冬季银河": ((84, 0), (102, -15), (100, 25), (80, 35)),
    "英仙座": ((50, 45),),
    "M31 / 仙女座": ((11, 41),),
    "仙后座": ((20, 60),),
    "天鹅座 / 夏季银河": ((305, 40),),
    "银河中心 / 人马座": ((266, -29),),
}
# Display text only: stored hints, aliases and the solver keep using the Chinese names above.
SKY_LABELS = {
    UNKNOWN_SKY: tr("不知道，自动识别"), "猎户座": tr("猎户座"), "冬季银河": tr("冬季银河"),
    "英仙座": tr("英仙座"), "M31 / 仙女座": tr("M31 / 仙女座"), "仙后座": tr("仙后座"),
    "天鹅座 / 夏季银河": tr("天鹅座 / 夏季银河"), "银河中心 / 人马座": tr("银河中心 / 人马座"),
}
ALIASES = {
    "m31": "M31 / 仙女座", "仙女座": "M31 / 仙女座", "猎户": "猎户座", "英仙": "英仙座",
    "天鹅座": "天鹅座 / 夏季银河", "夏季银河": "天鹅座 / 夏季银河",
    "人马座": "银河中心 / 人马座", "银河中心": "银河中心 / 人马座",
}


def named_regions(text):
    return [list(center) for center in REGIONS.get(ALIASES.get(text.casefold(), text), ())]


def _number(value, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if low <= value <= high else None


def _center(ra, dec):
    ra, dec = _number(ra, 0, 360), _number(dec, -80, 80)
    return [ra, dec] if ra is not None and dec is not None else None


def _saved_center(value):
    if isinstance(value, dict):
        return _center(value.get("ra_deg"), value.get("dec_deg"))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return _center(*value)
    return None


def hint_settings(label=UNKNOWN_SKY, regions=(), radius=DEFAULT_RADIUS):
    return {
        "sky_hint": label, "hint_search_enabled": bool(regions), "hint_regions": list(regions),
        "ra_deg": regions[0][0] if regions else 0.0,
        "dec_deg": regions[0][1] if regions else 0.0,
        "search_radius_deg": radius,
    }


def merge_hint_settings(stored, supplied):
    """Resolve legacy hints before solver defaults can masquerade as user input."""
    if supplied.get("hint_search_enabled") is False:
        return hint_settings()
    hint = {**stored, **supplied}
    if hint.get("hint_search_enabled") is False and not {"hint_regions", "sky_hint"} & supplied.keys():
        return hint_settings()
    name = hint.get("sky_hint")
    name = name if isinstance(name, str) else ""
    if "sky_hint" in supplied and supplied["sky_hint"] != stored.get("sky_hint"):
        # Replacing a label also replaces the saved centers and numeric fallback.
        if "hint_regions" not in supplied:
            hint.pop("hint_regions", None)
            hint.pop("ra_deg", None)
            hint.pop("dec_deg", None)
        if "search_radius_deg" not in supplied:
            hint.pop("search_radius_deg", None)
        if not name.strip() or name.strip() == UNKNOWN_SKY:
            if "hint_regions" not in supplied:
                return hint_settings()
    elif "hint_regions" not in supplied and {"ra_deg", "dec_deg"} <= supplied.keys():
        # Compatibility for callers that explicitly pass numeric centers only.
        hint.pop("hint_regions", None)
        name = ""

    raw_regions = hint.get("hint_regions")
    regions = ([_saved_center(region) for region in raw_regions]
               if isinstance(raw_regions, (tuple, list)) else [])
    regions = [center for center in regions if center is not None]
    if not regions and "hint_regions" in supplied:
        return hint_settings()
    if not regions:
        known = named_regions(name.strip())
        center = (_center(hint.get("ra_deg"), hint.get("dec_deg"))
                  if hint.get("hint_search_enabled") is True else None)
        # An older numeric editor removed hint_regions but left sky_hint.
        # Preserve its numeric override. Bare 0/0 is the old default; explicit
        # 0/0 now arrives as a region and is handled above.
        if center and any(center) and (not known or center != known[0]):
            regions = [center]
        else:
            regions = known
    if not regions:
        return hint_settings()
    radius = _number(hint.get("search_radius_deg"), 0, 20)
    return hint_settings(name, regions, DEFAULT_RADIUS if radius is None else radius)
