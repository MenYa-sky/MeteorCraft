"""Exercise relative alignment with an existing real pair and a controlled shift."""
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
import json
import os
import sys

import cv2
import numpy as np
import tifffile


def main(engine, project, cache):
    if cache.name != "pano" or cache.parent.name != "stage81" or cache.parent.parent.name != ".cache":
        raise ValueError("Use the assigned .cache/stage81/pano directory.")
    run = Path(mkdtemp(prefix="relative-", dir=cache))
    for key in ("METEOR_CACHE_ROOT", "METEOR_CONFIG_HOME", "TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(run)
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(engine), str(engine / "src")]
    from meteor_align.core import transform_points
    from processing_worker import describe, selected, stamp, verify
    import relative_alignment

    def space(required):
        used = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file())
        if used + required > 85_000_000:
            raise ValueError("Cache allocation would be exceeded.")

    def change(doc, level):
        assert level == "meteor"
        doc["merge"] = doc["export"] = None

    ctx = SimpleNamespace(out=run, verify=verify, stamp=stamp, selected=selected,
                          changed=change, check=lambda: None, progress=print, space=space)
    doc = json.loads(project.read_bytes())
    meteor, = selected(doc, "meteor")
    target = doc.get("ha") or doc["base"]
    relative_alignment.align(doc, ctx)
    real_error = meteor["alignment"]["p95"]
    assert 0 <= real_error <= 3
    assert relative_alignment.validate(doc, ctx, meteor) == []

    from PIL import ImageCms

    w, h = 480, 360
    space(5_000_000)
    rng = np.random.default_rng(81)
    field = np.zeros((h, w), dtype=np.float32)
    stars = []
    while len(stars) < 110:
        x, y = rng.integers((26, 26), (w - 26, h - 26))
        if any((x - px) ** 2 + (y - py) ** 2 < 15 ** 2 for px, py in stars):
            continue
        stars.append((x, y))
        field[y, x] = rng.uniform(300_000, 950_000)
    field = cv2.GaussianBlur(field, (0, 0), 2.35) + rng.normal(850, 13, field.shape)
    fixture = np.repeat(field.round().clip(0, 65535).astype(np.uint16)[..., None], 3, axis=2)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    def photo(name, dx, dy, role):
        shifted = cv2.warpAffine(fixture, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                 flags=cv2.INTER_NEAREST)
        path = run / (name + ".tif")
        tifffile.imwrite(path, shifted, photometric="rgb", iccprofile=profile, metadata=None)
        return dict(describe(path), id=name, role=role, enabled=True, candidates=[])

    target = photo("controlled-target", 0, 0, "base")
    anchor = photo("controlled-anchor", 4, -3, "meteor")
    member = photo("controlled-member", 11, -7, "meteor")
    for row in (anchor, member):
        row["group"] = dict(id="lens", anchor_id=anchor["id"])
    doc = dict(base=target, ha=None, photos=[anchor, member])
    relative_alignment.align(doc, ctx)
    combined = member.get("alignment")
    assert combined, member.get("problem")
    assert combined["anchor_id"] == anchor["id"]
    assert combined["anchor_stamp"] == anchor["stamp"]
    assert relative_alignment.validate(doc, ctx, member) == [anchor]
    assert combined["metrics"]["source_to_anchor"]["holdout_p95_px"] < 0.5
    samples = np.array([(x * w, y * h) for x, y in (
        (.2, .2), (.5, .2), (.8, .2), (.2, .5), (.8, .5), (.2, .8), (.5, .8), (.8, .8))])
    expected = samples - np.array((11, -7))
    actual = transform_points(np.asarray(combined["matrix"]), samples)
    group_max = np.linalg.norm(actual - expected, axis=1).max()
    assert group_max < .5
    member["pairs"] = [dict(source=source.tolist(), target=reference.tolist())
                       for source, reference in zip(samples, expected)]
    before = deepcopy(combined)
    relative_alignment.manual(doc, ctx, member["id"])
    trial = doc["_relative"]
    preview = describe(Path(trial["path"]))
    assert max(preview["width"], preview["height"]) <= 1200 and preview["icc"] != "无 ICC"
    assert trial["alignment"]["target"] == target["stamp"]
    assert trial["alignment"]["source"] == member["stamp"]
    assert trial["alignment"]["metrics"]["leave_one_out_max_px"] < .01
    assert member["alignment"] == before
    member["alignment"] = trial["alignment"]
    assert relative_alignment.validate(doc, ctx, member) == []
    relative_alignment.align(doc, ctx)
    assert member["alignment"]["manual"]

    member["alignment"] = combined
    previous_stamp = anchor["stamp"]
    anchor["stamp"] = [previous_stamp[0], previous_stamp[1] + 1, previous_stamp[2]]
    try:
        relative_alignment.validate(doc, ctx, member)
    except ValueError:
        pass
    else:
        raise AssertionError("A stale group reference was accepted")
    anchor["stamp"] = previous_stamp
    anchor["group"]["id"] = "different-lens"
    try:
        relative_alignment.validate(doc, ctx, member)
    except ValueError:
        pass
    else:
        raise AssertionError("A different lens group was accepted")
    print(json.dumps(dict(real_p95=real_error, group_max=float(group_max),
                          manual_loo=trial["alignment"]["metrics"]["leave_one_out_max_px"],
                          preview=[preview["width"], preview["height"]], stale_anchor_rejected=True),
                     ensure_ascii=False))


if __name__ == "__main__":
    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
