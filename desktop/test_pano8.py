"""Recheck real panorama geometry, frame adoption and tile seams in an isolated Lab cache."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from types import SimpleNamespace

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--hugin-preview", action="store_true")
    parser.add_argument("--hugin-initialize", action="store_true")
    args = parser.parse_args()
    lab = args.lab.resolve(strict=True)
    engine = args.engine.resolve(strict=True)
    cache = args.cache.resolve(strict=True)
    if not cache.is_relative_to(lab / ".cache" / "stage8"):
        raise ValueError("Use an assigned stage 8 cache directory.")
    run = Path(mkdtemp(prefix="verify-pano-", dir=cache))
    job = run / "work"
    out = run / "results"
    job.mkdir()
    out.mkdir()
    for key in ("METEOR_CACHE_ROOT", "METEOR_CONFIG_HOME", "TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(job)
    sys.path.extend([str(engine / "src"), str(engine), str(lab / "desktop")])
    import panorama_source
    import processing_worker as worker
    from meteor_align import desktop_stitch, stitch_meteor

    budget = 600_000_000

    def space(required):
        used = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file())
        if used + required > budget:
            raise ValueError(f"Cache allocation would be exceeded ({used} + {required}).")

    ctx = SimpleNamespace(out=out, job=job, verify=worker.verify, stamp=worker.stamp, changed=worker.changed,
                          selected=worker.selected, describe=worker.describe, cancelled=lambda: False,
                          check=lambda: None, progress=print, space=space)
    doc = json.loads(args.project.read_bytes())
    original = copy.deepcopy(doc)
    state = panorama_source.open_pano(doc, ctx)
    report = {"native": doc["pano"]["native"]}
    report["coverage"] = summarize(panorama_source.footprints(state.data, state.paths,
                                                   Path(doc["pano"]["path"]).read_bytes(), ctx))
    assert all(row["edge"]["valid"] >= .99 * row["edge"]["attempted"]
               and row["edge"]["p95"] < .025 for row in report["coverage"])
    if args.hugin_initialize or args.hugin_preview:
        hugin_out = run / "hugin-init"
        hugin_out.mkdir()
        ctx.out = hugin_out
        inputs, pto = panorama_source.hugin_initialize(doc, ctx, "rectilinear")
        assert len(inputs) == 3 and len(pto.read_bytes()) > 100
        report["hugin_initialization"] = pto.name
    if args.hugin_preview:
        hugin_out = run / "hugin-preview"
        hugin_out.mkdir()
        ctx.out = hugin_out
        panorama_source.hugin_preview(doc, ctx, "rectilinear")
        hugin = panorama_source.open_pano(doc, ctx)
        assert hugin.model is None
        report["hugin"] = {"native": hugin.pano["native"], "coverage": summarize(hugin.pano["footprints"])}
        report["hugin"]["tiles"] = verify_tiles(doc, ctx, panorama_source)
        report["hugin"]["export"] = reexport(doc, hugin, ctx, worker, desktop_stitch, stitch_meteor)
        doc = copy.deepcopy(original)

    raw_tiles = run / "raw-tiles"
    raw_tiles.mkdir()
    ctx.out = raw_tiles
    report["tiles"] = verify_tiles(doc, ctx, panorama_source)

    ctx.out = out
    panorama_source.frame(doc, ctx, {"pitch": 4, "roll": -3, "rotation": 7, "left": 4, "top": 2})
    assert (doc["base"] or {}).get("stamp") == (original["base"] or {}).get("stamp")
    assert doc["pano"]["stamp"] != original["pano"]["stamp"]
    frame_state = panorama_source.open_pano(doc, ctx)
    assert frame_state.spec is not None and frame_state.raw == state.raw
    report["framed_native"] = doc["pano"]["native"]
    report["framed_coverage"] = summarize(doc["pano"]["footprints"])
    report["framed_tiles"] = verify_tiles(doc, ctx, panorama_source)
    report["framed_export"] = reexport(doc, frame_state, ctx, worker, desktop_stitch, stitch_meteor)

    panorama_source.frame(doc, ctx, {})
    assert (doc["base"] or {}).get("stamp") == (original["base"] or {}).get("stamp")
    assert doc["pano"]["stamp"] == original["pano"]["stamp"]
    assert panorama_source.open_pano(doc, ctx).spec is None
    try:
        panorama_source.tiles(doc, ctx, [(-1, 0, 1, 1)])
    except ValueError:
        report["bad_tile_rejected"] = True
    else:
        raise AssertionError("An out-of-bounds request was accepted")
    report["bytes"] = sum(path.stat().st_size for path in run.rglob("*") if path.is_file())
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    (out / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")


def summarize(rows):
    return [{key: value for key, value in row.items() if key != "outlines"} for row in rows]


def verify_tiles(doc, ctx, panorama_source):
    w, h = doc["pano"]["native"]
    x, y = w // 2 - 127, h // 2 - 96
    import time

    start = time.perf_counter()
    _, tiles = panorama_source.tiles(doc, ctx, [(x, y, x + 128, y + 192), (x + 127, y, x + 255, y + 192)])
    seconds = time.perf_counter() - start
    with Image.open(tiles[0]["path"]) as first, Image.open(tiles[1]["path"]) as next_image:
        a, b = np.asarray(first), np.asarray(next_image)
    assert a.shape == b.shape == (192, 128, 4)
    assert np.count_nonzero(a[..., 3]) > 1_000 and np.count_nonzero(b[..., 3]) > 1_000
    seam = int(np.abs(a[:, -1].astype(int) - b[:, 0]).max())
    assert seam <= 1, seam
    return {"boxes": [tile["box"] for tile in tiles], "max_seam_delta_8bit": seam, "seconds": seconds}


def reexport(doc, state, ctx, worker, stitch, stitch_meteor):
    import tifffile

    options = dict(width=768, bits=16, format="tiff", color="source", acceleration="cpu")
    ctx.space(sum(stitch.export_requirements(state.data, state.pano["native"], options)))
    export_dir = ctx.out / "render"
    export_dir.mkdir()
    target = ctx.out / "adopted.tif"
    stitch.render_export(state.paths, state.data, state.pano["native"], options, export_dir,
                         target, ctx.progress, ctx.cancelled)
    result = ctx.describe(target)
    assert result["bits"] == 16 and result["profile"] == state.pano["profile"]
    doc["base"] = dict(result, origin="pano")
    record = worker.stitch_record(doc)
    chart, _, _ = stitch_meteor.geometry(record)
    assert chart["size"] == [state.pano["width"], state.pano["height"]]
    assert ("pose" in chart) == (state.spec is not None)
    with tifffile.TiffFile(target) as tiff:
        page = tiff.pages[0]
        samples = page.asarray(maxworkers=2)[::8, ::8, :3]
        assert page.extrasamples == (tifffile.EXTRASAMPLE.UNASSALPHA,)
    non8 = int(np.count_nonzero(samples % 257))
    assert non8 > 500
    return {"size": [result["width"], result["height"]], "bits": result["bits"],
            "icc": result["icc"], "samples_between_8bit_steps": non8}


if __name__ == "__main__":
    main()
