"""Recheck stage 8.1 against one signed panorama and an in-memory periodic chart."""
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
import copy
import json
import os
import sys

import numpy as np
from PIL import Image


def main(engine, project, cache, output_project=None):
    if cache.name != "pano" or cache.parent.name != "stage81" or cache.parent.parent.name != ".cache":
        raise ValueError("Use the assigned .cache/stage81/pano directory.")
    run = Path(mkdtemp(prefix="verify-stage81-", dir=cache))
    for key in ("METEOR_CACHE_ROOT", "METEOR_CONFIG_HOME", "TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(run)
    sys.path[:0] = [str(engine), str(engine / "src"), str(Path(__file__).resolve().parent)]
    from meteor_align import desktop_stitch as stitch
    from pano_preview import PreviewSession
    from processing_worker import describe, selected, stamp, verify, write_json
    import panorama_source

    def space(required):
        used = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file())
        if used + required > 85_000_000:
            raise ValueError("Cache allocation would be exceeded.")

    def change(doc, level):
        assert level == "pano_preview"
        doc["pano"] = doc["detail"] = None

    ctx = SimpleNamespace(out=run, job=run, verify=verify, stamp=stamp, changed=change,
                          selected=selected, describe=describe, cancelled=lambda: False,
                          check=lambda: None, progress=print, space=space, write_json=write_json)
    doc = json.loads(project.read_bytes())
    original = copy.deepcopy(doc)
    controller = PreviewSession(run, ctx)
    values = dict(pitch=4, roll=-3, rotation=8, left=6, top=2)
    baseline = controller.frame(doc, {}, 640)
    proxy = controller.frame(doc, values, 640)
    assert baseline["image"] != proxy["image"]
    image = Image.open(BytesIO(b64decode(proxy["image"])))
    assert max(image.size) <= 640 and image.mode == "RGBA"
    assert np.any(np.asarray(image)[..., 3])
    assert doc == original
    assert controller.frame(doc, values, 640) == proxy

    panorama_source.frame(doc, ctx, values)
    assert doc["base"] == original["base"]
    assert doc["pano"]["stamp"] != original["pano"]["stamp"]
    assert doc["pano"]["native"] == proxy["native"]
    framed = panorama_source.open_pano(doc, ctx)
    assert framed.spec["values"]["rotation"] == 8
    w, h = framed.pano["native"]
    left, top = w // 2 - 96, h // 2 - 96
    space(32_000_000)
    detail = controller.tile(doc, [left, top, left + 192, top + 192])
    native = Image.open(BytesIO(b64decode(detail["image"])))
    assert native.size == (192, 192) and np.any(np.asarray(native)[..., 3])
    panorama_source.frame(doc, ctx, {})
    assert doc["pano"]["stamp"] == original["pano"]["stamp"]

    shape = dict(bounds=[[0, 0], [255, 127]], layers=[[256, 128]] * 2, wrap=True)
    raw = b"p f2 w256 h128 v360 S0,256,0,128\ni 0\ni 1\n" + stitch._COMPOSITION_INFO + json.dumps(shape).encode() + b"\n"
    assert panorama_source.framing.allows_wrap_offset(raw)
    rainbow = np.zeros((128, 256, 4), np.uint8)
    rainbow[..., 0] = np.arange(256, dtype=np.uint8)
    rainbow[..., 3] = 255
    origin = dict(projection="equirectangular", native=[256, 128])
    outline = panorama_source.framing.outline(rainbow[..., 3])
    specs = [panorama_source.make_spec(raw, origin, outline, panorama_source._frame_values(dict(wrap_offset=angle)))
             for angle in (90, -180, 180)]
    rendered = []
    for spec in specs:
        maps = panorama_source.framing.maps(spec, (256, 128), (0, 0, 256, 128), (256, 128), native_canvas=False)
        rendered.append(panorama_source.framing.remap(panorama_source.framing.premultiplied(rainbow), *maps, np.uint8, wrap=True))
    assert np.array_equal(rendered[1], rendered[2])
    assert np.all(rendered[0][1:-1, :, 3] == 255)
    assert not np.array_equal(rendered[0], rainbow)
    if output_project:
        from hashlib import file_digest
        from panorama_frame import export

        independent = json.loads(output_project.read_bytes())
        adopted = independent["base"]
        options = dict(width=256, bits=16, format="tiff", color="source", acceleration="cpu")
        export(independent, None, ctx, options=options)
        record = independent["pano_export"]
        target = ctx.out / "ready" / record["files"][0]["path"]
        output = describe(target)
        assert output["bits"] == 16 and output["profile"] == independent["pano"]["profile"]
        assert record["size"] == [output["width"], output["height"]]
        with target.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == record["files"][0]["sha256"]
        assert independent["base"] == adopted
        print(f"原片直出 {output['width']}×{output['height']} · 16 位 TIFF · ICC 一致")
    print(json.dumps(dict(proxy=image.size, projection=original["projection"], native=framed.pano["native"],
                          detail=native.size, periodic=True, adopted_preserved=True), ensure_ascii=False))


if __name__ == "__main__":
    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
