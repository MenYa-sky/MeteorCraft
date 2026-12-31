"""Read TIFF directories only. No engine, pixel decode, caches or classification."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import io
import os
from pathlib import Path
import time
import uuid

from processing import changed, fresh, install_photo, verify

_reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiff-headers")


def header(path, role):
    from PIL import ImageCms
    from tiff_reader import TiffRaster
    # Validate the supplied path before the raster resolves any parents.
    from project_package import _plain
    try:_plain(Path(path).absolute())
    except ValueError as exc:raise ValueError("请选择普通 TIFF 文件，不支持链接或目录联接") from exc
    raster = TiffRaster(path, single_page=True)
    if raster.gray and role != "ha":
        raise ValueError("底图和流星合成需要 RGB 原片")
    icc = raster.icc
    try:
        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip() if icc else "无 ICC"
    except (OSError, ValueError, ImageCms.PyCMSError):
        name = "ICC 损坏，请检查原片"
    uid = hashlib.sha256((role + "|" + os.path.normcase(str(raster.path))).encode()).hexdigest()[:24]
    row = dict(id=uid, path=str(raster.path), stamp=list(raster.uid), role=role, enabled=True,
               width=raster.width, height=raster.height, orientation=1, channels=raster.channels,
               bits=raster.dtype.itemsize*8, icc=name, profile=hashlib.sha256(icc).hexdigest(),
               separation=50, feather=12, expansion=0, candidates=[])
    if role in ("meteor", "pano"):
        row["content_role"] = "unclassified"
    return row


class Intake:
    kind = "scan"
    automatic = cancelled = False
    first = None
    metadata_only = True
    presented = False

    def __init__(self, doc, *, paths, role, new_project=False):
        self.new_project = new_project
        self.id = uuid.uuid4().hex
        self.started = time.time()
        self.status = "读取 TIFF 信息"
        self.incoming = []
        self.future = _reader.submit(self.read, fresh() if new_project else deepcopy(doc), role, tuple(paths))

    def read(self, doc, role, paths):
        if role not in ("pano", "meteor", "ha"):
            raise ValueError("请指定素材用途")
        doc["issues"] = []
        added = shared = repeated = 0
        known = {Path(p["path"]): p for p in doc["photos"] if p["role"] == role}
        for i, path in enumerate(paths, 1):
            if self.cancelled:
                raise InterruptedError("已取消")
            self.status = f"读取信息 {i}/{len(paths)} · {Path(path).name}"
            try:
                row = header(path, role)
                verify(row)
            except Exception as exc:
                doc["issues"].append(dict(path=str(path), reason=str(exc)))
                continue
            key = Path(row["path"])
            old = known.get(key)
            if old:
                row["id"] = old["id"]
                if old["stamp"] == row["stamp"]:
                    repeated += 1
                    continue
            if self.first is None:
                self.first = row["id"]
            peer = next((p for p in doc["photos"] if p["role"] != role and p["stamp"] == row["stamp"]), None)
            if peer:shared += 1
            else:added += 1
            if role in ("pano", "meteor"):
                from background_classification import FIELDS, eligible
                if peer and peer["role"] in ("pano", "meteor"):
                    row.update({k:deepcopy(peer[k]) for k in FIELDS if k in peer})
                if eligible(row):
                    row["classification_pending"] = True
                    self.incoming.append(row["id"])
            install_photo(doc, old, row)
            known[key] = row
        self.summary = f"新增 {added} · 共用 {shared} · 重复 {repeated} · 失败 {len(doc['issues'])}"
        for error in doc["issues"]:
            self.summary += "\n" + Path(error["path"]).name + " · " + error["reason"]
        if added or shared or doc['issues']:
            doc['import_summary'] = self.summary
        if self.new_project and not doc["photos"]:
            raise ValueError(doc["issues"][0]["reason"] if doc["issues"] else "没有可用的素材，已保留当前工程")
        return doc

    def slow(self):
        return time.time() - self.started >= .4

    def progress(self):
        return self.status

    def cancel(self):
        self.cancelled = True

    def finish(self):
        if not self.future.done():
            return None
        if self.cancelled:
            raise InterruptedError("已取消，本次结果未采用")
        return self.future.result()
