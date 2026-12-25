"""Verified access to relative alignments and their advanced TIFF outputs."""

from meteor_align.i18n import tr
from pathlib import Path
import shutil
from uuid import uuid4

import cv2
import numpy as np
import tifffile

from ..application.manual import check_selection_signature
from ..application.meteors import selection_parameters


def check_dependencies(backend, signatures):
    if any(backend.signature(path) != signature for path, signature in signatures.items()):
        raise ValueError(tr("原图、组参考图或共同底图已变化，请重新检查相对映射。"))


def _cancel(cancelled):
    if cancelled and cancelled():
        raise InterruptedError(tr("相对处理已停止。"))


class RelativeBackend:
    def __init__(self, backend):
        self.backend = backend
        modules = backend._verified_imports(("calibration", "core", "groups", "image_input", "manual", "project"))
        self.calibration = modules["calibration"]
        self.core = modules["core"]
        self.groups = modules["groups"]
        self.validate_page = modules["image_input"].validate_page
        self.manual = modules["manual"]
        self.project = modules["project"]

    def size(self, path, *, allow_alpha):
        with tifffile.TiffFile(path) as image:
            height, width, _ = self.validate_page(image.pages[0], allow_alpha=allow_alpha, allow_associated=True)
        return width, height

    def images(self, source, reference, cancelled):
        initial = self.project.binding(source["path"], reference)
        images = []
        for path in (source["path"], reference):
            _cancel(cancelled)
            preview, size = self.project.read_preview(path)
            points = self.core.read_relative_points(path)
            images.append((preview, size, points))
        if self.project.binding(source["path"], reference) != initial:
            raise ValueError(tr("图像读取期间文件已变化，请重新开始。"))
        return images, initial

    def solve(self, project, ids, cancelled, progress=None):
        solver = self.calibration.GroupAlignment(project)
        dependencies = {}
        observed = {}
        outcomes = []
        for row in project["sources"]:
            if row["id"] not in ids:
                continue
            _cancel(cancelled)
            if progress:
                progress(tr("正在相对匹配 · {v0}", v0=row['id']))
            manual = self.manual.approved_manual(row, project["reference"])
            anchor = solver.groups[row["group_id"]]["anchor_id"]
            paths = [row["path"], project["reference"]]
            if anchor and not manual:
                paths.append(solver.sources[anchor]["path"])
            try:
                signatures = {path: self.backend.signature(path) for path in paths}
                for path, signature in signatures.items():
                    if observed.setdefault(path, signature) != signature:
                        raise InterruptedError(tr("相对匹配期间输入发生变化，请重新计算。"))
                if not manual:
                    self.groups.invalidate(row)
                mapped = solver.solve(row)
                self._check_matrix(mapped["matrix"], self.size(row["path"], allow_alpha=True))
                check_dependencies(self.backend, signatures)
                dependencies.update(signatures)
                row.update(mapped)
                outcomes.append((row["id"], self.quality(row)))
            except InterruptedError:
                raise
            except (OSError, RuntimeError, TypeError, ValueError, cv2.error) as error:
                self.groups.invalidate(row)
                row.update(status="失败", error=str(error))
                outcomes.append((row["id"], tr("失败 · ") + str(error)))
        _cancel(cancelled)
        return project, dependencies, outcomes

    @staticmethod
    def quality(row):
        metrics = row.get("metrics", {})
        mode = row.get("calibration", {}).get("mode")
        if mode == "manual":
            return (tr("人工已确认 · {v0} 对 · 拟合 P95 {v1:.2f} px · 留一最大 {v2:.2f} px", v0=metrics['point_count'], v1=metrics['fit_p95_px'], v2=metrics['leave_one_out_max_px']))
        if mode == "group_anchor":
            stage = metrics["source_to_anchor"]
            anchor = metrics["anchor_to_reference"]
            second = (tr("拟合 P95 {v0:.2f} px", v0=anchor['fit_p95_px']) if "fit_p95_px" in anchor
                      else tr("保留点 P95 {v0:.2f} px", v0=anchor['holdout_p95_px']))
            first = (tr("原图恒等映射") if "paired_stars" not in stage
                     else tr("保留点 P95 {v0:.2f} px", v0=stage['holdout_p95_px']))
            return tr("组内 {first} → 锚点到共同底图 {second}", first=first, second=second)
        if "holdout_p95_px" not in metrics:
            return tr("历史相对映射 · 无保留点质量记录")
        if "paired_stars" not in metrics:
            return tr("同一原图 · 恒等映射")
        return tr("直接匹配 · 保留点 P95 {v0:.2f} px", v0=metrics['holdout_p95_px'])

    @staticmethod
    def _check_matrix(matrix, size):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError(tr("相对矩阵无效，请重新匹配。"))
        width, height = size
        corners = np.array([[0, 0, 1], [width-1, 0, 1], [0, height-1, 1], [width-1, height-1, 1]])
        depth = corners @ matrix[2]
        if not (np.all(depth > 1e-6) or np.all(depth < -1e-6)):
            raise ValueError(tr("相对矩阵在源图内存在投影奇点，请重新匹配。"))

    def _relative_source(self, reference, source, signatures, groups, by_id):
        path = source["path"]
        signature = self.backend.signature(path)
        if signatures.setdefault(path, signature) != signature:
            raise ValueError(tr("素材在读取相对结果时已变化。"))
        calibration = source.get("calibration", {})
        group = groups[source.get("group_id", "ungrouped")]
        if (not self.project.reusable(source, reference)
                or calibration.get("group_id", group["id"]) != group["id"]):
            raise ValueError(tr("{v0} 缺少与当前共同底图一致的相对矩阵，请重新匹配。", v0=source['id']))
        if calibration.get("mode") != "manual" and calibration.get("anchor_id") != group["anchor_id"]:
            raise ValueError(tr("{v0} 的组参考图已变化，请重新匹配。", v0=source['id']))
        if calibration.get("mode") == "group_anchor":
            anchor = by_id[group["anchor_id"]]
            signature = self.backend.signature(anchor["path"])
            revision = anchor.get("calibration", {}).get("revision")
            if (calibration.get("anchor_signature") != signature
                    or calibration.get("anchor_manual_revision") != revision
                    or revision and not self.project.reusable(anchor, reference)):
                raise ValueError(tr("{v0} 的组参考图映射已变化，请重新匹配。", v0=source['id']))
            if signature != signatures.setdefault(anchor["path"], signature):
                raise ValueError(tr("组参考图在读取相对结果时已变化。"))
        source_size = self.size(path, allow_alpha=True)
        self._check_matrix(source["matrix"], source_size)
        return source_size

    def preview(self, project, sources, mode, cancelled, progress=None):
        reference = project["reference"]
        signatures = {reference: self.backend.signature(reference)}
        groups = {group["id"]: group for group in project["groups"]}
        by_id = {item["id"]: item for item in project["sources"]}
        pixels, size = self.project.read_preview(reference)
        white = max(1., float(np.percentile(pixels, 99.8)))
        ids = []
        for source in sources:
            _cancel(cancelled)
            if progress:
                progress(tr("正在合成相对预览 · {v0}", v0=source['id']))
            source_size = self._relative_source(reference, source, signatures, groups, by_id)
            image, read_size = self.project.read_preview(source["path"], preserve_alpha=True)
            if read_size != source_size:
                raise ValueError(tr("读取期间素材尺寸已变化。"))
            if mode != "overlay":
                source = self._selection(source, source_size)
            pixels = self.project.composite(pixels, size, source, image, source_size,
                                            selected_only=mode != "overlay")
            ids.append(source["id"])
        _cancel(cancelled)
        check_dependencies(self.backend, signatures)
        return self.project.display_rgb(pixels, white), ids, signatures

    def _selection(self, source, size):
        check_selection_signature(source, self.backend.signature)
        polygons = []
        limits = np.asarray(size) - 1
        for polygon in source["polygons"]:
            points = np.asarray(polygon, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                    or not np.isfinite(points).all() or (points < 0).any() or (points > limits).any()):
                raise ValueError(tr("{v0} 有超出原图范围的选区，请重新绘制。", v0=source['id']))
            polygons.append(points.tolist())
        return {**source, **selection_parameters(source), "enabled": True, "polygons": polygons}

    def inspect(self, project, sources, cancelled, progress=None):
        reference = project["reference"]
        signatures = {reference: self.backend.signature(reference)}
        groups = {group["id"]: group for group in project["groups"]}
        by_id = {item["id"]: item for item in project["sources"]}
        target_size = self.size(reference, allow_alpha=True)
        rows = []
        for source in sources:
            _cancel(cancelled)
            if progress:
                progress(tr("正在检查选区 · {v0}", v0=source['id']))
            source_size = self._relative_source(reference, source, signatures, groups, by_id)
            item = self._selection(source, source_size)
            boundary = self.project.region_status(item, source_size, target_size)
            if boundary == "outside":
                raise ValueError(tr("{v0} 的选区完全在画布外。", v0=source['id']))
            rows.append((item, boundary, self.quality(item)))
        check_dependencies(self.backend, signatures)
        return target_size, signatures, rows

    def export(self, inspected, destination, mode, allow_clip, guard, cancelled, progress=None):
        if mode not in ("individual", "merged", "both"):
            raise ValueError(tr("未知相对导出方式。"))
        size, signatures, rows = inspected
        if not rows or (not allow_clip and any(boundary == "clipped" for _, boundary, _ in rows)):
            raise ValueError(tr("请先检查导出范围并确认裁切。"))
        individual, merged = mode != "merged", mode != "individual"
        width, height = size
        if width * height * 8 >= 4_000_000_000:
            raise ValueError(tr("画布超过普通 TIFF 的大小限制。"))
        destination = Path(destination).resolve(strict=True)
        needed = (width * height * 10 + 65536) * ((len(rows) if individual else 0) + int(merged))
        if needed > shutil.disk_usage(destination).free:
            raise ValueError(tr("所选输出目录的磁盘空间不足。"))
        check_dependencies(self.backend, signatures)
        guard()
        name = tr("相对流星图层-{v0}", v0=uuid4().hex[:12])
        staging = destination / f".{name}.partial"
        target = destination / name
        staging.mkdir()
        report = {"alignment": "relative projective", "size": list(size), "mode": mode, "layers": []}
        try:
            if individual:
                for index, (item, _, _) in enumerate(rows, 1):
                    _cancel(cancelled)
                    if progress:
                        progress(tr("正在输出 {index}/{v1} · {v2}", index=index, v1=len(rows), v2=item['id']))
                    rgba, mask = f"素材-{index:04d}_RGBA.tif", f"素材-{index:04d}_mask.tif"
                    result = self.core.export_region(
                        item["path"], np.asarray(item["matrix"]), size, item["polygons"],
                        item["feather_px"], staging / rgba, staging / mask, item["expansion_px"],
                        cancelled=cancelled,
                    )
                    self._check_coverage((result,), allow_clip)
                    report["layers"].append({"source_id": item["id"], "rgba": rgba, "mask": mask, **result})
            if merged:
                rgba, mask = "相对叠加_RGBA.tif", "相对叠加_mask.tif"
                result = self.core.export_merged([item for item, _, _ in rows], size, staging / rgba,
                                                 staging / mask, progress, cancelled)
                self._check_coverage(result["sources"], allow_clip)
                report["merged"] = {**result, "rgba": rgba, "mask": mask}
            report["sources"] = [{"id": item["id"], "preflight": boundary, "quality": quality,
                                   "calibration": item.get("calibration"), "metrics": item.get("metrics")}
                                  for item, boundary, quality in rows]
            _cancel(cancelled)
            self.project.save_project(staging / "result.json", report)
            guard()
            check_dependencies(self.backend, signatures)
            _cancel(cancelled)
            staging.rename(target)
        except InterruptedError as error:
            raise InterruptedError(tr("{error}\n未发布相对图层。未完成目录 · {staging}", error=error, staging=staging)) from error
        except Exception as error:
            raise ValueError(tr("{error}\n未发布相对图层。未完成目录 · {staging}", error=error, staging=staging)) from error
        return target

    @staticmethod
    def _check_coverage(rows, allow_clip):
        if any(row["canvas_status"] == "outside" for row in rows):
            raise ValueError(tr("实际输出含完全在画布外的选区。请调整后重试。"))
        if not allow_clip and any(row["canvas_status"] == "clipped" for row in rows):
            raise ValueError(tr("实际输出检测到未经确认的裁切。请检查后重试。"))
