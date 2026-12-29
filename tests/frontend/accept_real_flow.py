"""Run one checkpoint of a real-photo acceptance case through the Qt controllers.

The case JSON supplies "materials" rows with path, usage, and confirmed role.
Optional "calibration" points to a historical project for the same TIFF.
Use "solve": true on a row that needs a fresh solve while retaining its archived
calibration sky region. Ground rows need no star model. The "mode" defaults to
"local"; "solver" supplies settings for the real solve phase.

Named "stages" specify participating base "roles" and an optional "exclude" source ID list. Run intake, solve where needed, then
use select --stage NAME to record chosen base participants.
Set "reference" to {"path": "external.tif", "model": "external-model.json"}
and run the reference phase to verify and bind a common TIFF before meteor work.
Paths in the case, including optional "protect" paths, are case-file-relative.
For the review phase pass a decisions JSON with the SHA-256 of candidates.json
and an "accept" map from source ID to confirmed candidate IDs. All remaining
candidates are rejected. Optional "manual" rows supply source_id, project and
polygon indices for separately confirmed historical regions on the same image.
"""

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import re
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
import threading
import time
from uuid import uuid4
from unittest.mock import patch

import numpy as np
from PIL import Image
import tifffile
from PyQt6 import QtWidgets
from PyQt6.QtTest import QTest

from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import calibration_actions, reference_actions
from meteorcraft_ui.application.meteors import review_for
from meteorcraft_ui.application.project_package import read_package, write_package
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.window import MainWindow


PHASES = (
    "intake", "solve", "select", "reference",
    "detect", "review", "views", "inspect-b", "export-b", "audit",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def save_json(path, data):
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def directory_bytes(path):
    size = 0
    for directory, children, files in os.walk(path):
        base = Path(directory)
        children[:] = [name for name in children if not reparse(base / name)]
        size += sum((base / name).stat().st_size for name in files if not reparse(base / name))
    return size


def reparse(path):
    return bool(getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def check_evidence_directory(root, directory):
    current = root
    for part in (None, *directory.relative_to(root).parts):
        if part is not None:
            current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        require(not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                and stat.S_ISDIR(info.st_mode), f"Evidence directory must not redirect: {current}")
    require(directory.resolve() == directory.absolute(), "Evidence path resolves outside its expected location")
    if directory.is_dir():
        require(all(not reparse(path) for path in directory.iterdir()), "Evidence entries must not redirect")
        require(all(not path.is_file() or path.stat().st_nlink == 1 for path in directory.iterdir()),
                "Evidence files must not share hard links")


def panorama_pixel_evidence(path, size, overview):
    """Measure TIFF opacity one stripe at a time without decoding a full copy."""
    width, height = size
    pixels = tifffile.memmap(path, mode="r")
    require(pixels.shape == (height, width, 4) and pixels.dtype == np.uint16,
            f"Unexpected pixel layout for panorama audit: {path}")
    zero = opaque = other = transparent_color = 0
    bounds = [width, height, -1, -1]
    for top in range(0, height, 32):
        block = pixels[top:top + 32]
        alpha = block[:, :, 3]
        covered = alpha > 0
        exposed = int(np.count_nonzero(covered))
        full = int(np.count_nonzero(alpha == 65535))
        zero += alpha.size - exposed
        opaque += full
        other += exposed - full
        transparent_color += int(np.count_nonzero(np.any(block[:, :, :3] != 0, axis=2) & ~covered))
        if exposed:
            columns = np.flatnonzero(covered.any(axis=0))
            rows = np.flatnonzero(covered.any(axis=1))
            bounds = [min(bounds[0], int(columns[0])), min(bounds[1], top + int(rows[0])),
                      max(bounds[2], int(columns[-1]) + 1), max(bounds[3], top + int(rows[-1]) + 1)]
    require(opaque + other > 0, f"Panorama contains no visible pixels: {path}")
    step = max(1, (max(width, height) + 1599) // 1600)
    Image.fromarray((pixels[::step, ::step] // 257).astype(np.uint8)).save(overview)
    return {"size": list(size), "alpha_zero": zero, "alpha_soft": other, "alpha_opaque": opaque,
            "transparent_pixels_with_rgb": transparent_color, "visible_bounds_xyxy": bounds,
            "coverage_fraction": (opaque + other) / (width * height), "overview": overview,
            "scope": "TIFF pixels and alpha coverage; review the image for alignment, seams and terrain quality"}


class ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
        ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
        ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
        ("executable", wintypes.WCHAR * 260),
    ]


class MemoryCounters(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "peak_rss", "rss", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged",
            "quota_nonpaged", "commit", "peak_commit", "private",
        )
    ]


class StageMemory:
    """Sample simultaneous tree usage and retain each process's Windows peak counters."""

    def __init__(self, available_memory):
        self.stop = threading.Event()
        self.root = os.getpid()
        self.available_memory = available_memory
        self.data = {"peak_tree_rss_bytes": 0, "peak_tree_private_bytes": 0,
                     "min_available_bytes": available_memory(), "processes": {}, "samples": 0}
        self.error = None
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
        self.kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        for api in (self.kernel.Process32FirstW, self.kernel.Process32NextW):
            api.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessEntry))
        self.kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        self.memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _processes(self):
        snapshot = self.kernel.CreateToolhelp32Snapshot(2, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        entry = ProcessEntry(size=ctypes.sizeof(ProcessEntry))
        table = {}
        try:
            found = self.kernel.Process32FirstW(snapshot, ctypes.byref(entry))
            while found:
                table[entry.pid] = (entry.parent, entry.executable)
                found = self.kernel.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            self.kernel.CloseHandle(snapshot)
        pids = {self.root}
        while True:
            expanded = pids | {pid for pid, (parent, _) in table.items() if parent in pids}
            if expanded == pids:
                return {pid: table[pid][1] for pid in pids & table.keys()}
            pids = expanded

    def _sample(self):
        rss, private = 0, 0
        for pid, name in self._processes().items():
            handle = self.kernel.OpenProcess(0x0410, False, pid)
            if not handle:
                continue
            try:
                counters = MemoryCounters(size=ctypes.sizeof(MemoryCounters))
                if self.memory_info(handle, ctypes.byref(counters), counters.size):
                    rss += counters.rss
                    private += counters.private
                    row = self.data["processes"].setdefault(pid, {"name": name, "parent_qt": pid == self.root})
                    for name, value in (("os_peak_rss_bytes", counters.peak_rss),
                                        ("os_peak_commit_bytes", counters.peak_commit)):
                        row[name] = max(row.get(name, 0), value)
            finally:
                self.kernel.CloseHandle(handle)
        self.data["peak_tree_rss_bytes"] = max(self.data["peak_tree_rss_bytes"], rss)
        self.data["peak_tree_private_bytes"] = max(self.data["peak_tree_private_bytes"], private)
        self.data["min_available_bytes"] = min(self.data["min_available_bytes"], self.available_memory())
        self.data["samples"] += 1

    def _run(self):
        try:
            while not self.stop.is_set():
                self._sample()
                self.stop.wait(.15)
        except OSError as error:
            self.error = str(error)

    def __enter__(self):
        self.thread.start()
        return self.data

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if self.error:
            self.data["sampling_error"] = self.error


class Acceptance:
    def __init__(self, args):
        self.args = args
        self.case = read_json(args.case)
        self.session = ProjectSession(args.backend_root)
        from meteor_align.render_resources import available_memory

        self.available_memory = available_memory
        self.backend = self.session._backend
        self.window = MainWindow()
        self.window.resize(1280, 800)
        self.controller = ProjectController(self.session, self.window)
        self.results = []
        self.window.show()
        self.project = args.run_root / "real.mcproj"
        self.evidence = args.run_root / "evidence"
        self.delivery = args.run_root / "delivery"
        self.protection = self.evidence / "protected.json"
        self.path_materials = {self.case_path(row["path"]): row for row in self.case["materials"]}
        require(len(self.path_materials) == len(self.case["materials"]), "Duplicate material path in case")
        self.calibration = {}
        self.archives = {}
        self.mode = self.case.get("mode", "local")
        require(self.mode in ("local", "surround"), "Unknown panorama mode in case")
        self.stage = args.stage
        stages = self.case.get("stages", {})
        require(isinstance(stages, dict), "Case stages must be a map")
        if self.stage is not None:
            require(re.fullmatch(r"[a-zA-Z0-9_-]+", self.stage) and self.stage in stages,
                    "Stage must be a configured name with letters, digits, underscores or hyphens")
        self.stage_spec = stages[self.stage] if self.stage is not None else {}
        require(isinstance(self.stage_spec, dict), "Case stage must be a map")
        self.stage_evidence = (self.evidence / "stages" / self.stage) if self.stage else self.evidence
        self.selection_evidence = self.stage_evidence
        if args.attempt is not None:
            require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.attempt), "Invalid evidence attempt name")
            require(args.phase in ("inspect-b", "export-b"),
                    "Evidence attempts are for export checks and deliveries")
            self.stage_evidence = self.stage_evidence / "attempts" / args.attempt
        require(args.phase != "select" or self.stage, "Selection requires --stage")
        require(not self.stage or args.phase not in ("intake", "solve", "audit"),
                "Intake, solve and audit operate on the whole acceptance project")
        require(not args.exclude_source or args.phase == "select", "--exclude-source is only allowed for selection")
        for row in self.path_materials.values():
            require(row["role"] in ("sky", "mixed", "ground"), "Case requires a confirmed material role")
            require(row["usage"] in ("base", "meteor", "both"), "Unknown material usage")
            for key in ("base_enabled", "meteor_enabled", "solve"):
                require(key not in row or type(row[key]) is bool, f"Material {key} must be true or false")

        apply_result = self.session.apply_processing_result

        def capture(request, result):
            applied = apply_result(request, result)
            self.results.append({key: value for key, value in applied.items() if key != "pixels"})
            return applied

        self.session.apply_processing_result = capture

    def case_path(self, value):
        return (self.args.case.parent / value).resolve(strict=True)

    def wait(self, done):
        end = time.monotonic() + self.args.timeout
        while not done():
            if time.monotonic() > end:
                self.controller.processing.cancel()
                self.controller.cancel_import()
                raise TimeoutError("Timed out waiting for the Qt task")
            QTest.qWait(50)

    def idle(self):
        self.wait(lambda: not (self.controller.busy or self.controller._preview_thread
                               or self.controller.meteors.pending
                               or self.controller.exports.pending or self.controller.tasks.running))

    def run(self, kind, **options):
        self.idle()
        print(f"Starting {kind}", flush=True)
        start = len(self.results)
        require(self.controller.processing.start(kind, **options), self.window._banner_text.text())
        self.idle()
        rows = [row for row in self.results[start:] if row["kind"] == kind]
        require(rows and rows[-1]["state"] == "completed", rows or self.window._banner_text.text())
        print(f"{kind}: {rows[-1]['message']}", flush=True)
        return rows[-1]

    def archived_source(self, image, row):
        fields = {}
        evidence = {"status": "not_applicable" if row["role"] == "ground" else "pending"}
        if not row.get("calibration"):
            return fields, evidence
        project_path = self.case_path(row["calibration"])
        self.calibration[project_path] = True
        evidence["project"] = project_path
        if row["role"] == "ground":
            return fields, evidence

        if project_path not in self.archives:
            self.archives[project_path] = self.backend.load(project_path)
        document = self.archives[project_path]
        archived = next((source for source in document["sources"] if Path(source["path"]) == image), None)
        reference = document.get("reference") and Path(document["reference"]) == image
        require(archived is not None or reference, f"Archived project does not contain {image}: {project_path}")
        archived = archived or {}
        region = archived.get("calibration_sky_region")
        if region is not None:
            require(isinstance(region, dict) and region.get("source_signature") == self.backend.signature(image),
                    f"Calibration sky region signature mismatch: {image}")
            fields["calibration_sky_region"] = region
        if row["role"] == "mixed" or archived.get("sky_edge_exclusion_required") or region is not None:
            fields["sky_edge_exclusion_required"] = True
        if row.get("solve"):
            evidence["calibration_sky_region_reused"] = region is not None
            return fields, evidence

        record = archived.get("astrometry") or (document.get("reference_astrometry") if reference else None)
        require(record, f"Missing archived astrometry for {image} in {project_path}; mark solve:true if intentional")
        if record.get("sky_region") and row["role"] == "sky":
            fields["sky_edge_exclusion_required"] = True
        origin = (project_path.parent / record["origin"]).resolve(strict=True)
        require(record["image_signature"] == self.backend.signature(image), f"Astrometry signature mismatch: {image}")
        verified = self.backend.preparation.astrometry.inspect_model(origin, image)
        require(verified["payload"] == record["payload"], f"Astrometry payload differs from origin: {origin}")
        preserve = {**record, "origin": str(origin)}
        self.backend.preparation._check_model(
            {"path": str(image), "content_role": row["role"], **fields}, preserve,
        )
        self.calibration[origin] = True
        fields["astrometry"] = preserve
        evidence.update(status="archived", origin=origin, roundtrip=verified["report"],
                        historical_report=record.get("report"), region=record.get("sky_region"),
                        calibration_sky_region_reused=region is not None)
        return fields, evidence

    def inventory(self):
        rows = []
        for source in self.session.project["sources"]:
            record = source.get("astrometry")
            bound = self.backend.preparation.astrometry.model_current(record, source["path"])
            rows.append({
                "id": source["id"], "path": source["path"], "usage": source["usage"],
                "role": source["content_role"], "base_enabled": self.backend.enabled(source, "base"),
                "meteor_enabled": self.backend.enabled(source, "meteor"),
                "astrometry": ("current" if bound else
                               "not_applicable" if source["content_role"] == "ground" else "missing_or_stale"),
                "sky_edge_exclusion_required": bool(source.get("sky_edge_exclusion_required")),
                "has_manual_calibration_sky_region": source.get("calibration_sky_region") is not None,
                "last_catalog_solve": source.get("last_catalog_solve"),
            })
        return rows

    def reference_files(self):
        spec = self.case.get("reference")
        require(isinstance(spec, dict) and all(isinstance(spec.get(key), str) and spec[key]
                                               for key in ("path", "model")),
                'Provide case reference with "path" and "model"')
        return self.case_path(spec["path"]), self.case_path(spec["model"])

    def reference(self):
        image, model_file = self.reference_files()
        manifest = read_json(self.protection)
        for path in (image, model_file):
            require(manifest.get(str(path)) == digest(path), f"Protected reference file changed: {path}")
        selected = reference_actions.inspect_image(self.session, image)
        reference_actions.apply(self.session, calibration_actions.capture(self.session), selected)
        captured = calibration_actions.capture(self.session)
        record, model = reference_actions.inspect_model(self.session, captured, model_file)
        reference_actions.apply(self.session, captured, record, model)
        require(self.session.meteor_status["valid_base"], self.session.meteor_status)
        return {"image": image, "model": model_file, "size": record["size"]}

    def initial_hashes(self):
        protected = {self.args.case, *self.path_materials, *self.calibration}
        protected.update(self.case_path(path) for path in self.case.get("protect", []))
        if "reference" in self.case:
            protected.update(self.reference_files())
        for path in protected:
            require(path.is_file() and not path.is_relative_to(self.args.run_root),
                    f"Input must be a file outside the new acceptance run: {path}")
        return {str(path): digest(path) for path in sorted(protected)}

    def intake(self):
        resuming = self.project.exists()
        require(not resuming or self.protection.exists(), "Existing project lacks the intake protection record")
        model_evidence, records = {}, {}
        for image, row in self.path_materials.items():
            fields, checked = self.archived_source(image, row)
            records[image] = fields
            model_evidence[str(image)] = checked
        manifest = self.initial_hashes()
        if self.protection.exists():
            require(read_json(self.protection) == manifest, "Protected inputs changed since first intake")
        else:
            save_json(self.protection, manifest)
        if resuming:
            require(self.controller.open_project(self.project), self.window._banner_text.text())
            require(all(Path(source["path"]) in self.path_materials for source in self.session.project["sources"]),
                    "Unexpected sources in the existing acceptance project")
        else:
            self.session.create(self.project.stem, self.project.parent)
            self.controller._refresh()
        for purpose in ("base", "meteor"):
            paths = [path for path, row in self.path_materials.items() if row["usage"] in (purpose, "both")]
            if paths:
                # The case supplies confirmed roles below.
                with patch.object(self.controller.processing.flow, "_review", return_value=False):
                    require(self.controller.import_materials(paths, purpose), self.window._banner_text.text())
                    self.idle()
        sources = self.session.project["sources"]
        require({Path(source["path"]) for source in sources} == self.path_materials.keys(),
                "Unexpected result from Qt TIFF import")
        for source in sources:
            row = self.path_materials[Path(source["path"])]
            require(source["usage"] == row["usage"], f"Incorrect usage after import: {source['id']}")
            self.session.set_material_role(source["id"], row["role"])
            for purpose in ("base", "meteor"):
                if f"{purpose}_enabled" in row and self.backend.belongs(source, purpose):
                    self.session.set_material_enabled(source["id"], purpose, row[f"{purpose}_enabled"])
        self.session.set_panorama_mode(self.mode)
        self.controller._refresh()
        require(self.controller.save(), self.window._banner_text.text())
        self.session.close()
        with TemporaryDirectory(dir=self.args.cache_root) as workspace:
            document = read_package(self.project, workspace)
            for source in document["sources"]:
                source.update(records[Path(source["path"])])
            write_package(self.project, document, workspace)
        require(self.controller.open_project(self.project), self.window._banner_text.text())
        inventory = self.inventory()
        return {"project": self.project, "mode": self.mode, "astrometry": model_evidence, "sources": inventory,
                "role_counts": dict(Counter(row["role"] for row in inventory))}

    def solve(self):
        settings = self.case.get("solver", {})
        require(isinstance(settings, dict), "Case solver settings must be a map")
        sources = {row["id"]: row for row in self.inventory() if row["base_enabled"]}
        result = self.run("solve", settings=settings)
        items = result.get("items", [])
        require(len(items) == len(sources) and {row["id"] for row in items} == sources.keys(),
                "The solver did not audit every participating source")
        inventory = self.inventory()
        saved = {row["id"]: row for row in inventory}
        for item in items:
            source = saved[item["id"]]
            if source["role"] == "ground":
                require(item["state"] == "skipped" and source["astrometry"] == "not_applicable",
                        f"Ground frame has an unexpected stellar solve: {source['id']}")
            elif item["state"] in ("solved", "reused"):
                require(source["astrometry"] == "current", f"Solved model was not retained: {source['id']}")
            else:
                require(item["state"] == "failed", f"Unexpected stellar solve status: {item}")
        return {**result, "sources": inventory}

    def selection(self):
        roles = self.stage_spec.get("roles")
        require(isinstance(roles, list) and roles and set(roles) <= {"sky", "mixed", "ground"}
                and len(set(roles)) == len(roles), "Stage needs distinct, confirmed base roles")
        original = self.session.project
        sources = {source["id"]: source for source in original["sources"]}
        eligible = {
            key for key, source in sources.items()
            if self.backend.belongs(source, "base") and source["content_role"] in roles
            and self.path_materials[Path(source["path"])].get("base_enabled", True)
        }
        excluded = self.stage_spec.get("exclude", [])
        require(isinstance(excluded, list) and all(isinstance(value, str) for value in excluded),
                "Stage exclude must be a list of source IDs")
        excluded = set(excluded) | set(self.args.exclude_source)
        require(excluded <= eligible, f"Excluded sources are not eligible for this stage: {sorted(excluded - eligible)}")
        selected = eligible - excluded
        require(selected, "No base materials remain in the selected stage")
        previous = {key for key, source in sources.items() if self.backend.enabled(source, "base")}
        for key in sorted(previous ^ selected):
            self.session.set_material_enabled(key, "base", key in selected)
        self.controller._refresh()
        inventory = self.inventory()
        enabled = {row["id"] for row in inventory if row["base_enabled"]}
        require(enabled == selected, "Saved stage participation disagrees with the requested selection")
        return {"stage": self.stage, "roles": roles, "base_participants": sorted(selected),
                "base_role_counts": dict(Counter(row["role"] for row in inventory if row["base_enabled"])),
                "excluded": [row for row in inventory if row["id"] in excluded], "sources": inventory}

    def check_selection(self):
        if not self.stage or self.args.phase == "select":
            return
        path = self.selection_evidence / "select.json"
        require(path.is_file(), f"Select stage {self.stage} first")
        record = read_json(path)
        active = sorted(row["id"] for row in self.inventory() if row["base_enabled"])
        require(record["status"] == "completed" and record["result"]["base_participants"] == active,
                f"The current project no longer matches selected stage {self.stage}")

    def detect(self):
        review = review_for(self.session.project)
        if review.get("status") == "ready":
            result = {"resumed": True, "message": "Reusing the saved detector results for candidate evidence"}
        else:
            result = self.run("meteor_detect", purpose="meteor")
            require(self.controller.save(), self.window._banner_text.text())
            review = review_for(self.session.project)
        frames = review["frames"]
        save_json(self.evidence / "candidates.json", {
            key: {field: value for field, value in frame.items() if field != "astrometry"}
            for key, frame in frames.items()
        })
        roi = {}
        for source in self.session.project["sources"]:
            source_id = source["id"]
            candidates = frames.get(source_id, {}).get("candidates", [])
            if not candidates:
                continue
            try:
                pixels = tifffile.memmap(source["path"], mode="r")
            except ValueError:
                pixels = tifffile.imread(source["path"])
            height, width = pixels.shape[:2]
            for candidate in candidates:
                key = f"{source_id}-{candidate['id']}"
                polygon = np.asarray(candidate["polygon"])
                left, top = np.maximum(0, np.floor(polygon.min(axis=0)).astype(int) - 36)
                right, bottom = np.minimum((width, height), np.ceil(polygon.max(axis=0)).astype(int) + 37)
                crop = pixels[top:bottom, left:right]
                image = self.backend._display_rgb(crop)
                Image.fromarray(image).save(self.evidence / f"{key}.png")
                roi[key] = [int(left), int(top), int(right), int(bottom)]
            del pixels
        save_json(self.evidence / "candidate-rois.json", roi)
        return result

    def review(self):
        require(self.args.decisions is not None, "Specify explicit reviewed candidate and/or manual selections")
        decisions = read_json(self.args.decisions)
        candidates_file = self.evidence / "candidates.json"
        require(decisions["candidate_sha256"] == digest(candidates_file), "Reviewed candidates no longer match")
        accepted = decisions.get("accept", {})
        manual = decisions.get("manual", [])
        frames = review_for(self.session.project)["frames"]
        require(accepted.keys() <= frames.keys(), "Unknown source in accepted candidates")
        require(any(accepted.values()) or manual, "At least one human-confirmed meteor is required")
        for source_id, frame in frames.items():
            selected = set(accepted.get(source_id, ()))
            require(selected <= {candidate["id"] for candidate in frame["candidates"]},
                    f"Unknown accepted candidate in {source_id}")
            for candidate in frame["candidates"]:
                status = "accepted" if candidate["id"] in selected else "rejected"
                self.controller.meteors.decide(source_id, candidate["id"], status)
                require(not self.window._banner_text.text(), self.window._banner_text.text())
        for entry in manual:
            source_id = entry["source_id"]
            archive = (self.args.decisions.parent / entry["project"]).resolve(strict=True)
            require(str(archive) in read_json(self.protection), "Manual source project was omitted from protected hashes")
            edit = self.session.create_manual_edit(source_id)
            legacy = next(source for source in self.backend.load(archive)["sources"] if source["path"] == edit["path"])
            require(legacy.get("astrometry", {}).get("image_signature") == edit["signature"],
                    f"Historical manual region lacks a matching source signature: {source_id}")
            for index in entry["indices"]:
                edit = self.session.create_manual_edit(source_id)
                polygon = legacy["polygons"][index]
                existing = edit["polygons"]
                if polygon not in existing:
                    self.controller.meteors.apply_manual(edit, [*existing, polygon])
                require(not self.window._banner_text.text(), self.window._banner_text.text())
            self.controller.meteors.manual_parameters(source_id, {
                key: legacy[key] for key in ("expansion_px", "feather_px")
            })
            require(not self.window._banner_text.text(), self.window._banner_text.text())
        require(self.session.meteor_status["can_adopt"], self.session.meteor_status)
        result = self.run("meteor_adopt", purpose="meteor")
        return {**result, "confirmation": decisions, "decisions_sha256": digest(self.args.decisions)}

    def views(self):
        source_id, candidate_id = self.args.view_source, self.args.view_candidate
        require(source_id and candidate_id, "Specify a reviewed source and selection")
        page = self.window._meteors
        self.window._navigate("materials")
        self.idle()
        page.select(source_id, candidate_id)
        page.set_view("source")
        require((page.source_id, page.candidate_id) == (source_id, candidate_id), "Selection is unavailable")
        records = {}
        for view in ("source", "aligned", "composite"):
            started = len(self.results)
            if view == "source":
                self.window._navigate("meteors")
            else:
                page.set_view(view)
            self.wait(lambda: any(row["kind"] == "meteor_preview" for row in self.results[started:]))
            self.idle()
            image, state = page._preview
            require(image is not None and not image.isNull() and state.get("state") == "completed"
                    and state.get("view") == view, self.window._banner_text.text() or state)
            target = self.evidence / f"meteor-{view}.png"
            require(image.save(str(target)), f"Could not save {target}")
            records[view] = {**state, "image": target, "display_size": [image.width(), image.height()]}
        return records

    def export(self, publish):
        self.controller.exports.settings({"output_directory": str(self.delivery)})
        inspection = self.run("export_inspect")["inspection"]
        require(inspection["can_export"], inspection)
        if not publish:
            return inspection
        result = self.run("export_run")
        delivery = self.session.export_status["delivery"]
        require(delivery, "Completed export did not report published files")
        files = [Path(file["path"]) for file in delivery["files"]]
        require(len(files) == 3, f"Incorrect registered deliverables: {files}")
        for path in files:
            require(path.is_relative_to(self.delivery), f"Output escaped new delivery directory: {path}")
            with tifffile.TiffFile(path) as tif:
                page = tif.pages[0]
                width, height = inspection["size"]
                require(len(tif.pages) == 1 and page.shape == (height, width, 4) and page.dtype == np.uint16
                        and tuple(map(int, page.extrasamples)) == (2,) and 34675 in page.tags
                        and int(page.tags["ResolutionUnit"].value) == 2
                        and all(page.tags[key].value == (300, 1) for key in ("XResolution", "YResolution")),
                        f"Incorrect TIFF format: {path}")
        result_data = {"result": result, "inspection": inspection, "files": files,
                       "sha256": {str(path): digest(path) for path in files}}
        base = next(Path(item["path"]) for item in delivery["files"] if item["key"] == "base")
        observed, encoding = self.backend.export.final.image_info(base, allow_alpha=True)
        require(observed == list(inspection["size"]) and encoding == "srgb",
                f"Exported base must declare standard sRGB at the planned size: {base}")
        quality = panorama_pixel_evidence(base, inspection["size"], self.stage_evidence / "export-base.png")
        quality["encoding"] = encoding
        result_data["quality"] = quality
        return result_data

    def audit(self):
        expected = read_json(self.protection)
        directories = [self.evidence]
        stage_root = self.evidence / "stages"
        if stage_root.exists() or stage_root.is_symlink():
            check_evidence_directory(self.evidence, stage_root)
            directories += sorted(path for path in stage_root.iterdir() if path.is_dir())
        for directory in list(directories):
            attempts = directory / "attempts"
            if attempts.exists() or attempts.is_symlink():
                check_evidence_directory(self.evidence, attempts)
                children = sorted(path for path in attempts.iterdir() if path.is_dir())
                for child in children:
                    check_evidence_directory(self.evidence, child)
                directories += children
        for directory in directories:
            for phase in ("export-a", "export-b"):
                report = directory / f"{phase}.json"
                if not report.is_file():
                    continue
                require(not reparse(report), f"Export evidence must not redirect: {report}")
                recorded = read_json(report)
                if recorded["status"] != "completed":
                    continue
                for path, sha256 in recorded["result"]["sha256"].items():
                    require(Path(path).is_relative_to(self.delivery), f"Unexpected delivery in evidence: {path}")
                    require(path not in expected or expected[path] == sha256, f"Conflicting evidence for {path}")
                    expected[path] = sha256
        hashes = {path: digest(Path(path)) if Path(path).is_file() else None for path in expected}
        changes = [path for path in expected if expected[path] != hashes[path]]
        require(not changes, f"Protected files changed: {changes}")
        return {"protected_files": len(hashes), "sha256": hashes}

    def execute(self):
        phase = self.args.phase
        if self.args.attempt is not None:
            check_evidence_directory(self.evidence, self.stage_evidence)
        self.stage_evidence.mkdir(parents=True, exist_ok=True)
        if self.args.attempt is not None:
            check_evidence_directory(self.evidence, self.stage_evidence)
        report_path = self.stage_evidence / f"{phase}.json"
        if report_path.exists():
            prior = read_json(report_path)
            require(prior["status"] == "failed" or phase == "audit", f"Completed phase already recorded: {phase}")
        start = time.monotonic()
        report = {"status": "failed", "phase": phase, "stage": self.stage,
                  "attempt": self.args.attempt,
                  "mode": self.mode, "project": self.project,
                  "frontend_root": Path(__file__).resolve().parents[2], "backend_root": self.args.backend_root,
                  "versions": {"frontend": self.args.frontend_version, "backend": self.args.backend_version}}
        try:
            with StageMemory(self.available_memory) as measurements:
                report["memory"] = measurements
                if phase != "intake":
                    require(read_json(self.protection).get(str(self.args.case)) == digest(self.args.case),
                            "Case configuration changed since intake")
                    require(self.controller.open_project(self.project), self.window._banner_text.text())
                    self.idle()
                    require(self.session.project.get("panorama", {}).get("mode") == self.mode,
                            "Current project does not match the case panorama mode")
                    self.check_selection()
                if phase in ("inspect-b", "export-b"):
                    result = self.export(phase == "export-b")
                elif phase == "select":
                    result = self.selection()
                else:
                    result = getattr(self, phase)()
                self.idle()
                require(self.controller.save(), self.window._banner_text.text())
                report.update(status="completed", result=result)
        except Exception as error:
            report.update(error=str(error), task_results=self.results)
            raise
        finally:
            report["elapsed_seconds"] = round(time.monotonic() - start, 3)
            report["cache_bytes"] = directory_bytes(self.args.cache_root)
            report["free_disk_bytes"] = shutil.disk_usage(self.args.run_root).free
            save_json(report_path, report)
            print(f"{phase}: {report['status']}; {report['elapsed_seconds']}s; {report_path}", flush=True)
            self.controller.processing.cancel()
            self.idle()
            self.session.close()
            self.window.allow_close = True
            self.window.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    for name in ("case", "run-root", "cache-root", "backend-root"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--frontend-version", required=True)
    parser.add_argument("--backend-version", required=True)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--stage", help="Configured case stage")
    parser.add_argument("--attempt", help="Preserve a separate export check or delivery without changing the case")
    parser.add_argument("--exclude-source", action="append", default=[], help="Source ID to disable for this selection")
    parser.add_argument("--view-source")
    parser.add_argument("--view-candidate")
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()

    require(os.name == "nt", "This acceptance driver measures the Windows application")
    require(args.cache_root.parent.name == ".cache" and args.cache_root.is_absolute(),
            "Use an isolated task directory under the project's .cache")
    require(not args.run_root.is_relative_to(args.cache_root.parent) and not args.cache_root.is_relative_to(args.run_root),
            "Persistent acceptance data cannot be in the cache")
    require(directory_bytes(args.cache_root.parent) < 4_000_000_000, "Less than the 1 GB cache allocation remains")
    require(directory_bytes(args.cache_root) < 1_000_000_000, "The real acceptance cache allocation is exhausted")
    if args.phase == "intake":
        args.run_root.mkdir(parents=True, exist_ok=True)
        for name in ("evidence", "delivery"):
            (args.run_root / name).mkdir(exist_ok=True)
    require(args.run_root.is_dir(), "Run intake first")
    config = args.run_root / "runtime"
    config.mkdir(parents=True, exist_ok=True)
    path = config / "storage.json"
    if not path.exists():
        save_json(path, {"cache_mb": 900, "logs_mb": 32, "performance_mode": "custom", "max_workers": 2})
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", METEOR_CONFIG_HOME=str(config),
                      METEOR_CACHE_ROOT=str(args.cache_root))
    # The formal worker scripts own their backend import root.
    os.environ.pop("METEOR_PROJECT_DATA", None)
    prepare_qt()
    app = QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    Acceptance(args).execute()


if __name__ == "__main__":
    main()
