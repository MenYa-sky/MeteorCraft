"""Bounded, reversible changes to the two JSON representations of an open project."""
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import hashlib
import json


_MISSING = object()


def reference_key(document):
    record = document.get("meteorcraft_ui", {}).get("selected_reference") or {}
    geometry = [document.get("reference"), *(record.get(k) for k in
                ("image_signature", "stitch_geometry", "external_chart", "dependencies"))]
    return hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).digest()


def differences(old, new, path=()):
    if old == new:
        return
    if isinstance(old, dict) and isinstance(new, dict):
        for key in old.keys() | new.keys():
            yield from differences(old.get(key, _MISSING), new.get(key, _MISSING), (*path, key))
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for index, (a, b) in enumerate(zip(old, new)):
            yield from differences(a, b, (*path, index))
    else:
        yield path, old, deepcopy(new) if new is not _MISSING else _MISSING


class EditHistory:
    def __init__(self):
        self.past = deque(maxlen=40)
        self.future = []
        self.recording = False

    @contextmanager
    def edit(self, active, *, importing=False, classified=None):
        if self.recording:
            yield
            return
        before = deepcopy([active.original, active.loaded])
        self.recording = True
        try:
            yield
            changes = list(differences(before, [active.original, active.loaded]))
            if changes:
                reference = reference_key(active.loaded)
                imported = set()
                if importing:
                    report = active.loaded.get("meteorcraft_ui", {}).get("last_import_report", {})
                    imported = set(report.get("affected_ids", ()))
                if classified and self.past:
                    previous, earlier, ids = self.past[-1]
                    if previous == reference and classified <= ids:
                        # Replay classification after adding the rows, and undo it
                        # before checking/removing the original list of imports.
                        changes = earlier + changes
                        self.past.pop()
                self.past.append((reference, changes, imported))
                self.future.clear()
        finally:
            self.recording = False

    def move(self, active, redo):
        source, destination = (self.future, self.past) if redo else (self.past, self.future)
        if not source:
            return False
        reference, changes, imported = source[-1]
        documents = deepcopy([active.original, active.loaded])
        if reference != reference_key(active.loaded):
            raise ValueError("工程底图已更换，无法恢复旧底图上的编辑。")
        try:
            for path, old, new in (changes if redo else reversed(changes)):
                expected, replacement = (old, new) if redo else (new, old)
                parent = documents
                for key in path[:-1]:
                    parent = parent[key]
                key = path[-1]
                current = parent.get(key, _MISSING) if isinstance(parent, dict) else parent[key]
                if current != expected:
                    raise ValueError("编辑所依赖的数据已变化，请重新检查。")
                if replacement is _MISSING:
                    del parent[key]
                else:
                    parent[key] = deepcopy(replacement)
        except (TypeError, IndexError, KeyError) as error:
            raise ValueError("工程数据已变化，无法恢复这项编辑。") from error
        active.original, active.loaded = documents
        # A verified relocation changes the file paths in the reference itself.
        # The reverse edit must check the reference on the side we just reached.
        source.pop()
        destination.append((reference_key(active.loaded), changes, imported))
        return True


def tracked(method=None, *, importing=False):
    if method is None:
        return lambda wrapped: tracked(wrapped, importing=importing)

    @wraps(method)
    def edit(session, *args, **kwargs):
        with session.edit(importing=importing):
            return method(session, *args, **kwargs)
    return edit
