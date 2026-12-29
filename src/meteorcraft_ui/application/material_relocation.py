"""Rebind verified, moved inputs without fitting cameras or blending again."""
from base64 import b64decode, b64encode
from hashlib import sha256
from pathlib import Path

from .project_package import _map_document


def _records(meta):
    def include(record):
        if record and record.get("stitch_geometry"):
            yield record
            for key in ("rotation_origin", "local_origin"):
                yield from include(record.get(key))

    for name in ("stitch_preview", "generated_reference", "selected_reference"):
        yield from include(meta.get(name))
    yield from include((meta.get("ha_adoption") or {}).get("panorama"))


def verified_moves(document, plan):
    """Legacy projects sign TIFFs with the byte count and nanosecond timestamp."""
    meta = document.get("meteorcraft_ui", {})
    records = list(_records(meta))
    if not records:
        return {}
    stamps = set()
    for record in records:
        for stamp in record["stitch_geometry"]["sources"]:
            stamps.add(tuple(stamp))
    for layer in (meta.get("ha") or {}).get("layers", []):
        if layer.get("signature"):
            stamps.add((layer["path"], *layer["signature"]))
    recorded_paths = {stamp[0] for stamp in stamps}
    moves = {}
    for row in document["sources"]:
        if row["id"] not in plan.matches:
            continue
        old, updates, signed = plan.matches[row["id"]]
        if old.is_file() or (row.get("bit_depth") and row["bit_depth"] != updates["bit_depth"]):
            continue
        previous = (str(old), *signed[1:])
        binding = row.get("binding") or []
        if previous in stamps or (len(binding) == 3 and binding[1] == list(previous)):
            moves[str(old)] = signed
        elif str(old) in recorded_paths and row["id"] != plan.explicit_id:
            # A same-name replacement must not invalidate the rest of a folder recovery.
            del plan.matches[row["id"]]
            plan.issues.append({"path": str(old), "reason": "文件大小或修改时间不符，请单独核对。"})
    return moves


def _rewrite_pto(data, before, after):
    """Only the quoted filename on each ordered Hugin input line may change."""
    from meteor_align.desktop_stitch import _PTO_IMAGE
    if len(_PTO_IMAGE.findall(data)) != len(before):
        raise ValueError("拼接文件与保存的原片数量不符。")
    rows = iter(zip(before, after))

    def replace(match):
        old, new = next(rows)
        for codec in ("utf8", "mbcs"):
            try:
                if Path(match[2].decode(codec)) == Path(old[0]):
                    break
            except (UnicodeError, LookupError):
                continue
        else:
            raise ValueError("拼接文件的原片顺序与工程不符。")
        if old[0] == new[0]:
            return match[0]
        return match[1] + Path(new[0]).as_posix().encode("utf8") + match[3]

    return _PTO_IMAGE.sub(replace, data)


def relocate(document, moves, files_dir):
    """Rebuild path-dependent keys. Old content-addressed assets remain available for undo."""
    from meteor_align.preview_seams import PreviewSeams
    from meteor_align.project import signature
    from .reference_actions import _plain_path, _save_preview_asset

    root = files_dir / "panoramas"
    meta = document["meteorcraft_ui"]
    assets = {}

    def verified(stamp, suffix):
        path = _plain_path(Path(stamp[0]))
        if path.parent != root or path.suffix != suffix or signature(path) != stamp:
            raise ValueError("工程内的底图资料已变化。")
        data = path.read_bytes()
        if sha256(data).hexdigest() != path.stem:
            raise ValueError("工程内的底图资料校验失败。")
        return data

    def remap(value, stamp):
        if stamp is None:
            return moves[value][0] if value in moves else value
        if value in moves and moves[value][1:] == list(stamp):
            return moves[value].copy()
        replacement = assets.get((value, *stamp))
        return replacement.copy() if replacement else [value, *stamp]

    seen = set()
    for record in _records(meta):
        geometry = record["stitch_geometry"]
        before = geometry["sources"]
        after = [remap(s[0], s[1:]) for s in before]
        if after == before:
            continue
        pto, archive = geometry["pto"], record.get("preview_ownership")
        identity = (tuple(pto), tuple(map(tuple, before)), tuple(record["image_signature"]), tuple(archive or ()))
        if identity in seen:
            continue
        seen.add(identity)
        suffix = ".mcs" if Path(pto[0]).suffix == ".mcs" else ".pto"
        old = verified(pto, suffix)
        if archive or suffix == ".mcs":
            pixels = verified(record["image_signature"], ".tif")
        if suffix == ".mcs":
            from meteor_align.native29 import rebind_sources
            new = rebind_sources(old, before, after, pixels)
        else:
            new = _rewrite_pto(old, before, after)
        assets[tuple(pto)] = signature(_save_preview_asset(root, new, suffix))
        if archive:
            key = PreviewSeams.ownership_key(old, pixels, before)
            owners = PreviewSeams.archive_owners(verified(archive, ".npz"), key, old)
            if owners is None:
                raise ValueError("接缝与原底图不匹配，无法安全迁移。")
            key = PreviewSeams.ownership_key(new, pixels, after)
            encoded = PreviewSeams.encode_owners(key, owners)
            assets[tuple(archive)] = signature(_save_preview_asset(root, encoded, ".npz"))

    # Includes the adopted frame, mask, meteor base_identity, Hα recipe and draft.
    rebound = _map_document(document, remap)
    solution = meta.get("camera_solution") or {}
    before = solution.get("sources", [])
    if before and all(len(s) == 5 for s in before):
        after = []
        for stamp in before:
            moved = moves.get(stamp[0])
            if moved and moved[1:] == stamp[1:3]:
                info = Path(moved[0]).stat()
                after.append([*moved, info.st_dev, info.st_ino])
            else:
                after.append(stamp)
        if after != before:
            data = b64decode(solution["pto"], validate=True)
            if sha256(data).hexdigest() != solution["sha256"]:
                raise ValueError("已保存的相机解校验失败。")
            data = _rewrite_pto(data, before, after)
            rebound["meteorcraft_ui"]["camera_solution"].update(
                sources=after, pto=b64encode(data).decode("ascii"), sha256=sha256(data).hexdigest())
    return rebound
