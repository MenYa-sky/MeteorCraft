"""Read-only import and new-copy export of MeteorCraft 1.3.1 projects."""

from contextlib import contextmanager
from copy import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
import stat
from uuid import uuid4
import zipfile
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from meteorcraft_ui.application import project_package as formal

_VERSION = "1.3.1"
_MANIFEST = {"format": "meteorcraft-project", "format_version": 1, "app_version": _VERSION}
_JSON_LIMIT = 16_000_000
_ENTRY_LIMIT = 20_000
_DIRECTORY_LIMIT = 32_000_000
_META = "meteorcraft_ui"
_ROLES = {"base": ("pano",), "meteor": ("meteor",), "both": ("pano", "meteor"), "ha": ("ha",)}
_PURPOSE = {"pano": "base", "meteor": "meteor", "ha": "ha"}
_TIFF = {".tif", ".tiff"}
_NOTES = [
    "已通过签名或坐标复核的构图、Hα 采用和球面落点可继续使用。其余附件保存在来源副本，参见逐项迁移记录。",
    "1.4 的全景几何、局部对齐、候选与手工选区、Hα 融合及导出结果保留于 1.4 工程。",
]


def _object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("工程 JSON 包含重复字段")
        data[key] = value
    return data


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("工程 JSON 包含非有限数字")
    return number


def _read_json(archive, name):
    info = archive.getinfo(name)
    if info.file_size > _JSON_LIMIT or info.compress_type != ZIP_STORED:
        raise ValueError("工程清单或文档超出支持范围")
    data = json.loads(archive.read(info).decode("utf-8"), object_pairs_hook=_object,
                      parse_float=_finite, parse_constant=_finite)
    if not isinstance(data, dict):
        raise ValueError("工程清单和文档必须是 JSON 对象")
    return data


@contextmanager
def _open(path):
    if path.suffix.lower() != ".mcproj":
        raise ValueError("请选择 MeteorCraft 1.3.1 的 .mcproj 工程")
    try:
        # Bound structured input before invoking the pinned package layout validator.
        with path.open("rb") as stream:
            directory = zipfile._EndRecData(stream)
            if (directory is None or directory[zipfile._ECD_ENTRIES_TOTAL] > _ENTRY_LIMIT
                    or directory[zipfile._ECD_SIZE] > _DIRECTORY_LIMIT):
                raise ValueError("工程包目录无效或超出支持范围")
            with ZipFile(stream) as zip_file:
                if len(zip_file.infolist()) > _ENTRY_LIMIT:
                    raise ValueError("工程包包含过多条目")
                manifest = _read_json(zip_file, "manifest.json")
                portable = _read_json(zip_file, "project.json")
        version = manifest.get("app_version")
        release = re.fullmatch(r"1\.(\d{1,2})\.(\d{1,2})",version) if isinstance(version,str) else None
        if (manifest.get("format") != _MANIFEST["format"]
                or type(manifest.get("format_version")) is not int
                or manifest["format_version"] != _MANIFEST["format_version"]
                or release is None or not (1,3) <= tuple(map(int,release.groups())) <= (3,1)):
            raise ValueError("仅支持 MeteorCraft 1.1.3 至 1.3.1 的第 1 版工程包")
        sources = portable.get("sources")
        if type(portable.get("schema_version")) is not int or portable["schema_version"] != 1:
            raise ValueError("不支持的工程文档版本")
        if not isinstance(sources, list) or not isinstance(portable.get(_META, {}), dict):
            raise ValueError("工程的素材或界面字段无效")
        ids = set()
        for row in sources:
            identity = row.get("id") if isinstance(row, dict) else None
            if (not isinstance(identity, str) or identity in ("", ".", "..")
                    or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in identity)):
                raise ValueError("工程素材缺少有效编号")
            key = identity.casefold()
            if key in ids:
                raise ValueError("工程素材编号重复")
            ids.add(key)
        with formal._open_package(path) as (archive, _):
            for info in archive.infolist():
                mode = stat.S_IFMT(info.external_attr >> 16)
                if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or info.external_attr & 0x400:
                    raise ValueError("工程包包含特殊文件")
            yield archive, portable
    except (BadZipFile, KeyError, UnicodeError, RecursionError) as error:
        raise ValueError("工程包内容无效") from error


def _archive_name(value):
    if value.startswith(("files/", "files\\")):
        formal._asset_parts(value)
        return value
    return None


def _local_path(value, directory):
    """Resolve local filenames lexically, before any filesystem access."""
    win = PureWindowsPath(value)
    if win.drive.startswith("\\") or (win.anchor and not win.is_absolute()):
        if os.name == "nt" or win.drive or value.startswith("\\"):
            raise ValueError("工程外部文件须在本地磁盘上")
    path = Path(value)
    if win.drive and not path.is_absolute():
        raise ValueError("工程文件路径与当前系统不匹配")
    for part in path.parts[int(bool(path.anchor)):]:
        if (part == ".." or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                or any(char in '<>:"|?*' or ord(char) < 32 for char in part)):
            raise ValueError("工程包含不安全的外部文件路径")
    if not value or path == Path(".") or not directory.is_absolute():
        raise ValueError("工程外部文件路径无效")
    return path if path.is_absolute() else directory / path


def _plain_file(path):
    """Refuse links/reparse points before following descendant path components."""
    if os.name == "nt":
        from ctypes import windll

        if windll.kernel32.GetDriveTypeW(path.anchor) in (0, 1, 4):
            raise ValueError("工程外部文件须在本地磁盘上")
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("工程外部文件不能通过链接或目录联接")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("工程外部文件必须是普通文件")
    return path


def _copy(source, output, ctx):
    while block := source.read(1024 * 1024):
        ctx.check()
        output.write(block)


def _binding(value, directory):
    if not isinstance(value, str) or not value:
        raise ValueError("工程素材路径无效")
    return _archive_name(value) or str(_local_path(value, directory))


def _extract_path(name, folder):
    token = hashlib.sha256(name.encode("utf-8")).hexdigest()[:32]
    return folder / "package-images" / (token + Path(name).suffix.lower())


def _media_path(value, folder):
    return _extract_path(value, folder) if _archive_name(value) else Path(value)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _number(value, limit, default):
    return value if type(value) is int and 0 <= value <= limit else default


def _layer_index(metadata, directory):
    layers = _mapping(metadata.get("ha")).get("layers", [])
    if not isinstance(layers, list):
        raise ValueError("工程 Hα 素材列表无效")
    return {_binding(row["path"], directory): row for row in layers
            if isinstance(row, dict) and isinstance(row.get("path"), str) and row["path"]}


def _material_rows(portable, directory, issues):
    metadata = portable.get(_META, {})
    layers = _layer_index(metadata, directory)
    per_role = {role: {} for role in ("base", "pano", "meteor", "ha")}
    for source in portable["sources"]:
        path = _binding(source.get("path"), directory)
        roles = _ROLES.get(source.get("usage")) if isinstance(source.get("usage"), str) else None
        if roles is None:
            issues.append({"path": path, "reason": "正式工程中尚未指定 1.4 支持的素材用途"})
            continue
        for role in roles:
            enabled = source.get(_PURPOSE[role] + "_enabled", source.get("enabled", True))
            layer = layers.get(path, {})
            if role == "ha":
                enabled = layer.get("include", enabled)
            per_role[role][path] = (enabled is True, source, layer)
    if portable.get("reference"):
        path = _binding(portable["reference"], directory)
        reference = _mapping(metadata.get("selected_reference"))
        base = {}
        if reference.get("image") and _binding(reference["image"], directory) == path:
            base["image_size"] = reference.get("size")
            base["image_signature"] = reference.get("image_signature")
        base["model_signature"] = _mapping(portable.get("reference_astrometry")).get("image_signature")
        per_role["base"][path] = (True, base, {})
        geometry = _mapping(reference.get("stitch_geometry"))
        for entry in geometry.get("sources") or []:
            if isinstance(entry, list) and len(entry) == 3 and isinstance(entry[0], str):
                key = _binding(entry[0], directory)
                if key in per_role["pano"]:
                    enabled, original, layer = per_role["pano"][key]
                    per_role["pano"][key] = enabled, dict(original, image_signature=entry), layer
    # Some older projects retain Hα files only in the Hα draft.
    for path, layer in layers.items():
        per_role["ha"].setdefault(path, (layer.get("include", True) is True, {}, layer))
    return per_role


def _recover_review(photo, source, metadata, issues, directory):
    from meteorcraft_ui.application.manual import validate_polygon
    from meteorcraft_ui.application.meteors import DECISIONS

    key=source["id"]
    review=_mapping(metadata.get("meteor_review"))
    frame=_mapping(_mapping(review.get("frames")).get(key))
    stitched=_mapping(source.get("stitch_alignment"))
    candidates=[]
    if source.get("file_size",photo["stamp"][1])!=photo["stamp"][1]:
        issues.append(dict(path=photo["path"],reason="原片大小已变化，未采用旧选区"))
        return

    def same(signed):
        if not isinstance(signed,list) or len(signed)!=3: return False
        try:
            return (_binding(signed[0],directory)==_binding(source["path"],directory) or
                    _binding(signed[0],directory)==photo["path"]) and signed[1:]==photo["stamp"][1:]
        except (ValueError,TypeError):
            return False

    def add(cid,polygon,state,manual,*,edited=False,original=None):
        if not isinstance(cid,str) or not cid or "/" in cid or "\\\\" in cid:
            issues.append(dict(path=photo["path"],reason="旧候选缺少有效编号"))
            return
        try:
            validate_polygon(polygon,(photo["width"],photo["height"]))
        except (ValueError,TypeError):
            issues.append(dict(path=photo["path"],reason="旧选区超出当前图像或形状无效 · "+cid))
            return
        if any(item["id"]==cid for item in candidates):
            return
        item=dict(id=cid,polygon=polygon,state=state,manual=manual)
        if edited:item["edited"]=True
        if original is not None:item["original_polygon"]=original
        candidates.append(item)

    rows=stitched.get("candidates") or []
    signed=source.get("binding")
    trusted=(isinstance(signed,list) and len(signed)>=2 and same(signed[1])
             and _mapping(stitched.get("camera")).get("size")==[photo["width"],photo["height"]])
    if not rows and source.get("relinked_review"):
        saved=_mapping(source["relinked_review"])
        rows=saved.get("candidates") or []
        trusted=same(saved.get("signature")) and source.get("image_size")==[photo["width"],photo["height"]]
    if not isinstance(rows,list):
        issues.append(dict(path=photo["path"],reason="旧球面候选列表无效"))
        rows=[]
    states={"pending":0,"accepted":1,"rejected":2}
    for item in rows:
        if not isinstance(item,dict) or item.get("decision","pending") not in states:
            issues.append(dict(path=photo["path"],reason="旧球面候选决定无法识别"))
            continue
        original=item.get("source")
        outline=item.get("outline",original)
        cid=item.get("id")
        state=states[item.get("decision","pending")]
        manual=isinstance(cid,str) and cid.startswith("manual:")
        add(cid,outline,state if trusted else 0,manual,edited=outline!=original or item.get("edited") is True,
            original=original if outline!=original else None)
    if rows and not trusted:
        issues.append(dict(path=photo["path"],reason="旧球面原片签名无法确认，候选已保留为待核对"))

    identities=review.get("binding")
    trusted=(isinstance(identities,list) and len(identities)>1 and isinstance(identities[1],list)
             and any(isinstance(i,list) and i and i[0]==key and same(i[-1]) for i in identities[1]))
    for item in frame.get("candidates") or []:
        if not isinstance(item,dict) or item.get("status") not in DECISIONS:
            continue
        state=DECISIONS.index(item["status"]) if trusted and review.get("status") in ("ready","applied") else 0
        if not any(candidate["polygon"]==item.get("polygon") for candidate in candidates):
            add(item.get("id"),item.get("polygon"),state,False)
    for index,polygon in enumerate(source.get("polygons") or []):
        if not any(item["polygon"]==polygon for item in candidates):
            add("manual:"+str(index),polygon,1 if same(source.get("manual_selection_signature")) else 0,True)
    photo["candidates"]=candidates


def _restore_sky(doc,metadata,directory,ctx,issues,aliases=None):
    if not metadata.get("target_sky_mask"):return
    from meteor_align import target_sky
    import numpy as np
    import tifffile
    from PIL import Image

    record=metadata.get("selected_reference")
    base=doc.get("base")
    try:
        if not base or not record or record["size"]!=[base["width"],base["height"]]:
            raise ValueError("旧遮罩的底图或尺寸不匹配")
        signed=record["image_signature"]
        name=_binding(record["image"],directory)
        if _binding(signed[0],directory)!=name:
            raise ValueError("旧遮罩签名路径不匹配")
        image=(aliases or {}).get(name,_media_path(name,ctx.out))
        if (Path(base["path"])!=image or signed[1]!=base["stamp"][1] or
                (not _archive_name(name) and signed[1:]!=base["stamp"][1:])):
            raise ValueError("旧遮罩的底图签名不匹配")
        snapshot=dict(meteorcraft_ui=metadata)
        ctx.space(base["width"]*base["height"]*4+8_000_000)
        terrain=target_sky.load_mask(snapshot)
        combined=terrain
        old=metadata["target_sky_mask"]
        extra={}
        if old.get("clouds"):
            try:
                combined=target_sky.load_meteor_mask(snapshot)
                terrain_path=ctx.out/"legacy-terrain.tif"
                tifffile.imwrite(terrain_path,terrain,photometric="minisblack",metadata=None)
                extra["terrain"]=ctx.describe(terrain_path)
            except (OSError,KeyError,TypeError,ValueError) as exc:
                issues.append(dict(path=base["path"],reason="旧云层遮挡未采用 · "+str(exc)))
        png,tiff=ctx.out/"legacy-sky.png",ctx.out/"legacy-sky.tif"
        Image.fromarray(combined).save(png)
        tifffile.imwrite(tiff,combined,photometric="minisblack",metadata=None)
        flags=target_sky.review_flags(record,old)
        if flags is not None:
            if flags.shape!=combined.shape:
                raise ValueError("旧工程待审区域尺寸不符")
            review=ctx.out/"legacy-review-flags.tif"
            tifffile.imwrite(review,np.where(flags,255,0).astype(np.uint8),photometric="minisblack",metadata=None)
            extra["review_flags"]=ctx.describe(review)
        doc["sky"]=dict(path=str(png),stamp=ctx.stamp(png),target=base["stamp"],tiff=ctx.describe(tiff),
                        coverage=float(np.count_nonzero(combined)/combined.size),source="1.3.1 工程",
                        confirmed=not old.get("origin"),uncertain=None if flags is None else float(np.count_nonzero(flags)/flags.size),
                        **extra)
    except (OSError,KeyError,TypeError,ValueError) as error:
        issues.append(dict(path=(base or {}).get("path", "天空遮罩"),reason="旧天空遮罩保存在来源副本 · "+str(error)))


def _digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def _apply_material(photo, options, metadata, issues, directory):
    enabled, source_options, layer = options
    role = photo["role"]
    photo["enabled"] = enabled
    if "id" in source_options:photo["legacy_id"]=source_options["id"]
    for field in ("content_role","role_confirmed_by","sky_edge_exclusion_required"):
        if field in source_options:photo[field]=source_options[field]
    if role=="meteor":
        region = _mapping(source_options.get("calibration_sky_region"))
        if region:
            photo["sky_edge_exclusion_required"]=True
            try:
                from meteor_guard import checked_polygon
                signed = region["source_signature"]
                if (not isinstance(signed,list) or len(signed)!=3 or signed[1:]!=photo["stamp"][1:]
                        or _binding(signed[0],directory)!=_binding(source_options["path"],directory)):
                    raise ValueError("旧人工天空区域与原片签名不一致")
                photo["calibration_sky_region"]=dict(source_signature=photo["stamp"],
                    polygon_px=checked_polygon(photo,region["polygon_px"]))
            except (KeyError,TypeError,ValueError) as error:
                issues.append(dict(path=photo["path"],reason="请核对人工天空区域 · "+str(error)))
        _recover_review(photo,source_options,metadata,issues,directory)
    photo["feather"] = _number(source_options.get("feather_px"), 500, photo["feather"])
    photo["expansion"] = _number(source_options.get("expansion_px"), 200, photo["expansion"])
    photo["separation"] = _number(layer.get("separation"), 100, photo["separation"])
    if role == "ha" and layer.get("mode") == "identity":
        photo["ha_mode"]="identity"


def _matches_source(candidate, source, layer, ctx, path=None, directory=None):
    try:
        signed = ctx.stamp(_plain_file(candidate))
        for field in ("image_signature", "model_signature"):
            signature=source.get(field)
            if signature is None:continue
            if (not isinstance(signature,list) or len(signature)!=3 or signed[1:]!=signature[1:]
                    or path and _binding(signature[0],directory)!=path):
                return False
        astrometry=_mapping(source.get("astrometry")).get("image_signature")
        if astrometry is not None and (not isinstance(astrometry,list) or len(astrometry)!=3
                or astrometry[1:]!=signed[1:] or path and _binding(astrometry[0],directory)!=path):
            return False
        if source.get("file_size") and signed[1] != source["file_size"]:
            return False
        if source.get("sha256") and (_digest(candidate)!=source["sha256"] or ctx.stamp(candidate)!=signed):
            return False
        binding = source.get("binding")
        old = binding[1] if isinstance(binding, list) and len(binding) > 1 else None
        old = old or source.get("manual_selection_signature") or _mapping(source.get("relinked_review")).get("signature")
        expected = old[1:] if isinstance(old, list) and len(old)==3 else layer.get("signature")
        if expected:
            return signed[1:] == expected
        return bool(source.get("sha256") or astrometry or source.get("image_signature") or source.get("model_signature"))
    except (OSError, ValueError):
        return False


def _verified_moves(doc, materials, directory, ctx):
    """Resolve exact old identities, including after a Lab save and reopen."""
    moves={}
    for photo in doc["photos"]:
        if not photo.get("legacy_relinked"):continue
        for old,(_,source,layer) in materials[photo["role"]].items():
            if source.get("id")!=photo.get("legacy_id"):continue
            if photo.get("legacy_key"):
                if hashlib.sha256(old.encode()).hexdigest()!=photo["legacy_key"]:continue
            else:
                # Earlier Lab projects kept only the legacy ID. Never infer
                # a move from the filename alone.
                if not photo.get("legacy_id") or not any(source.get(k) for k in
                        ("sha256","binding","manual_selection_signature","image_signature")):continue
                if Path(old).name.casefold()!=Path(photo["path"]).name.casefold():continue
            file=ctx.verify(photo)
            if not _matches_source(file,source,layer,ctx,old,directory):
                raise ValueError("旧工程原片签名变化 · "+file.name)
            if old in moves and moves[old]!=photo["stamp"]:
                raise ValueError("同一旧工程原片关联到了不同文件 · "+file.name)
            moves[old]=photo["stamp"]
    return moves


def _rebind_copy(project,doc,directory,ctx,notes):
    from project_package import map_references
    if not any(p.get("legacy_relinked") for p in doc["photos"]):return
    materials=_material_rows(project,directory,[])
    moves=_verified_moves(doc,materials,directory,ctx)
    if any(p.get("legacy_relinked") and p["stamp"] not in moves.values() for p in doc["photos"]):
        notes.append("部分重新关联的原片缺少可核对的旧签名，旧引用与新素材分别保留。")
    paths,stamps={},{}
    occupied={_binding(p["path"],directory) for p in project["sources"]}
    for old,current in moves.items():
        if old==current[0]:continue
        if current[0] in occupied or current[0] in paths.values():
            raise ValueError("重关联路径与另一条旧素材冲突，未写入兼容副本")
        if any(row["path"]==old for row in doc["package"]["offline"]):
            raise ValueError("同一原片还有离线用途，请完成重新关联后再写入兼容副本")
        paths[old]=current[0]
        stamps[(old,*current[1:])]=current
    for entry in [*project["sources"],{"path":project.get("reference")}]:
        raw=entry.get("path")
        if raw and (old:=_binding(raw,directory)) in moves:
            paths[raw]=moves[old][0]
            stamps[(raw,*moves[old][1:])]=moves[old]
    # Limit path rewrites to the sections with source and preview references.
    for field in ("reference","sources","reference_astrometry",_META):
        if field in project:project[field]=map_references(project[field],paths,stamps)
    if moves:notes.append("已按原素材编号更新重新关联的路径，请核对旧工程审阅状态。")


def _retry_results(doc,api,ctx,snapshot,portable,directory,materials,issues,inputs):
    from project_legacy import Assets,attachments,restore_panorama,restore_results
    metadata=_mapping(portable.get(_META))
    record=_mapping(metadata.get("selected_reference"))
    if not doc.get("base") or doc.get("merge"):return
    assets=Assets(directory,ctx)
    moves=_verified_moves(doc,materials,directory,ctx)
    assets.aliases={old:Path(stamp[0]) for old,stamp in moves.items()}
    # A portable Lab save can relocate the originally extracted attachments.
    for row in doc["photos"]:
        for name,(_,original,_) in materials[row["role"]].items():
            if _archive_name(name) and (row["role"]=="base" or
                    row.get("legacy_id") and row["legacy_id"]==original.get("id")):
                assets.aliases[name]=Path(ctx.verify(row))
    pano=doc["base"].get("adopted_pano") or {}
    geometry=_mapping(record.get("stitch_geometry")).get("pto")
    if pano.get("geometry") and isinstance(geometry,list) and len(geometry)==3 and _archive_name(geometry[0]):
        assets.aliases[geometry[0]]=ctx.verify(dict(path=pano["geometry"],stamp=pano["geometry_stamp"]))
    with _open(snapshot) as (archive,_):
        for name,path in assets.aliases.items():
            if _archive_name(name):
                with archive.open(name) as stream:
                    if _digest(path)!=hashlib.file_digest(stream,"sha256").hexdigest():
                        raise ValueError("旧工程附件与当前采用的结果不同，未覆盖当前结果")
        names={n for n in attachments(metadata) if _archive_name(n) and n not in assets.aliases and n in archive.namelist()}
        ctx.space(sum(archive.getinfo(n).file_size for n in names)+8_000_000)
        for name in names:
            local=_extract_path(name,ctx.out)
            local.parent.mkdir(exist_ok=True)
            with archive.open(name) as stream,local.open("xb") as output:_copy(stream,output,ctx)
    def clear(prefix):
        issues[:]=[row for row in issues if not row["reason"].startswith(prefix)]
    if not doc.get("pano") and not doc.get("ha") and record.get("flavor")=="desktop_stitch":
        clear("旧拼接几何保存在来源副本")
        try:restore_panorama(doc,record,assets)
        except (OSError,KeyError,IndexError,TypeError,ValueError,OverflowError) as error:
            issues.append(dict(path=record.get("image","全景底图"),reason="旧拼接几何保存在来源副本 · "+str(error)))
    if not doc.get("sky"):
        clear("旧天空遮罩保存在来源副本")
        _restore_sky(doc,metadata,directory,ctx,issues,assets.aliases)
    rows={p["legacy_id"]:p for p in doc["photos"] if p["role"]=="meteor" and p.get("legacy_id")
          and not p.get("alignment") and not p.get("pairs")}
    if doc.get("ha") or doc.get("ha_mask"):
        metadata=dict(metadata,ha_adoption=None,ha={})
    else:clear("旧 Hα 采用成品保存在来源副本")
    restore_results(doc,api,portable,metadata,rows,assets,issues)
    from project_alignment import restore
    _rebind_copy(portable,doc,directory,ctx,[])
    restore(doc,portable,rows,ctx,issues)
    inputs.extend(assets.inputs.values())


def relink_copy(doc, api, ctx, folder, indices):
    """Resolve selected offline roles against the private, immutable source snapshot."""
    package = doc["package"]
    source = package["source"]
    snapshot = ctx.verify(source)
    directory = Path(package["directory"])
    with _open(snapshot) as (_, portable):
        materials = _material_rows(portable, directory, [])
        metadata = portable.get(_META, {})
    offline = package["offline"]
    if any(type(i) is not int or not 0<=i<len(offline) for i in indices):
        raise ValueError("离线素材列表已更改")
    chosen = [offline[i] for i in dict.fromkeys(indices)]
    resolved = set()
    names = {Path(row["path"]).name.casefold(): [] for row in chosen}
    by_size = {}
    for root, dirs, files in os.walk(folder, followlinks=False):
        ctx.check()
        dirs[:] = [d for d in dirs if not (Path(root)/d).is_symlink() and not (Path(root)/d).is_junction()]
        for name in files:
            if name.casefold() in names:
                names[name.casefold()].append(Path(root)/name)
            if Path(name).suffix.lower() in _TIFF:
                item=Path(root)/name
                try:
                    by_size.setdefault(item.lstat().st_size,[]).append(item)
                except OSError:
                    continue

    issues = [issue for issue in doc["issues"] if not any(
        issue.get("offline_role")==row["role"] and issue["path"]==row["path"] for row in chosen)]
    inputs = [source]
    for row in chosen:
        ctx.check()
        role, value = row["role"], row["path"]
        options = materials[role][value]
        enabled, original, layer = options
        name = Path(value).name
        if original.get("id") != row["legacy_id"] or Path(name).suffix.lower() not in _TIFF:
            raise ValueError("缺失素材与来源副本不符")
        candidates = [p for p in names[name.casefold()] if _matches_source(p, original, layer, ctx,value,directory)]
        if not candidates and original.get("sha256"):
            for length, items in by_size.items():
                if original.get("file_size") and original["file_size"]!=length:continue
                for item in items:
                    ctx.check()
                    if _matches_source(item,original,layer,ctx,value,directory):
                        candidates.append(item)
        if len(candidates) != 1:
            if len(chosen)==1:raise ValueError("无法唯一匹配旧工程原片，未更改工程 · " + name)
            issues.append(dict(offline_role=role,path=value,reason="未找到唯一匹配的原片，仍保留离线占位"))
            continue
        file, = candidates
        if any(p["role"] == role and Path(p["path"]) == file for p in doc["photos"]):
            raise ValueError("该照片已用于同一组 · " + name)
        if role == "base" and doc.get("base"):
            raise ValueError("工程已有底图，请先核对新底图，未替换当前工程")
        count = len(doc["photos"])
        ctx.scan(doc, api, role, [str(file)], classify_images=False)
        if len(doc["photos"]) != count + 1:
            raise ValueError("重新关联失败 · " + name)
        photo = doc["photos"][-1]
        camera = _mapping(_mapping(original.get("stitch_alignment")).get("camera"))
        report = _mapping(_mapping(original.get("astrometry")).get("report"))
        size = original.get("image_size") or report.get("size") or camera.get("size")
        if (size and size != [photo["width"], photo["height"]]
                or original.get("bit_depth") and original["bit_depth"] != photo["bits"]
                or not _matches_source(file, original, layer, ctx,value,directory)):
            raise ValueError("旧工程原片规格或签名不符 · " + name)
        _apply_material(photo, options, metadata, issues, directory)
        photo["legacy_relinked"] = True
        photo["legacy_key"] = hashlib.sha256(value.encode()).hexdigest()
        if role == "meteor":
            group = next((g for g in portable.get("groups") or [] if isinstance(g,dict)
                          and g.get("id")==original.get("group_id") and g.get("id") not in (None,"ungrouped")), None)
            if group:
                peers = [p for p in doc["photos"] if (p.get("group") or {}).get("id")==group["id"]]
                photo["group"] = dict(peers[0]["group"]) if peers else dict(group,anchor_id=None)
                if group.get("anchor_id")==row["legacy_id"] and not photo["group"].get("anchor_id"):
                    for peer in [*peers,photo]:
                        peer["group"]["anchor_id"]=photo["id"]
        inputs.append(photo)
        resolved.add(id(row))
    if chosen and not resolved:raise ValueError("没有唯一匹配的原片，未更改工程")
    package["offline"] = [row for row in offline if id(row) not in resolved]
    if chosen and not package["offline"]:
        _retry_results(doc, api, ctx, snapshot, portable, directory, materials, issues, inputs)
    doc["issues"] = issues
    return inputs


def import_copy(doc, api, ctx, path):
    """Start a fresh Lab document, leaving the selected package and source images alone."""
    path = _plain_file(_local_path(os.fspath(path), Path.cwd()))
    if path.suffix.lower() != ".mcproj":
        raise ValueError("请选择 MeteorCraft 1.3.1 的 .mcproj 工程")
    from project_legacy import Assets,attachments,restore_panorama,restore_results

    source = {"path": str(path), "stamp": ctx.stamp(path)}
    issues = []
    # Only our own job directory can supply a full state. Never trust a package-supplied path.
    sidecar=path.with_name("lab-state.json")
    if path.parent.parent==(ctx.STORE/"runs").resolve() and sidecar.is_file() and not sidecar.is_symlink():
        from processing import validate
        try:
            state=json.loads(sidecar.read_bytes())
            if state["sha256"]==_digest(path):
                saved=validate(state["document"])
                ctx.verify(source)
                doc.clear()
                doc.update(saved)
                return [source]
        except (ValueError,KeyError,OSError,TypeError,IndexError,AttributeError):
            issues.append(dict(path=str(path),reason="完整本机状态失效，按 1.3.1 工程重新导入"))
    with _open(path) as (archive, portable):
        per_role = _material_rows(portable, path.parent, issues)
        names = {name for values in per_role.values() for name in values
                 if _archive_name(name) and Path(name).suffix.lower() in _TIFF}
        metadata = _mapping(portable.get(_META))
        available=set(archive.namelist())
        names.update(name for name in attachments(metadata) if _archive_name(name) and name in available)
        mask=_mapping(_mapping(metadata.get("ha")).get("settings")).get("mask_path")
        if isinstance(mask,str) and _archive_name(mask) and Path(mask).suffix.lower() in _TIFF and mask in available:
            names.add(mask)
        try:
            asset_size = sum(archive.getinfo(name).file_size for name in names)
        except KeyError as error:
            raise ValueError("工程缺少已声明的 TIFF 配套文件") from error
    ctx.space(source["stamp"][1] + asset_size + 32_000_000)
    ctx.verify(source)
    snapshot = ctx.out / "source.mcproj"
    with path.open("rb") as original, snapshot.open("xb") as copy:
        _copy(original, copy, ctx)
    ctx.verify(source)

    with _open(snapshot) as (archive, portable):
        for name in sorted(names):
            local = _extract_path(name, ctx.out)
            local.parent.mkdir(exist_ok=True)
            with archive.open(name) as input_stream, local.open("xb") as output:
                _copy(input_stream, output, ctx)

    metadata = portable.get(_META, {})
    notes = _NOTES.copy()
    doc.update(photos=[], pano=None, base=None, ha=None, merge=None, export=None)
    settings = _mapping(_mapping(metadata.get("ha")).get("settings"))
    doc["strength"] = _number(settings.get("strength"), 100, doc["strength"])
    doc["protect"] = _number(settings.get("protection"), 100, doc["protect"])
    if settings.get("overlap") in ("max", "mean"):
        doc["overlap"] = settings["overlap"]
    projection = _mapping(metadata.get("projection_preferences")).get("projection")
    from processing import PROJECTIONS
    if projection in PROJECTIONS:
        doc["projection"] = projection

    inputs = [source]
    formal_rows = {}
    offline = []
    for role, values in per_role.items():
        rows = {}
        for value, options in values.items():
            ctx.check()
            local = _media_path(value, ctx.out)
            try:
                if local.suffix.lower() not in _TIFF:
                    raise ValueError("1.4 仅导入可处理的 TIFF 素材")
                _plain_file(local)
                row = {"path": str(local), "stamp": ctx.stamp(local)}
                rows[row["stamp"][0]] = options
                inputs.append(row)
            except (OSError, ValueError) as error:
                issue = {"path": value, "reason": str(error)}
                if local.suffix.lower() in _TIFF and not _archive_name(value) and not local.exists():
                    enabled, original, layer = options
                    offline.append(dict(path=value, role=role, legacy_id=original.get("id"), enabled=enabled))
                    issue.update(offline_role=role, reason="原片离线，请在文件 → 整理素材中重新关联 · "+local.name)
                issues.append(issue)
        if not rows:
            continue
        ctx.scan(doc, api, role, list(rows),classify_images=False)
        issues.extend(doc["issues"])
        for photo in doc["photos"]:
            if photo["role"] != role:
                continue
            _apply_material(photo, rows[photo["path"]], metadata, issues, path.parent)
            if role=="meteor":
                formal_rows[photo["legacy_id"]]=photo
    for group in portable.get("groups") or []:
        if not isinstance(group,dict) or not group.get("id") or group["id"]=="ungrouped":continue
        members=[p for p in portable["sources"] if p.get("group_id")==group["id"] and p["id"] in formal_rows]
        reference=next((p["id"] for p in members if p["id"]==group.get("anchor_id")),None)
        for member in members:
            formal_rows[member["id"]]["group"]=dict(group,anchor_id=formal_rows[reference]["id"] if reference else None)
    assets=Assets(path.parent,ctx)
    reference=_mapping(metadata.get("selected_reference"))
    if reference.get("flavor")=="desktop_stitch":
        try:
            restore_panorama(doc,reference,assets)
        except (OSError,KeyError,IndexError,TypeError,ValueError,OverflowError) as error:
            issues.append(dict(path=reference.get("image","全景底图"),reason="旧拼接几何保存在来源副本 · "+str(error)))
    _restore_sky(doc,metadata,path.parent,ctx,issues)
    base=doc.get("base")
    if base:
        if type(settings.get("suppress_background")) is bool:
            doc["extract"]=settings["suppress_background"]
        region=settings.get("region")
        if (isinstance(region,(list,tuple)) and len(region)==4 and all(type(x) is int for x in region)
                and 0<=region[0]<region[2]<=base["width"] and 0<=region[1]<region[3]<=base["height"]):
            doc["region"]=list(region)
        if settings.get("mask_path"):
            try:
                from ha_registration import import_mask
                mask=_media_path(_binding(settings["mask_path"],path.parent),ctx.out)
                _plain_file(mask)
                import_mask(doc,ctx,mask)
            except (OSError,KeyError,TypeError,ValueError) as error:
                issues.append(dict(path=str(path),reason="旧 Hα 遮罩保存在来源副本 · "+str(error)))
        elif settings.get("project_mask") and (doc.get("sky") or {}).get("confirmed"):
            doc["use_sky"]=True
    restore_results(doc,api,portable,metadata,formal_rows,assets,issues)
    inputs.extend(assets.inputs.values())
    from project_alignment import restore
    restore(doc,portable,formal_rows,ctx,issues)
    doc["issues"] = issues
    snapshot_stamp = ctx.stamp(snapshot)
    doc["package"] = {"name": str(portable.get("name") or path.stem), "directory": str(path.parent),
                      "source": {"path": str(snapshot), "stamp": snapshot_stamp}, "output": None,
                      "offline": offline,
                      "unsupported": list(dict.fromkeys(notes))}
    return inputs


def _anchor(value, directory):
    if not value or value == "files/":
        return value
    return _binding(value, directory)


def _anchor_records(project, directory):
    # Rewrite only known file fields, keeping arbitrary strings and unknown keys.
    metadata = project.get(_META, {})
    paths = [(project, ("reference",)),
             (_mapping(project.get("reference_astrometry")), ("origin",))]
    paths.extend((row, ("path", "original_path")) for row in project["sources"])
    paths.extend((_mapping(row.get("astrometry")), ("origin",)) for row in project["sources"])
    paths.extend((_mapping(row.get("last_export")), ("path", "output")) for row in project["sources"])
    frames = _mapping(_mapping(metadata.get("meteor_review")).get("frames"))
    paths.extend((_mapping(_mapping(row).get("astrometry")), ("origin",)) for row in frames.values())
    for key in ("selected_reference", "generated_reference", "stitch_preview"):
        paths.append((_mapping(metadata.get(key)), ("image",)))
    ha = _mapping(metadata.get("ha"))
    paths.append((_mapping(ha.get("base")), ("path",)))
    paths.append((_mapping(ha.get("settings")), ("mask_path",)))
    paths.extend((layer, ("path",)) for layer in _layer_index(metadata, directory).values())
    for record, fields in paths:
        for field in fields:
            if record.get(field):
                record[field] = _anchor(record[field], directory)


def _key(value, folder):
    return os.path.normcase(os.fspath(_media_path(value, folder)))


def _set_roles(source, rows, stale, notes):
    usage = source.get("usage")
    purposes = set(_ROLES.get(usage, ())) if isinstance(usage, str) else set()
    added = rows.keys() - purposes
    combined = purposes | set(rows)
    if "ha" in combined and len(combined) > 1:
        notes.append("同一 TIFF 在正式工程中不能同时作为 Hα 与其他用途，保留可兼容的用途。")
        if purposes:
            added.clear()
        else:
            rows = {role: row for role, row in rows.items() if role != "ha"}
            added = set(rows)
    if added:
        source["usage"] = "both" if len(purposes | added) == 2 else _PURPOSE[next(iter(purposes | added))]
    for role in (purposes | added) & rows.keys():
        purpose = _PURPOSE[role]
        p=rows[role]
        for name in ("content_role","role_confirmed_by","sky_edge_exclusion_required"):
            if name in p and p[name]!=source.get(name):
                source[name]=p[name]
                stale[purpose]=True
        if role=="meteor":
            source.update(feather_px=p["feather"], expansion_px=p["expansion"])
            manual=[c["polygon"] for c in p["candidates"] if c.get("manual") and c["state"]==1]
            if manual and not source.get("polygons") and not source.get("stitch_alignment"):
                source.update(polygons=manual,manual_selection_signature=p["stamp"])
                stale["meteor"]=True
        enabled = rows[role]["enabled"]
        if role in added or enabled != source.get(purpose + "_enabled", source.get("enabled", True)):
            source[purpose + "_enabled"] = enabled
            if purpose != "ha":
                stale[purpose] = True


def _update_project(project, doc, folder, context, notes):
    metadata = project.setdefault(_META, {"last_page": "materials"})
    stale = _mapping(metadata.get("material_stale")).copy()
    indexed = {}
    for view in doc["photos"]:
        if view["role"] in _PURPOSE:
            indexed.setdefault(os.path.normcase(view["path"]), {})[view["role"]] = view

    ids = {row["id"].casefold() for row in project["sources"]}
    media_paths = {}
    for source in project["sources"]:
        source_key = _key(source["path"], folder)
        media_paths[source_key] = source["path"]
        if source_key in indexed:
            _set_roles(source, indexed.pop(source_key), stale, notes)
    layers = _layer_index(metadata, folder)
    for layer_path, layer in layers.items():
        media_paths.setdefault(_key(layer_path, folder), layer["path"])

    for key, rows in indexed.items():
        item = next(iter(rows.values()))
        path = media_paths.setdefault(key, item["path"])
        salt = 0
        while True:
            row_id = "lab-" + hashlib.sha256(f"{key}|{salt}".encode()).hexdigest()[:24]
            if row_id not in ids:
                break
            salt += 1
        ids.add(row_id)
        source = {"id": row_id, "path": path, "enabled": True, "polygons": [],
                  "feather_px": item["feather"], "expansion_px": item["expansion"],
                  "image_size": [item["width"], item["height"]], "bit_depth": item["bits"],
                  "file_size": item["stamp"][1], "content_role": "unclassified"}
        _set_roles(source, rows, stale, notes)
        project["sources"].append(source)

    # Rebind local IDs to the IDs used by the official package.
    formal_by_path={_key(p["path"],folder):p for p in project["sources"]}
    meteor_rows=[p for p in doc["photos"] if p["role"]=="meteor" and os.path.normcase(p["path"]) in formal_by_path]
    package_rows={p["id"]:formal_by_path[os.path.normcase(p["path"])] for p in meteor_rows}
    for view in meteor_rows:
        if not view.get("group"):continue
        group=view["group"]
        existing=next((g for g in project.get("groups",[]) if g["id"]==group["id"]),None)
        if existing is None:
            existing={}
            project.setdefault("groups",[]).append(existing)
        reference=package_rows.get(group.get("anchor_id"))
        existing.update(group,anchor_id=reference["id"] if reference else None)
        package_rows[view["id"]]["group_id"]=group["id"]
    base = doc.get("base")
    reference = project.get("reference", "")
    if base and base.get("origin") == "external" and not reference:
        context.verify(base)
        image = media_paths.get(os.path.normcase(base["path"]), base["path"])
        project["reference"] = image
        selected = _mapping(metadata.get("selected_reference")).copy()
        selected.update(image=image, image_signature=[image, *base["stamp"][1:]],
                        size=[base["width"], base["height"]], flavor="external", dependencies=[])
        metadata["selected_reference"] = selected
    elif base and reference and os.path.normcase(base["path"]) != _key(reference, folder):
        notes.append("正式副本保留原有共同底图及其依赖，1.4 更换的底图未写回。")
    elif base and not reference:
        notes.append("1.4 生成的底图须先输出 TIFF，再在正式版采用。")

    all_views = {os.path.normcase(row["path"]): row for row in doc["photos"] if row["role"] == "ha"}
    if layers or all_views or metadata.get("ha"):
        state = metadata.setdefault("ha", {})
        if not isinstance(state, dict):
            raise ValueError("工程 Hα 字段无效")
        settings = state.setdefault("settings", {})
        if not isinstance(settings, dict):
            raise ValueError("工程 Hα 参数无效")
        settings.update(strength=doc["strength"], protection=doc["protect"], overlap=doc["overlap"])
        for key, layer in layers.items():
            if view := all_views.pop(_key(key, folder), None):
                layer.update(separation=view["separation"], include=view["enabled"], mode=view.get("ha_mode","register"))
        ha_paths = {source["path"] for source in project["sources"] if source.get("usage") == "ha"}
        for key, view in all_views.items():
            path = media_paths[key]
            if path in ha_paths:
                state.setdefault("layers", []).append({"path": path, "signature": view["stamp"][1:],
                                                        "mode": view.get("ha_mode","register"), "include": view["enabled"],
                                                        "separation": view["separation"], "status": "pending"})
    if stale:
        metadata["material_stale"] = stale


def _write_archive(target, archive, document, ctx, inputs):
    raw = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    if len(raw) > _JSON_LIMIT:
        raise ValueError("副本内容超出支持范围")
    pending = target.with_name(f".{uuid4().hex}.mcproj")
    try:
        with pending.open("xb") as stream:
            with ZipFile(stream, "w", compression=ZIP_STORED) as output:
                if archive is None:
                    output.writestr("manifest.json", json.dumps(_MANIFEST))
                else:
                    for entry in archive.infolist():
                        ctx.check()
                        if entry.filename != "project.json":
                            with archive.open(entry) as source, output.open(copy(entry), "w", force_zip64=True) as dest:
                                _copy(source, dest, ctx)
                output.writestr("project.json", raw)
            stream.flush()
            os.fsync(stream.fileno())
        with _open(pending):
            ctx.check()
        for row in inputs:
            ctx.verify(row)
        if os.name == "nt":
            pending.rename(target)  # Windows rename fails if the destination exists.
        else:
            os.link(pending, target)
    finally:
        pending.unlink(missing_ok=True)


def export_copy(doc, api, ctx):
    """Write a new 1.3.1 package with compatible Lab edits and the original archive assets."""
    package = doc.get("package") or {}
    source = package.get("source")
    target = ctx.out / "正式工程副本.mcproj"
    inputs = [row for row in doc["photos"] if row["enabled"]]
    if doc.get("base"):
        inputs.append(doc["base"])
    # Recompute for each export. A previous copy may have had different limitations.
    notes = []
    if doc.get("pano") or doc.get("camera_solution"):
        notes.append("全景几何和构图调整仅完整保存在 1.4 工程。")
    if any(p.get("alignment") or p.get("candidates") or p.get("pairs") for p in doc["photos"]):
        notes.append("定位、候选审阅和手工选区只能部分回写，请在 1.3.1 中核对。")
    if doc.get("ha") or doc.get("ha_mask") or doc.get("sky"):
        notes.append("新增的 Hα 融合结果和遮罩未同步至兼容副本。")
    if doc.get("merge") or doc.get("export") or doc.get("pano_export"):
        notes.append("本次合成与导出记录仅保留在 1.4 工程。")
    if package.get("offline"):
        notes.append("副本保留尚未上线的旧工程原片引用。")

    if source:
        snapshot = ctx.verify(source)
        inputs.append(source)
        ctx.space(source["stamp"][1] + 32_000_000)
        with _open(snapshot) as (archive, project):
            directory=Path(package["directory"])
            _rebind_copy(project,doc,directory,ctx,notes)
            _anchor_records(project, directory)
            _update_project(project, doc, snapshot.parent, ctx, notes)
            _write_archive(target, archive, project, ctx, inputs)
    else:
        project = {"schema_version": 1, "name": target.stem, "reference": "", "sources": [],
                   "import_report": {"imported": 0, "skipped": []}}
        _update_project(project, doc, ctx.out, ctx, notes)
        _write_archive(target, None, project, ctx, inputs)
    doc["package"] = {**package, "name": str(project.get("name") or target.stem), "source": source,
                      "output": {"path": str(target), "stamp": ctx.stamp(target)},
                      "unsupported": list(dict.fromkeys(notes))}
    return inputs
