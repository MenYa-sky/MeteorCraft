"""V2.1 source workspaces backed by the live processing document."""
from localization import tr,choose_item
from functools import lru_cache, partial
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, QRect, QSignalBlocker, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QColorSpace, QImageReader, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDoubleSpinBox, QFileDialog, QGridLayout, QLabel, QLayout,
    QLineEdit, QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox, QWidget,
)

from controls import CheckBox, ComboBox, field
from processing import PROJECTIONS, ROLES, adopted, changed, selected
from source import (
    BINS, GREEN, HORIZONTAL, MUTED, STATUSES, TEXT, WAIT, Asset,
    _BinRow, _Card, _GridContents, _PanoPreview, _PanoScroll, _Scroll, _after,
    _bar, _button as _source_button, _divider, _draw_cover, _good, _hbox, _icon, _info, _inspector,
    _label, _line, _panel, _section, _set_panel, _vbox,
)

ROLE_GROUPS = (("pano", "base"), ("ha",), ("meteor",))
FRAME_FIELDS = (
    ("yaw", "水平角", -90, 90, "°"), ("pitch", "球面俯仰", -60, 60, "°"),
    ("roll", "球面倾斜", -45, 45, "°"), ("rotation", "画面旋转", -180, 180, "°"),
    ("wrap_offset", "展开起点", -180, 180, "°"), ("zoom", "缩放", .5, 3, "×"), ("vertical", "垂直偏移", -50, 50, "%"),
    ("left", "左侧", 0, 45, "%"), ("right", "右侧", 0, 45, "%"),
    ("top", "上方", 0, 45, "%"), ("bottom", "下方", 0, 45, "%"),
)


def _group(photo):
    return next(i for i, roles in enumerate(ROLE_GROUPS) if photo["role"] in roles)


def _name(photo):
    return Path(photo["path"]).name


def _format(photo):
    return f"TIFF · {photo['bits']} 位"


def _button(*args, **kwargs):
    widget = _source_button(*args, **kwargs)
    widget.setStyleSheet(widget.styleSheet() + "QPushButton:disabled{color:#77797d}")
    return widget


def _message(text, color=MUTED):
    widget = _label(text, color)
    widget.setWordWrap(True)
    return widget


def _value(text, limit=25):
    widget = _label(text if len(text) <= limit else text[:limit//2] + "…" + text[-limit//2:])
    widget.setToolTip(tr(text))
    return widget


def _extant(photo):
    if photo.get("offline"):return False
    try:
        info = Path(photo["path"]).stat()
        return [info.st_size, info.st_mtime_ns] == photo["stamp"][1:]
    except OSError:
        return False


def badge(h,photo,status):
    if status in (2,3):
        return STATUSES[status], WAIT
    pending=h.classifier.label(photo)
    if pending:
        return pending,WAIT
    hint=photo.get('classification_suggestion') or {}
    if status==1:
        if hint.get('error') or hint.get('model_error') or (tuple(photo['stamp']) in h.classifier.failed and not hint):
            return '分类失败','#ff7666'
        return '待确认',WAIT
    if hint or photo.get('role_confirmed_by'):
        return '已完成',GREEN
    return '',GREEN


def sync_classification(h, final):
    if h.canvas.file_path or h.closing:return
    if final and h.page==3 and not h.task and not h.tool:
        h.refresh()
    if h.page!=0:return
    # Keep the current image, keyboard focus and scroll position intact.
    from PyQt6 import sip
    for card in h.findChildren(_RealCard):
        if not card.proxy.panorama:
            card.sync_badge()
    for row in h.findChildren(_BinRow):
        if row.index==4:
            n=sum(1 for p in h.doc['photos'] if p.get('content_role')=='unclassified'
                  and p['enabled'] and not h.classifier.label(p))
            row.count=str(n)
            row.setAccessibleName(tr(f"{row.title}，{n} 张"))
            row.update()
    panel=getattr(h,'classification_panel',None)
    if panel:
        photo,label,confirm=panel
        if not sip.isdeleted(label) and not sip.isdeleted(confirm):
            status=_status(photo)
            tag,tint=badge(h,photo,status)
            label.setText(tr(tag or STATUSES[status]))
            label.setStyleSheet(f'color:{tint}')
            confirm.setVisible(status==1 and not h.classifier.label(photo))
    if final and h.assetBin==4:
        h.refresh()


def _status(photo):
    if not _extant(photo):
        return 2
    if (photo["enabled"] and (photo.get("classification_suggestion") or "content_role" in photo)
            and photo.get("content_role","unclassified")=="unclassified"):
        return 1
    return 0 if photo["enabled"] else 3


@lru_cache(maxsize=512)
def _lens(path, _stamp):
    from tifffile import TiffFile, TiffFileError
    try:
        with TiffFile(path) as tif:
            tags = tif.pages[0].tags
            model = str(tags.valueof(272, "")).strip()
            exif = tags.valueof(34665, {}) or {}
            name = exif.get("LensModel")
            focal = exif.get("FocalLength")
            if isinstance(focal, (list, tuple)):
                focal = focal[0] / focal[1] if len(focal) == 2 and focal[1] else None
            lens = " · ".join(str(part) for part in (model, name, f"{focal:g} mm" if focal else "") if part)
            return lens if name or focal else None
    except (OSError, TiffFileError, KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError):
        return None


def _catalog(h):
    return [
        Asset(_group(photo), index, _name(photo), _status(photo))
        for index, photo in enumerate(h.asset_rows)
    ]


def _lens_name(h, index):
    photo = h.asset_rows[index]
    if photo.get("group"):return photo["group"]["name"]
    return _lens(photo["path"], tuple(photo["stamp"]))


def _match(h, asset, key):
    if isinstance(key,tuple):return all(_match(h,asset,k) for k in key)
    if key in ("all", 0):
        return True
    if isinstance(key, str):
        return key == _lens_name(h, asset.i)
    if key <= 3:
        return key == asset.g + 1
    if key==4 and h.classifier.label(h.asset_rows[asset.i]):
        return False
    return key == asset.status + 3


def _assets(h, catalog=None):
    if catalog is None:
        catalog = _catalog(h)
    query = h.query.strip().casefold()
    rows = [asset for asset in catalog if _match(h, asset, h.assetBin) and query in asset.name.casefold()]
    return sorted(rows, key=lambda asset: asset.name.casefold(), reverse=not getattr(h, "asset_ascending", True))


def asset_indices(h):
    return [asset.i for asset in _assets(h)]


def selected_asset(h):
    rows = h.asset_rows
    index = h.indices[0]
    if 0 <= index < len(rows):
        photo = rows[index]
        if _match(h, Asset(_group(photo), index, _name(photo), _status(photo)), h.assetBin):
            if h.query.strip().casefold() in _name(photo).casefold():
                return photo
    return None


def switch_asset(h, index, sequence):
    """Keep the existing reel, zoom controls and menus while stepping through a batch."""
    if h.rebuild.isActive() or h.task or h.grid or h.view[0] or h.meta or h.canvas.file_path:
        return False
    reel=h.tray.findChild(_Reel)
    if not reel or index not in sequence or sequence!=[b.asset.i for b in reel.cards]:
        return False
    position=sequence.index(index)
    card=reel.cards[position]
    if card.photo is not h.doc["photos"][index]:
        return False
    h.update_images()
    if getattr(h,'asset_batch',None) or getattr(reel,'was_batch',False):
        for cell in reel.cards:
            cell.selected=cell is card or cell.photo["id"] in h.asset_batch
            cell.update()
        reel.was_batch=bool(h.asset_batch)
    elif reel.current:
        reel.current.selected=False
        reel.current.update()
    reel.current=card
    card.selected=True
    card.update()
    reel.ensureWidgetVisible(card,10,0)
    h.index_label.setText(f"{position+1:02d} / {len(sequence):02d}")
    layout=h.right.layout()
    old=layout.takeAt(0).widget()
    old.hide()
    old.deleteLater()
    layout.addWidget(_asset_right(h))
    h.sync_status()
    return True


def batch_ids(h):
    marked=getattr(h,'asset_batch',set())
    return [h.asset_rows[i]['id'] for i in asset_indices(h) if h.asset_rows[i]['id'] in marked]


def _select_batch(h,index,mods):
    order=asset_indices(h)
    if h.task or index not in order:return
    rows=h.asset_rows
    ids=[rows[i]['id'] for i in order]
    current=h.indices[0] if h.indices[0] in order else index
    active=rows[current]['id']
    target=rows[index]['id']
    group=set(batch_ids(h)) or {active}
    if getattr(h,'asset_anchor',None) not in ids:h.asset_anchor=active
    if mods & Qt.KeyboardModifier.ShiftModifier:
        l,r=sorted((ids.index(h.asset_anchor),ids.index(target)))
        if not mods & Qt.KeyboardModifier.ControlModifier:group.clear()
        group.update(ids[l:r+1])
    else:
        group.symmetric_difference_update({target})
        h.asset_anchor=target
    if not group:group.add(target)
    if target not in group:index=next(i for i in order if rows[i]['id'] in group)
    h.choose(index,batch=group)


def _refresh_assets(h):
    h.asset_batch=set()
    h.asset_anchor=None
    rows = asset_indices(h)
    if rows and h.indices[0] not in rows:
        h.indices[0] = rows[0]
    h.refresh()


def _set_bin(h, key):
    from PyQt6.QtWidgets import QApplication
    if key and QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier:
        active=list(h.assetBin) if isinstance(h.assetBin,tuple) else [h.assetBin]
        category=lambda k: 2 if isinstance(k,str) else int(k>3)
        combined=[k for k in active if k not in (0,"all") and category(k)!=category(key)]
        if key not in active:combined.append(key)
        h.assetBin=tuple(combined) if len(combined)>1 else next(iter(combined),0)
    else:
        h.assetBin=key
        h.query=""
    h.source_reel_x = h.source_grid_y = 0
    _refresh_assets(h)


def _lens_counts(h, catalog):
    counts = {}
    for asset in catalog:
        lens = _lens_name(h, asset.i)
        if lens:
            counts[lens] = counts.get(lens, 0) + 1
    return sorted(counts.items(), key=lambda item: item[0].casefold())


def asset_filter(h):
    entries = [(title, partial(_set_bin, h, key)) for key, title in enumerate(BINS[:7])]
    entries.extend((lens, partial(_set_bin, h, lens)) for lens, _ in _lens_counts(h, _catalog(h)))
    h.popup(entries)


def _asset_left(h, catalog):
    active=h.assetBin if isinstance(h.assetBin,tuple) else (h.assetBin,)
    panel, layout = _panel(h, "source_left_y")
    for title, keys in (("素材箱", range(4)), ("智能筛选", range(4, 7)), ("同镜头组", ())):
        add = _button(h, "", h.import_menu, "plus", kind="tool", tooltip="添加素材") if title == "素材箱" else None
        if add:
            add.setEnabled(not h.task)
        layout.addWidget(_bar(h, title, add))
        group = QWidget()
        section = _vbox(group, (0, 2, 0, 4) if h.height() <= 875 else (0, 5, 0, 9))
        for key in keys:
            count = sum(_match(h, asset, key) for asset in catalog)
            if key == 5:
                rejected = {item["path"] for item in h.doc["issues"]}
                count += len(rejected - {p["path"] for p in h.doc["photos"]})
            row = _BinRow(h, key, count, key in active or key == 0 and h.assetBin == "all")
            row.clicked.connect(partial(_set_bin, h, key))
            section.addWidget(row)
        if not keys:
            lenses = _lens_counts(h, catalog)
            for index, (lens, count) in enumerate(lenses):
                row = _BinRow(h, 7 + index % 2, count, lens in active)
                row.title = lens
                row.setToolTip(lens)
                row.setAccessibleName(f"{lens}，{count} 张")
                row.clicked.connect(partial(_set_bin, h, lens))
                section.addWidget(row)
            if not lenses:
                section.setContentsMargins(15, 5, 15, 12)
                section.addWidget(_label("没有镜头信息", MUTED, 11))
        layout.addWidget(group)
        layout.addWidget(_line(2))
    layout.addStretch()
    return panel


def _relink(h, photo):
    if h.task:
        return
    path, _ = QFileDialog.getOpenFileName(h, tr("重新关联 TIFF"), str(Path(photo["path"]).parent), "TIFF (*.tif *.tiff)")
    if not path:
        return
    path = str(Path(path).absolute())
    if any(p["id"] != photo["id"] and p["role"] == photo["role"] and
           Path(p["path"]) == Path(path) for p in h.doc["photos"]):
        h.notice("该照片已用于同一组")
        return
    import project_session
    from copy import deepcopy
    draft=deepcopy(h.doc)
    row=next(p for p in draft["photos"] if p["id"]==photo["id"])
    try:
        if not project_session.relink_file(draft,row,Path(path)):
            raise ValueError("文件内容与原片不一致，原工程已保留。不同素材请使用导入。")
    except (OSError,ValueError,RuntimeError) as exc:
        h.notice(str(exc))
        return
    h.checkpoint()
    h.doc=draft
    h.refresh()


def confirm_classification(h, photo):
    from project_session import ROLES_CONTENT
    if h.task or not photo or _status(photo)!=1:return
    choices={k:v for k,v in ROLES_CONTENT.items() if k!="unclassified"}
    hint=photo.get("classification_suggestion",{}).get("suggested_role")
    current=list(choices).index(hint) if hint in choices else 0
    label,ok=choose_item(h,"确认分类",_name(photo),[*choices.values(),"暂缓"],current,False)
    if not ok:return
    if label!="暂缓":
        role=next(k for k,v in choices.items() if v==label)
        h.checkpoint()
        from material_classification import confirm
        confirm(h.doc, photo, role)
    pending=[i for i,p in enumerate(h.doc["photos"]) if _status(p)==1 and p is not photo and not h.classifier.label(p)]
    if pending:
        h.assetBin=4
        h.query=""
        h.indices[0]=next((i for i in pending if i>h.indices[0]),pending[0])
        if h.view[0]!=0:h.view[0]=0
    elif h.assetBin==4 and _status(photo)!=1:
        h.assetBin="all"
    _refresh_assets(h)


def _asset_right(h):
    h.classification_panel=None
    root, fields, actions = _inspector(h, ("素材信息",), ("meta",), 0)
    photo = selected_asset(h)
    can_edit = not h.task
    management = []
    if photo:
        fields.addWidget(_section(h, "mediaInfo", "当前照片",
            _info("文件名", _value(_name(photo))), _info("用途", ROLES[photo["role"]]),
            _info("格式", _format(photo)), _info("原片", _good(h, "只读引用")),
            _button(h, "查看元数据", h.toggle_metadata, "meta"),
        ))
        status = _status(photo)
        management.append(_info("状态", _good(h, STATUSES[0]) if status == 0 else _label(STATUSES[status], WAIT)))
        if status==1 or photo.get("role_confirmed_by"):
            tag,tint=badge(h,photo,status)
            label=_label(tag or STATUSES[status],tint)
            management[-1]=_info("状态",label)
            confirm=_button(h,"确认分类",partial(confirm_classification,h,photo))
            confirm.setEnabled(can_edit)
            if status!=1 or h.classifier.label(photo):confirm.hide()
            management.append(confirm)
            h.classification_panel=(photo,label,confirm)
        if photo["role"] == "base":
            if not photo["enabled"]:
                apply = _button(h, "采用此外部底图", h.enable)
                apply.setEnabled(can_edit and status != 2)
                management.append(apply)
        else:
            participate = CheckBox("参与处理")
            participate.setChecked(photo["enabled"])
            participate.setEnabled(can_edit and status != 2)
            participate.toggled.connect(lambda _: h.enable())
            management.append(participate)
    else:
        fields.addWidget(_section(h, "mediaInfo", "当前照片", _message("没有匹配的素材" if h.doc["photos"] else "尚未导入照片")))
    if photo:
        relink = _button(h, "重新关联…", partial(_relink, h, photo), "folder")
        relink.setEnabled(can_edit)
        management.insert(1 if _status(photo) == 2 else len(management), relink)
    if h.assetBin in ("all", 0, 5) and h.doc["issues"]:
        management.extend(_message(f"{_name(item)}  ·  {item['reason']}", WAIT) for item in h.doc["issues"])
    if management:
        fields.addWidget(_section(h, "mats", "素材管理", *management))
    store = _button(h, "另存为…", h.save_as)
    store.setEnabled(can_edit)
    fields.addWidget(_section(h, "project", "工程", _info("格式", "MeteorCraft · .mcproj"), store))
    fields.addStretch()
    group = _group(photo) if photo else 0
    page = ("全景拼接", "Hα 叠加", "流星合成")[group]
    actions.addWidget(_button(h, f"进入{page}  →", partial(h.go, group+1), kind="primary"))
    return root


def _external_photo(h):
    base = h.doc["base"]
    if base and base["origin"] == "external":
        return base
    return next((photo for photo in reversed(h.doc["photos"]) if photo["role"] == "base"), None)


def _external(h):
    choice = getattr(h, "pano_source_preference", None)
    if choice is not None:
        return choice == "external"
    return bool(h.doc["base"] and h.doc["base"]["origin"] == "external")


def pano_preview(h):
    """Source record for the overview view, or None before a source is available."""
    return _external_photo(h) if _external(h) else h.doc["pano"]


def _set_source(h, external):
    if h.canvas.panorama.changing:
        h.notice("请先确认构图或撤销调整")
        h.refresh()
        return
    h.pano_source_preference = "external" if external else "pano"
    h.pano_pin = h.pano_hover = -1
    h.mode(0)


def _pick_external(h):
    h.pick("base")
    if h.task:
        h.source_pano_import = True


@lru_cache(maxsize=24)
def _preview_tiff(path, _stamp, width, height):
    if width * height > 8_000_000:
        return QPixmap()
    reader = QImageReader(path)
    reader.setScaledSize(QSize(width, height).scaled(480, 270, Qt.AspectRatioMode.KeepAspectRatio))
    picture = reader.read()
    if picture.colorSpace().isValid():
        picture = picture.convertedToColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    return QPixmap.fromImage(picture)


def _pixmap(photo):
    if photo and photo.get("thumb"):
        return QPixmap(photo["thumb"])
    if photo and "role" in photo:
        from thumbnails import Deferred
        return Deferred(photo)
    return QPixmap()


class _PanoImage(_PanoPreview):
    def __init__(self, h):
        super().__init__(_CardHost(h))
        preview = pano_preview(h)
        if preview:
            from thumbnails import bind
            bind(self, _pixmap(preview))
            if not _external(h) and self.pixmap.isNull():
                self.pixmap = _preview_tiff(preview["path"], tuple(preview["stamp"]), preview["width"], preview["height"])


def _footprints(h):
    pano = h.doc["pano"] or {}
    return dict(zip(pano.get("sources", ()), pano.get("footprints", ())))


def _located(footprint):
    return bool(footprint and footprint.get("located",footprint.get("outlines")))


def _pano_left(h):
    preview = pano_preview(h)
    base = h.doc["base"]
    using_preview = (bool(base and preview and base.get("stamp") == preview["stamp"])
                     if _external(h) else adopted(h.doc))
    scroll, layout = _panel(h, "pano_left_y", _PanoScroll())
    state = _good(h, "已采用") if using_preview else _label("待采用" if preview else "未生成", WAIT if preview else MUTED, 11)
    layout.addWidget(_bar(h, "拼接结果", state))
    summary = QWidget()
    stack = _vbox(summary, (14, 14, 14, 10), 7)
    picture = _PanoImage(h)
    picture.clicked.connect(partial(h.mode, 0))
    picture.setEnabled(bool(preview))
    stack.addWidget(picture)
    title = ("外部全景 TIFF" if _external(h) else
             "360° 全景" if h.doc["projection"] == "surround" else "局部接片")
    size = _value(_name(preview), 21) if _external(h) and preview else _dimensions(preview)
    caption = _info(title, size)
    caption.setFixedHeight(18)
    stack.addWidget(caption)
    layout.addWidget(summary)
    scroll.preview = summary
    scroll.picture = picture
    layout.addWidget(_line(2))
    details = QWidget()
    fields = _vbox(details, (15, 13, 15, 15), 10)
    if _external(h):
        layout.addWidget(_bar(h, "底图来源"))
        fields.addWidget(_info("来源", "外部全景 TIFF"))
        fields.addWidget(_info("原片", "只读引用" if preview else "待选择"))
        replace = _button(h, "更换外部全景…" if preview else "导入外部全景…", partial(_pick_external, h), "import")
        replace.setEnabled(not h.task)
        fields.addWidget(replace)
        fields.addWidget(_button(h, "切换至工程拼接", partial(_set_source, h, False)))
        layout.addWidget(details)
    else:
        rows = [p for p in h.doc["photos"] if p["role"] == "pano"]
        footprints = _footprints(h)
        count = sum(_located(footprints.get(p["id"])) for p in rows)
        layout.addWidget(_bar(h, "定位统计", _label(f"{count} / {len(rows)}", MUTED, 11)))
        fields.addWidget(_info("已对齐", _good(h, f"{count} 张") if count else "0 张"))
        progress = QProgressBar()
        progress.setAccessibleName("已对齐")
        progress.setRange(0, max(1, len(rows)))
        progress.setValue(min(count, len(rows)))
        progress.setTextVisible(False)
        progress.setFixedHeight(4)
        progress.setStyleSheet(
            "QProgressBar{background:#131517;border:0;border-radius:2px}"
            "QProgressBar::chunk{background:#66c1a3;border-radius:2px}"
        )
        fields.addWidget(progress)
        fields.addWidget(_info("未参与", f"{sum(not p['enabled'] for p in rows)} 张"))
        layout.addWidget(details)
        missing = [p for p in rows if not _extant(p) or p["id"] in footprints and not _located(footprints[p["id"]])]
        layout.addWidget(_bar(h, "异常照片", _label(str(len(missing)), MUTED, 11)))
        result = QWidget()
        notes = _vbox(result, (18, 12, 14, 12), 6)
        for p in missing:
            notes.addWidget(_message(_name(p), WAIT))
        if not missing:
            notes.addWidget(_good(h, "未发现定位异常") if preview else _label("等待拼接", MUTED))
        layout.addWidget(result)
    layout.addStretch()
    return scroll


def _dimensions(record):
    if record:
        width, height = record.get("native", (record["width"], record["height"]))
        return f"{width} × {height}"
    return "—"

def _choice(title, choices, current, callback):
    box = ComboBox()
    box.setAccessibleName(title)
    for value, label in choices.items():
        box.addItem(label, value)
    box.setCurrentIndex(box.findData(current))
    box.activated.connect(lambda i: callback(box.itemData(i)))
    return field(title, box)


def _sources(h):
    box = QWidget()
    box.setObjectName("panoSources")
    box.setStyleSheet(
        "QWidget#panoSources{background:#151618;border-radius:5px}"
        "QPushButton{background:transparent;color:#acafb3;border-radius:3px}"
        "QPushButton:hover{background:#333538;color:#fff}"
        "QPushButton:checked{background:#424347;color:#fff}"
    )
    row = _hbox(box, (2, 2, 2, 2), 1)
    for external, title in ((False, "工程拼接"), (True, "外部全景 TIFF")):
        button = QPushButton(title)
        button.setFixedHeight(23)
        button.setCheckable(True)
        button.setChecked(_external(h) == external)
        button.clicked.connect(partial(_set_source, h, external))
        row.addWidget(button, 1)
    return box


def _external_actions(h, base):
    from solve_dialog import options_dialog, quality_text

    box = QWidget()
    row = _hbox(box, (0, 0, 0, 0), 6)
    row.addWidget(_button(h, "导入外部全景 TIFF…", partial(_pick_external, h)), 1)
    reference = (base or {}).get("astrometry") or {}
    summary = quality_text(reference)

    def solve():
        if h.task or not base or not _extant(base):
            return
        settings = options_dialog(h, base)
        if settings is not None:
            h.submit("sphere_solve", settings=settings)

    title = "解算结果…" if summary else "天球解算…"
    tooltip = f"天球解算通过\n{summary}" if summary else "自动解算外部共同底图的天球坐标"
    if not base:
        tooltip = "请先采用外部全景 TIFF"
    button = _button(h, title, solve, tooltip=tooltip)
    button.setAccessibleName(title)
    button.setEnabled(bool(base) and _extant(base))
    row.addWidget(button)
    return box


def _project_projection(h, value):
    h.pano_pin = h.pano_hover = -1
    h.view[1] = 0
    if h.doc["projection"] != "surround":
        h.source_local_projection = h.doc["projection"]
    if value != "surround":
        h.source_local_projection = value
    h.edit(h.doc, "projection", value, "pano_preview")


def _stitch_settings(h):
    doc = h.doc
    surround = doc["projection"] == "surround"
    local = getattr(h, "source_local_projection", "auto") if surround else doc["projection"]
    kinds = {local: "局部接片", "surround": "360° 全景"}
    kind = _choice("底图类型", kinds, "surround" if surround else local,
                   partial(_project_projection, h))
    projections = {key: value for key, value in PROJECTIONS.items() if key != "surround"}
    projection = _info("投影方式", PROJECTIONS["surround"]) if surround else _choice(
        "投影方式", projections, doc["projection"], partial(_project_projection, h))
    ready = len(selected(doc, "pano")) >= 2
    stitch = _button(h, "对齐并拼接", partial(h.submit, "stitch"))
    stitch.setEnabled(ready)
    stitch.setToolTip("需要至少两张规格、ICC、焦距相同的正向 RGB TIFF")
    return _section(h, "projection", "拼接设置", kind, projection, stitch)


class _ResetField(QObject):
    def __init__(self, widget, reset):
        super().__init__(widget)
        self.reset = reset
        widget.installEventFilter(self)

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
            self.reset()
            return True
        return False


def _frame_controls(h):
    pano = h.doc["pano"]
    controller = h.canvas.panorama
    controller.bind(pano)
    surround = h.doc["projection"] == "surround"
    keys = {"rotation", "zoom", "vertical"}
    if not surround:
        keys.update(("yaw", "pitch", "roll"))
        if pano and pano.get("allows_wrap"):
            keys.add("wrap_offset")
    crops = {"left", "right", "top", "bottom"}
    draft = {key: controller.draft.get(key, 1 if key == "zoom" else 0) for key, *_ in FRAME_FIELDS}
    controls = {}
    angles, crop = [], []
    for key, title, low, high, suffix in FRAME_FIELDS:
        if key not in keys and key not in crops:
            continue
        widget = QWidget()
        row = _hbox(widget, spacing=8)
        label = _label(title, MUTED)
        label.setFixedWidth(57)
        row.addWidget(label)
        slider = QSlider(HORIZONTAL)
        factor = 100 if key == "zoom" else 10
        slider.setRange(round(low * factor), round(high * factor))
        slider.setValue(round(draft[key] * factor))
        slider.setAccessibleName(title)
        slider.setToolTip("双击重置" if key != "wrap_offset" else "移动相连全景的展开起点 · 双击重置")
        slider.setMinimumWidth(24)
        row.addWidget(slider, 1)
        value = QDoubleSpinBox()
        value.setAccessibleName(f"{title}数值")
        value.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        value.setDecimals(2 if key == "zoom" else 1)
        value.setRange(low, high)
        value.setSuffix(suffix)
        value.setSingleStep(.05 if key == "zoom" else 1)
        value.setKeyboardTracking(True)
        value.setValue(draft[key])
        value.setAlignment(Qt.AlignmentFlag.AlignRight)
        value.setFixedSize(64, 26)
        row.addWidget(value)

        def set_value(n, name=key, control=slider, scale=factor):
            draft[name] = n
            with QSignalBlocker(control):
                control.setValue(round(n * scale))
            controller.edit(draft, any(knob.isSliderDown() for knob, _ in controls.values()))
            apply.setEnabled(controller.changing and not h.task)

        slider.valueChanged.connect(lambda n, target=value, scale=factor: target.setValue(n / scale))
        value.valueChanged.connect(set_value)
        slider.sliderReleased.connect(controller.settle)
        value.editingFinished.connect(controller.settle)
        reset = partial(value.setValue, 1 if key == "zoom" else 0)
        widget.reset_handlers = [_ResetField(control, reset) for control in (label, slider, value.lineEdit())]
        controls[key] = slider, value
        (angles if key in keys else crop).append(widget)

    def reset():
        for name, (_, value) in controls.items():
            value.setValue(1 if name == "zoom" else 0)
        for key in draft.keys() - controls.keys():
            draft[key] = 0
        controller.edit(draft)

    buttons=QWidget()
    row=_hbox(buttons,spacing=8)
    row.addWidget(_button(h, "重置构图", reset, "reset"),1)
    apply=_button(h,"确认构图",controller.commit,tooltip="应用当前构图，撤销可放弃未确认的调整")
    apply.setEnabled(controller.changing and not h.task)
    row.addWidget(apply,1)
    body = _section(h, "framing", "构图旋转" if surround else "局部构图", *angles, buttons)
    crop = _section(h, "source_crop", "裁切", *crop)
    body.setEnabled(bool(pano) and not h.task)
    crop.setEnabled(bool(pano) and not h.task)
    return body, crop


def _after_frame(h, action):
    controller = h.canvas.panorama
    if controller.changing and controller.commit():
        h.source_frame_followup = action
        return
    if not controller.changing:
        action()


def _export_pano(h):
    from pano_export import options_dialog

    def publish():
        panorama = h.doc["pano"]
        if not panorama:
            return
        request = options_dialog(h, panorama)
        if request:
            h.submit("pano_export", **request)

    _after_frame(h, publish)


def _adopt(h, page=None):
    if h.task:
        return
    base = h.doc["base"]
    preview = pano_preview(h)
    if _external(h):
        if not preview or not _extant(preview):
            return
        if not base or base.get("stamp") != preview["stamp"]:
            h.indices[1] = next(i for i, p in enumerate(h.rows) if p["id"] == preview["id"])
            h.enable()
            if h.task:
                h.source_adopt_page=page
                return
        if page == 3:
            h.skip()
        elif page == 2:
            h.go(2)
        return

    if h.canvas.panorama.changing:
        _after_frame(h, partial(_adopt, h, page))
        return
    if adopted(h.doc):
        if page == 3:
            h.skip()
        elif page == 2:
            h.go(2)
        return
    if preview:
        h.submit("adopt_preview")
        if h.task and page is not None:
            h.source_adopt_page = page


def _render_base(h):
    if h.canvas.panorama.changing:
        _after_frame(h, partial(_render_base, h))
    else:
        h.submit("render")


def _pano_right(h):
    root, fields, actions = _inspector(h, ("底图设置", "构图"), ("pano", "guide"), h.panel)
    doc = h.doc
    preview = pano_preview(h)
    external = _external(h)
    base = doc["base"]
    using_preview = (bool(base and preview and base.get("stamp") == preview["stamp"])
                     if external else adopted(doc))
    can_edit = not h.task
    if h.panel == 0:
        source = [_sources(h)]
        if external:
            source.extend((_info("全景文件", _value(_name(preview)) if preview else "尚未选择"),
                           _external_actions(h, base if using_preview and base["origin"] == "external" else None)))
        else:
            source.append(_info("参与拼接", f"{len(selected(doc, 'pano'))} 张照片"))
        fields.addWidget(_section(h, "origin", "底图来源", *source))
        if not external:
            fields.addWidget(_stitch_settings(h))
        result = []
        if not external:
            result.append(_info("星点对齐", _good(h, "已完成") if preview else "等待拼接"))
            if preview:
                engine = "Hugin · 多频段" if preview.get("stitch_engine") == "hugin" else "原生全景拼接"
                result.append(_info("融合方式", engine))
        result.append(_info("输出尺寸", _dimensions(base if using_preview else preview)))
        if not external:
            frame = _button(h, "调整构图", partial(_set_panel, h, 1), "sliders")
            frame.setEnabled(bool(preview))
            result.append(frame)
        fields.addWidget(_section(h, "result", "底图预览", *result))
    else:
        if not external:
            for section in _frame_controls(h):
                fields.addWidget(section)
            if preview:
                width = QSpinBox()
                width.setRange(0, max(preview["native"][0], doc["width"]))
                width.setValue(doc["width"])
                width.setSpecialValueText("原生")
                width.setSuffix(" px")
                width.setKeyboardTracking(False)
                width.setAccessibleName("底图宽度")
                width.valueChanged.connect(lambda n: h.edit(doc, "width", n, "pano_width"))
                high = [_info("底图宽度", width),
                        _message("放大后随视区读取原片，按住左键查看 50% 原片细节。"),
                        _button(h, "重算并采用 16 位底图", partial(_render_base, h), "pano"),
                        _button(h, "导出全景图…", partial(_export_pano, h), "export")]
                if doc["detail"]:
                    high.append(_info("高清块范围", _value(str(doc["detail"]["box"]))))
                fields.addWidget(_section(h, "source_highres", "原片与高清", *high))
            hugin = _button(h, "Hugin 备用拼接", partial(h.submit, "hugin", lens_projection="rectilinear"))
            hugin.setEnabled(len(selected(doc, "pano")) >= 2)
            fallback=[hugin]
            if (doc.get("pano") or {}).get("stitch_engine")=="hugin":
                fallback.append(_button(h,"按现有构图重建接缝",partial(h.submit,"hugin",rebuild=True)))
            fields.addWidget(_section(h, "source_hugin", "备用拼接", _message("仅用于已确认的直线镜头。"), *fallback))
        projection = (preview or {}).get("projection", doc["projection"])
        guides = _button(h, "隐藏参考线" if h.gridLines else "显示参考线", partial(h.toggle, "gridLines"), "guide")
        zoom = _button(h, "原像素预览", h.canvas.panorama.zoom_native, "search")
        fields.addWidget(_section(h, "preview", "预览",
            _info("投影", "外部全景 TIFF" if external else PROJECTIONS.get(projection, projection)),
            guides, zoom))
    fields.addStretch()
    fields.parentWidget().setEnabled(can_edit)
    title = "前往 Hα 叠加" if using_preview else "采用底图并前往 Hα"
    primary = _button(h, title + "  →", partial(_adopt, h, 2), kind="primary")
    skip = _button(h, "跳过 Hα，直接前往流星合成", partial(_adopt, h, 3), kind="plain")
    for button in (primary, skip):
        button.setEnabled(can_edit and bool(preview or using_preview))
        actions.addWidget(button)
    return root


def task_failed(h, reset_frame=True):
    if reset_frame:
        h.source_frame_followup = None
        h.canvas.panorama.frame_failed()
    h.source_adopt_page = None
    h.source_relink = None
    h.source_pano_import = False


def task_finished(h, kind):
    """Apply an explicit follow-up only after the existing processing job succeeds."""
    page = getattr(h, "source_adopt_page", None)
    relink = getattr(h, "source_relink", None)
    external = getattr(h, "source_pano_import", False)
    followup = getattr(h, "source_frame_followup", None)
    h.source_frame_followup = None
    task_failed(h, reset_frame=False)

    if kind in ("render","adopt_preview","scan") and page is not None:
        h.page = page
        h.candidate = 0
        return
    if kind in ("stitch", "hugin"):
        h.pano_source_preference = "pano"
        h.pano_pin = h.pano_hover = -1
    if kind == "sphere_solve":
        reference = h.doc["base"]["astrometry"]
        metrics = reference["validation"]
        h.status = (f'底图解算通过 · {metrics["heldout"]} 颗独立保留星 · '
                    f'P95 {metrics["p95_px"]:.2f} px')
    if kind == "frame":
        h.pano_pin = h.pano_hover = -1
        h.canvas.panorama.bind(h.doc["pano"])
        if followup:
            committed = h.doc
            QTimer.singleShot(0, lambda: followup() if h.doc is committed and not h.task and not h.canvas.panorama.changing else None)
    if kind != "scan":
        return
    h.assetBin = "all"
    h.query = ""
    if external and h.doc["base"] and h.doc["base"]["origin"] == "external" and not h.doc["issues"]:
        h.pano_source_preference = "external"
        h.page = 1
        h.view[1] = 0
    if not relink:
        return
    previous, path = relink
    rows = h.doc["photos"]
    replacement = next((p for p in rows if p["role"] == previous["role"] and p["path"] == path), None)
    if not replacement or h.doc["issues"]:
        return
    if replacement["id"] != previous["id"]:
        import project_session
        project_session.detach_anchor(h.doc,{previous["id"]})
        project_session.invalidate(h.doc,previous)
        rows.remove(replacement)
        index = next(i for i, p in enumerate(rows) if p["id"] == previous["id"])
        rows[index] = replacement
    for key in ("separation", "expansion", "feather"):
        replacement[key] = previous[key]
    if replacement["role"] != "base":
        replacement["enabled"] = previous["enabled"]
    h.indices[0] = rows.index(replacement)

class _CardHost:
    def __init__(self, host, panorama=False):
        self.host = host
        self.panorama = panorama
        self.rows = tuple(host.rows if panorama else host.asset_rows)

    def __getattr__(self, name):
        return getattr(self.host, name)

    def thumb(self, _group, index, _width, _height, kind=""):
        if kind == "ref":
            return QPixmap()
        return _pixmap(self.rows[index])

    def select_asset(self, _group, index):
        if self.panorama:
            self.pick_pano(index)
        else:
            self.host.choose(index)

    def pick_pano(self, index, double=False):
        from time import monotonic
        from PyQt6.QtWidgets import QApplication

        h = self.host
        previous, time = getattr(h, "pano_last_click", (-1, 0.0))
        now = monotonic()
        raw = double or index == previous and (now - time) * 1000 <= QApplication.doubleClickInterval()
        h.pano_last_click = (-1 if raw else index, now)
        pin = self.footprint(index)
        if raw or pin < 0:
            h.pano_pin = h.pano_hover = -1
            h.choose(index)
            return
        h.pano_pin = pin
        h.pano_hover = -1
        h.indices[1] = index
        h.mode(0)

    def footprint(self, index):
        sources = (self.host.doc["pano"] or {}).get("sources", ())
        uid = self.rows[index]["id"]
        return sources.index(uid) if uid in sources else -1


class _RealCard(_Card):
    def __init__(self, proxy, asset, role, active=False):
        self.proxy = proxy
        self.display = role
        super().__init__(proxy, asset, "grid" if role == "grid" else "asset", active)
        self.photo = proxy.rows[asset.i]
        if not proxy.panorama and self.photo['id'] in getattr(proxy.host,'asset_batch',()):
            self.selected=True
        if proxy.panorama:
            footprint = _footprints(proxy.host).get(self.photo["id"])
            self.tag = "已定位" if _located(footprint) else "待定位" if not asset.status else STATUSES[asset.status]
            self.tint = GREEN if _located(footprint) else WAIT
        self.sync_badge()

    def mousePressEvent(self,event):
        if (not self.proxy.panorama and event.button()==Qt.MouseButton.LeftButton and
                event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)):
            _select_batch(self.proxy.host,self.asset.i,event.modifiers())
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        import project_session
        h=self.proxy.host
        if h.task:return
        ids=batch_ids(h) if not self.proxy.panorama else []
        if self.photo['id'] not in ids:ids=[self.photo["id"]]
        actions=[("整理所选素材…" if len(ids)>1 else "整理此素材…",partial(project_session.manage,h,ids))]
        if not self.proxy.panorama:
            def retry():
                if not _extant(self.photo):
                    _relink(h,self.photo)
                    return
                h.canvas.requested=None
                h.choose(self.asset.i)
                h.update_images()
            actions.append(("重新载入预览",retry))
        h.popup(actions)
        event.accept()

    def sync_badge(self):
        asset=self.asset
        if not self.proxy.panorama:
            status=self.asset.status
            if status==1 and self.photo.get('content_role','unclassified')!='unclassified':
                status=0
            self.tag,self.tint=badge(self.proxy.host,self.photo,status)
        self.update()
        accessible = f"{asset.name} · {self.tag}" if self.tag else asset.name
        self.setAccessibleName(accessible)
        self.setToolTip(f"{accessible}\n{self.photo['path']}")

    def enterEvent(self, event):
        if self.proxy.panorama:
            self.proxy.host.pano_hover = self.proxy.footprint(self.asset.i)
            self.proxy.host.canvas.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        if self.proxy.panorama:
            self.proxy.host.pano_hover = -1
            self.proxy.host.canvas.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.proxy.panorama:
                self.setDown(False)
                self.proxy.pick_pano(self.asset.i, double=True)
                event.accept()
                return
            if self.display == "grid":
                self.setDown(False)
                host = self.proxy.host
                host.indices[0] = self.asset.i
                host.mode(0)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        if self.display != "list":
            super().paintEvent(event)
            return
        if self.pixmap is None:
            from thumbnails import bind
            bind(self, _pixmap(self.photo))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        shade = "#393b40" if self.selected else "#323438" if self.underMouse() else "#27292c"
        from theme import theme_color
        painter.fillRect(self.rect(), theme_color(shade,"surface"))
        tile = QRect(8, 3, 68, max(1, self.height()-6))
        painter.fillRect(tile, QColor("#131517"))
        if not self.pixmap.isNull():
            _draw_cover(painter, tile, self.pixmap)
        font = self.font()
        align = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        font.setPixelSize(12)
        font.setBold(self.selected)
        painter.setFont(font)
        painter.setPen(theme_color("#ffffff" if self.selected else TEXT))
        width = self.width() - 94
        name = painter.fontMetrics().elidedText(self.asset.name, Qt.TextElideMode.ElideMiddle, width)
        painter.drawText(QRect(86, 0, width, self.height() // 2+1), align, name)
        font.setPixelSize(11)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(theme_color(MUTED))
        painter.drawText(QRect(86, self.height() // 2, width, self.height() // 2), align,
                         tr(f"{ROLES[self.photo['role']]}  ·  {self.tag or _format(self.photo)}"))


class _RealGrid(_GridContents):
    def __init__(self, h):
        QWidget.__init__(self)
        proxy = _CardHost(h)
        self.cards = [_RealCard(proxy, asset, "grid", asset.i == h.indices[0]) for asset in _assets(h)]
        self.empty = _label("没有匹配的素材" if h.doc["photos"] else "尚未导入照片", MUTED)
        self.empty.setParent(self)
        self.empty.setHidden(bool(self.cards))
        for card in self.cards:
            card.setParent(self)
        self.setObjectName("sourceGridContents")
        self.setStyleSheet("QWidget#sourceGridContents{background:#1a1b1d}")
        self._arrange()


def grid(h):
    scroll = _Scroll()
    scroll.setAccessibleName("素材网格")
    scroll.setWidget(_RealGrid(h))
    bar = scroll.verticalScrollBar()
    previous = getattr(h, "source_grid_y", 0)
    bar.valueChanged.connect(lambda value: setattr(h, "source_grid_y", value))
    _after(scroll, lambda: bar.setValue(previous))
    return scroll


def clear_pano_selection(h):
    if h.page != 1 or h.view[1] != 0 or h.pano_pin < 0 or h.task:
        return
    h.pano_pin = h.pano_hover = -1
    h.pano_last_click = (-1, 0.)
    reel = h.tray.findChild(_Reel)
    if reel and reel.current:
        reel.current.selected = False
        reel.current.update()
        reel.current = None
    # Keep the last navigated index, camera, scroll offset and global seam mode.
    h.canvas.update()


class _Reel(_Scroll):
    def __init__(self, h, rows, mode, panorama):
        super().__init__(horizontal=True)
        self.host = h
        self.mode = mode
        self.cards = []
        self.current = None
        self.panorama = panorama
        self.blank_press = None
        self.setAccessibleName("底图序列" if panorama else "素材池")
        body = QWidget()
        cells = QGridLayout(body)
        cells.setContentsMargins(6 if mode == "list" else 15, 9, 15, 4)
        cells.setHorizontalSpacing(2 if mode == "list" else 10)
        cells.setVerticalSpacing(1)
        cells.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        body.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
        proxy = _CardHost(h, panorama)
        self.was_batch=bool(not panorama and getattr(h,"asset_batch",None))
        for offset, asset in enumerate(rows):
            active = (proxy.footprint(asset.i) >= 0 and proxy.footprint(asset.i) == h.pano_pin
                      if panorama and h.view[1] == 0 else asset.i == h.indices[int(panorama)])
            card = _RealCard(proxy, asset, mode, active)
            self.cards.append(card)
            r, c = (offset % 2, offset // 2) if mode == "list" else (0, offset)
            cells.addWidget(card, r, c)
            if active:
                self.current = card
        if not rows:
            message = "没有匹配的素材" if not panorama and h.doc["photos"] else "尚未导入照片"
            cells.addWidget(_label(message, MUTED), 0, 0)
        self.setWidget(body)
        self.size_cards(114)
        bar = self.horizontalScrollBar()
        key = "pano_reel_x" if panorama else "source_reel_x"
        previous = getattr(h, key, 0)
        bar.valueChanged.connect(lambda value: setattr(h, key, value))

        def restore():
            bar.setValue(previous)
            if self.current:
                rect = self.current.geometry()
                if rect.left() < bar.value() or rect.right() >= bar.value() + self.viewport().width():
                    bar.setValue(rect.center().x() - self.viewport().width() // 2)

        _after(self, restore)

    def mousePressEvent(self, event):
        self.blank_press = None
        if (self.panorama and event.button() == Qt.MouseButton.LeftButton and not event.modifiers()
                and self.viewport().childAt(event.position().toPoint()) in (None, self.widget())):
            self.blank_press = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        start, self.blank_press = self.blank_press, None
        if (start is not None and event.button() == Qt.MouseButton.LeftButton and not event.modifiers()
                and (start - event.position()).manhattanLength() < 2):
            clear_pano_selection(self.host)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def size_cards(self, available_height):
        width = 270 if self.mode == "list" else self.host.thumbnail_width
        height = (available_height - 13) // 2 if self.mode == "list" else min(118, available_height - 13)
        for card in self.cards:
            card.setFixedSize(width, max(24, height))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.size_cards(self.viewport().height())

    def scroll_by(self, direction):
        bar = self.horizontalScrollBar()
        bar.setValue(bar.value() + direction * round(self.viewport().width() * .76))


def _search(h):
    widget = QWidget()
    widget.setObjectName("sourceSearch")
    widget.setMaximumWidth(187)
    widget.setMinimumWidth(75)
    widget.setFixedHeight(25)
    widget.setStyleSheet(
        "QWidget#sourceSearch{background:#17181a;border:1px solid #3a3c40;border-radius:4px}"
        "QLineEdit{background:transparent;border:0;color:#e6e7ea;padding:0}"
    )
    row = _hbox(widget, (7, 0, 5, 0), 5)
    row.addWidget(_icon(h, "loupe", 14, MUTED))
    field = QLineEdit(h.query)
    field.setMinimumWidth(0)
    field.setPlaceholderText("按文件名查找")
    field.setAccessibleName("按文件名查找")
    field.setClearButtonEnabled(True)
    row.addWidget(field, 1)
    cursor = getattr(h, "source_search_cursor", None)
    h.source_search_cursor = None
    if cursor is not None:
        def restore():
            field.setFocus()
            field.setCursorPosition(min(cursor, len(field.text())))
        _after(field, restore)

    def update(text):
        h.query = text
        h.source_search_cursor = field.cursorPosition()
        h.source_reel_x = h.source_grid_y = 0
        _refresh_assets(h)

    field.textChanged.connect(update)
    return widget


def _summary(h, photo, panorama):
    widget = QWidget()
    row = _hbox(widget, (15, 8, 15, 8), 15)
    image = QLabel()
    from thumbnails import Deferred, bind
    def scaled(pixmap):
        return pixmap.scaled(120, 67, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    bind(image, Deferred(photo, scaled) if photo and not photo.get("thumb") else scaled(_pixmap(photo)) if photo else QPixmap())
    image.setFixedSize(120, 67)
    row.addWidget(image)
    if photo:
        text = QWidget()
        labels = _vbox(text, spacing=2)
        labels.addWidget(_value(_name(photo), 42))
        labels.addWidget(_label(f"{ROLES[photo['role']]}  ·  {_format(photo)}  ·  只读", MUTED, 11))
        row.addWidget(text)
        if not panorama:
            row.addWidget(_button(h, "单张预览", partial(h.mode, 0)))
    else:
        row.addWidget(_label("尚未选择全景 TIFF" if panorama else "未选择照片", MUTED))
    row.addStretch()
    return widget


def _dock(h, catalog=None):
    panorama = h.page == 1
    root = QWidget()
    stack = _vbox(root)
    bar = QWidget()
    bar.setObjectName("sourceDock")
    bar.setStyleSheet("QWidget#sourceDock{background:#262729;border-bottom:1px solid #141517}")
    bar.setFixedHeight(40 if h.width() >= 1680 and h.height() >= 950 else 33 if h.height() <= 810 else 37)
    row = _hbox(bar, (13, 0, 12, 0), 6)
    row.addWidget(_icon(h, "strip", 16, "#c3c5c8"))
    row.addWidget(_label("底图序列" if panorama else "素材池", TEXT, 14 if h.height()>=950 else 13, bold=True))
    row.addSpacing(7)
    row.addWidget(_divider())
    row.addSpacing(7)
    stack.addWidget(bar)
    if panorama:
        external = _external(h)
        photos = [Asset(0, i, _name(p), _status(p)) for i, p in enumerate(h.rows) if p["role"] == "pano"]
        row.addWidget(_label("外部全景 TIFF" if external else f"{len(photos)} 张", MUTED, 11))
        if not external and photos and h.width() > 800:
            row.addSpacing(10)
            row.addWidget(_label("单击查看接缝归属，双击查看原片", MUTED, 11))
        area = _summary(h, _external_photo(h), True) if external else _Reel(h, photos, "asset", True)
    else:
        photos = _assets(h, catalog)
        row.addWidget(_label(f"{len(photos)} 张", MUTED, 12))
        row.addSpacing(7)
        row.addWidget(_divider())
        row.addSpacing(7)
        row.addWidget(_search(h))

        def sort():
            h.asset_ascending = not ascending
            h.refresh()

        def list_mode():
            h.asset_as_list = not listed
            h.source_reel_x = 0
            h.mode(0)

        ascending = getattr(h, "asset_ascending", True)
        order = _button(h, "", sort, "sort", kind="tool", tooltip="文件名降序" if ascending else "文件名升序")
        order.setCheckable(True)
        order.setChecked(not ascending)
        row.addWidget(order)
        listed = getattr(h, "asset_as_list", False)
        listing = _button(h, "", list_mode, "list", kind="tool", tooltip="列表视图")
        listing.setCheckable(True)
        listing.setChecked(listed)
        row.addWidget(listing)
        area = _summary(h, selected_asset(h), False) if h.view[0] == 1 else _Reel(h, photos, "list" if listed else "asset", False)
    row.addStretch()
    if h.width() >= 550:
        slider = QSlider(HORIZONTAL)
        slider.setRange(86, 180)
        slider.setValue(h.thumbnail_width)
        slider.setAccessibleName("缩略图尺寸")
        slider.setFixedWidth(84 if h.width() >= 850 else 57)

        def size_changed(value):
            h.thumbnail_width = value
            if isinstance(area, _Reel):
                area.size_cards(area.viewport().height())

        slider.valueChanged.connect(size_changed)
        row.addWidget(_button(h, "", lambda: slider.setValue(slider.value() - 12), "minus", kind="tool", tooltip="缩小缩略图"))
        row.addWidget(slider)
        row.addWidget(_button(h, "", lambda: slider.setValue(slider.value() + 12), "plus", kind="tool", tooltip="放大缩略图"))
        row.addWidget(_divider())
        for direction, title, glyph in ((-1, "向前滚动", "left"), (1, "向后滚动", "right")):
            button = _button(h, "", lambda _, delta=direction: area.scroll_by(delta), glyph, kind="tool", tooltip=title)
            button.setEnabled(isinstance(area, _Reel))
            row.addWidget(button)
        slider.setEnabled(isinstance(area, _Reel))

    stack.addWidget(area, 1)
    stack.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
    root.setMinimumSize(0, 0)
    return root


def build(h):
    """Return the V2.1 panels for the current live source workspace."""
    if h.page == 1:
        return _pano_left(h), _pano_right(h), _dock(h)
    catalog = _catalog(h)
    return _asset_left(h, catalog), _asset_right(h), _dock(h, catalog)
