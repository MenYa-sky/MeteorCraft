"""Portable export identities. Digest inputs in the worker, never in Qt refresh."""
from copy import deepcopy
from hashlib import sha256
import json
import re
from pathlib import Path
from contextlib import contextmanager

from project_geometry import rebind_state
from project_package import _sources

CHANGED = '原片、工程附件或导出设置已变化，无法复用检查点，请重新导出'
RECEIPT = 'checkpoint-inputs.json'
PUBLISHED = '该任务已交付，请勿重复恢复'


def lineage(work, identifier):
    """All continuations share one publication decision, even after another crash."""
    seen = set()
    while True:
        if not re.fullmatch('[0-9a-f]{32}', identifier) or identifier in seen:
            raise ValueError(CHANGED)
        seen.add(identifier)
        folder = work / identifier
        request = json.loads((folder / 'request.json').read_bytes())
        if request['kind'] != 'export':
            raise ValueError(CHANGED)
        identifier = request['args'].get('resume')
        if identifier is None:
            return folder


def unpublished(root):
    if (root / 'published.json').exists():
        raise ValueError(PUBLISHED)
    intent = root / 'publication-intent.json'
    if intent.exists():
        target = Path(json.loads(intent.read_bytes())['target'])
        # An inaccessible drive does not prove a previous rename failed.
        target.parent.stat()
        try:
            target.lstat()
        except FileNotFoundError:
            return
        raise ValueError(PUBLISHED)


def committed_target(folder):
    """Distinguish a completed rename from a pre-existing destination after a crash."""
    from processing import delivery_identity
    try:
        root = lineage(folder.parent, folder.name)
        intent = json.loads((root/'publication-intent.json').read_bytes())
        if intent["task"] != folder.name:
            return None
        target = Path(intent["target"])
        if target.name != folder.name or not target.is_absolute():
            return None
        files = intent["identity"]
        if not files or "manifest.json" not in files:
            return None
        manifest = json.loads((target/'manifest.json').read_bytes())
        if manifest["files"] and delivery_identity(target,manifest["files"]) == files:
            return target
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        return None


def has_progress(folder):
    if json.loads((folder/'checkpoint.json').read_bytes()):
        return True
    # The worker verifies the full digest before using source samples.
    for meta in folder.glob('roi-*.json'):
        if not re.fullmatch(r'roi-[0-9a-f]{64}',meta.stem) or meta.stat().st_size>65536:
            continue
        binary = meta.with_suffix('.bin')
        if binary.is_file() and 0 < binary.stat().st_size <= 64_000_000:
            data = json.loads(meta.read_bytes())
            if data.get('key') == meta.stem and data.get('boxes') and data.get('sha256'):
                return True
    return False


@contextmanager
def publication(folder, destination, identity=None):
    import msvcrt
    from processing import write_json
    root = lineage(folder.parent, folder.name)
    with (root / 'publication.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        unpublished(root)
        record = dict(target=str(destination), task=folder.name)
        if identity is not None:
            record['identity'] = identity
        write_json(root / 'publication-intent.json', record, durable=True)
        yield
        try:
            write_json(root / 'published.json', record, durable=True)
        except OSError:
            # The intent plus the committed directory still block replay.
            pass


def required_photos(doc):
    """Restrict source checks to the layers being rendered, never to UI focus."""
    wanted = set(doc['output']['include'])
    tracks = bool(wanted & {'meteors','layerOnly'})
    needs_rgb = 'rgbHa' in wanted or (tracks and doc.get('merge') and
            ('meteors' in wanted or doc['merge'].get('method') == 'sphere'))
    panorama = (doc.get('base') or {}).get('adopted_pano') or {}
    for row in doc['photos']:
        if not row['enabled']:
            continue
        role = row['role']
        if role == 'meteor' and not (tracks and any(c['state']==1 for c in row['candidates'])):
            continue
        if role == 'ha' and not (wanted & {'merge','separateHa'} or needs_rgb and doc.get('ha')):
            continue
        if role == 'pano' and row['id'] not in panorama.get('sources', ()):
            continue
        yield row


def fingerprint(doc, runs, check=None):
    from processing import adopted_doc, stamp, verify
    state = deepcopy(adopted_doc(doc))
    for key in ('export_check', 'export', 'pano_export', 'issues', 'detail', 'package', 'import_summary'):
        state.pop(key, None)
    paths, stamps, hashes = {}, {}, {}
    def record(file, name, marker, expected=None):
        if check is None:
            return
        if name in hashes:
            if expected and hashes[name] != expected:
                raise ValueError(CHANGED)
            return
        digest = sha256()
        with file.open('rb') as stream:
            while block := stream.read(2 << 20):
                check()
                digest.update(block)
        if stamp(file) != marker or expected and digest.hexdigest() != expected:
            raise ValueError(CHANGED)
        hashes[name] = digest.hexdigest()

    for old, (file, info, name) in _sources(state, runs).items():
        key = (old, info.st_size, info.st_mtime_ns)
        paths[old] = name
        stamps[key] = [name, *key[1:]]
        record(file, name, list(key))
    required = {id(p) for p in required_photos(state)}
    for photo in state['photos']:
        expected = photo.pop('sha256', None)
        if id(photo) in required:
            file = verify(photo)
            record(file, paths.get(str(file), str(file)), photo['stamp'], expected)
    base = state.get('base')
    if base:
        file = verify(base)
        record(file, paths.get(str(file), str(file)), base['stamp'])
    data = rebind_state(state, paths, stamps)
    if (set(state['output']['include']) & {'layerOnly','meteors'} and
            any((p.get('alignment') or {}).get('method')=='icrs' for p in state['photos'])):
        data = [data, 'icrs-global-f32']
    if state.get('ha') and {'rgbHa','meteors','layerOnly'}.intersection(state['output']['include']):
        # A TIFF produced by the previous output-grid weighting cannot be
        # combined with layers rendered by the adopted panorama recipe.
        from resources import FILES
        data = [data, 'ha-delivery-v2', FILES['resources/models/skyseg.onnx']]
    raw = json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False).encode('utf8')
    return dict(settings=sha256(raw).hexdigest(), files=hashes)


def matches(folder, before, doc, runs, current=None, check=None):
    receipt = folder / RECEIPT
    if receipt.exists():
        expected = json.loads(receipt.read_bytes())
    else:
        # Pre-8.3 jobs lack a receipt. Check the original signed rows and
        # compare both sets of attachments, never accept a basename match.
        if before.get('ha') and {'rgbHa','meteors','layerOnly'}.intersection(before['output']['include']):
            return False
        expected = fingerprint(before, runs, check)
    if current is None:
        current = fingerprint(doc, runs, check)
    return expected['settings'] == current['settings'] and (check is None or expected == current)
