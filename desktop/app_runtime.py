"""Resolve either the immutable local bundle or the pinned development checkout."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'runtime' / 'engine'


BUNDLED = (ROOT/'runtime').exists()
# All sub-processes derive the same paths, regardless of their working directory.
STORE = Path(os.environ['LOCALAPPDATA'])/'MeteorCraft'/'Data'/'1.4' if BUNDLED else ROOT/'.cache'/'profile'
WORK = STORE/'cache'/'jobs'
LOGS = STORE/'logs'
SETTINGS = STORE/'settings'


def prepare_profile():
    if not STORE.is_absolute() or (BUNDLED and STORE.resolve().is_relative_to(ROOT)):
        raise ValueError('无效的用户数据目录')
    for directory in (WORK, LOGS, SETTINGS, STORE/'tasks', STORE/'recovery', STORE/'diagnostics'):
        directory.mkdir(parents=True,exist_ok=True)
        if directory.resolve()!=directory:
            raise ValueError('用户数据目录不能经过链接或联接')


def engine_path():
    return BUNDLE if BUNDLED else ROOT


def bind(engine, revision, *, verified=None):
    if engine != engine_path():
        raise ValueError('处理引擎路径与当前版本不一致')
    if engine == BUNDLE:
        data = json.loads((engine.parent/'engine.json').read_bytes())
        if data.get('revision') != revision or not data.get('files'):
            raise ValueError('内置引擎版本不符')
        actual = {p.relative_to(engine).as_posix() for p in engine.rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts}
        if actual != set(data['files']):
            raise ValueError('内置引擎文件清单不符')
        resolved_engine = engine.resolve()
        for name in actual:
            p = engine / name
            if not p.resolve().is_relative_to(resolved_engine):
                raise ValueError('内置引擎路径无效')
            with p.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != data['files'][name]:
                    raise ValueError('内置引擎文件校验失败 · '+p.name)
    elif not (engine/'meteor_align/sky_engine/windows-x64.json').is_file():
        raise ValueError('正式算法源码不完整')
    if verified:verified()
    sys.path[:0] = [str(engine/'src'),str(engine)]
    import color_management
    color_management.install(engine)
    # Bind native TIFF and viewport sampling before any export-only operation.
    import local_chart
