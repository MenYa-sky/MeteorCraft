"""Provision the three immutable upstream assets for local development."""
from pathlib import Path
import hashlib
import json
import sys
import shutil
import urllib.request
from urllib.parse import urlparse
import uuid

LAB=Path(__file__).resolve().parents[1]
from app_runtime import engine_path, BUNDLE
ENGINE=engine_path()
HOME=ENGINE
FILES={'resources/catalogs/hip_main.dat':'58ceabb104d647160d9437ce6e513a02a036bb4ad9f8879a5a22fd52943616e0',
       'resources/catalogs/tetra3-default.npz':'4fad84d8d7d922e240abbb557dd6329ed94468c76657eebd4a3d9d042ab0f412',
       'resources/models/skyseg.onnx':'ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39'}


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(name):
    path=HOME/name
    if not path.is_file() or digest(path)!=FILES[name]:
        raise ValueError(f'{path.name} 缺失或校验失败，请运行 desktop/resources.py')
    return path


def activate(stars=True):
    """Process-local resource bindings for the unmodified 1.3.1 loaders."""
    import color_management
    color_management.install(ENGINE)
    from meteor_align import sky_segment
    sky_segment.MODEL=checked('resources/models/skyseg.onnx')
    if not stars:return
    from meteor_align import blind_solver,catalog_solver
    # CatalogSolver derives only the HIP data directory from this module path.
    # All code (including the tetra3 vendor import) still comes from ENGINE.
    checked('resources/catalogs/hip_main.dat')
    catalog_solver.__file__=str(HOME/'meteor_align/catalog_solver.py')
    vendor=str(ENGINE/'meteor_align/vendor')
    if vendor not in sys.path:sys.path.insert(0,vendor)
    from tetra3 import Tetra3
    blind_solver._engine=Tetra3(load_database=checked('resources/catalogs/tetra3-default.npz'))


def provision():
    manifest=(ENGINE/'docs/development/第三方来源与资源清单.md').read_text('utf8')
    rows=json.loads(manifest.split('<!-- RESOURCE_MANIFEST -->')[1].split('```json')[1].split('```')[0])
    if {r['path']:r['sha256'] for r in rows}!=FILES:raise ValueError('资源清单与 1.3.1 不符')
    errors=[]
    for item in rows:
        name=item['path']
        path=HOME/name
        path.parent.mkdir(parents=True,exist_ok=True)
        try:
            if path.exists():
                if digest(path)!=FILES[name]:raise ValueError('已有文件校验失败，保留现场')
            else:
                if urlparse(item['url']).hostname not in ('cdsarc.cds.unistra.fr','raw.githubusercontent.com','huggingface.co'):
                    raise ValueError('未知来源')
                print('下载',name,flush=True)
                urls=[item['url']]
                if name.endswith('/hip_main.dat'):
                    urls.append('https://raw.githubusercontent.com/Lokilife/hipparcos-data/master/hip_main.dat')
                for url in urls:
                    try:
                        with urllib.request.urlopen(url,timeout=90) as response:
                            temp=path.with_suffix('.'+uuid.uuid4().hex+'.part')
                            with temp.open('xb') as stream:shutil.copyfileobj(response,stream,1024**2)
                        if digest(temp)!=FILES[name]:raise ValueError('资源摘要不匹配')
                        temp.rename(path)
                        break
                    except OSError:
                        if url==urls[-1]:raise
            print(name,path.stat().st_size,FILES[name],flush=True)
        except Exception as exc:errors.append((name,str(exc)));print(errors[-1],flush=True)
    if errors:raise SystemExit(1)


if __name__=='__main__':provision()
