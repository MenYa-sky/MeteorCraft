"""Isolated photo worker. Only an explicit, signed, user-ordered input list."""
import os,sys,json,traceback,types,hashlib
from pathlib import Path
host=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(host),str(host/'src')]
__package__='meteor_align.sky_engine'
work=Path.cwd()
if not (work/'request.json').is_file():raise ValueError("缺少当前任务")
from .parallel import bounded
os.environ.update(IPC=str(bounded(12)),TRIAL='preview',P20_TEMP=str(work),DIRECT='1',P2='1',P3='1',P4='1',
                  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(bounded(2)),TMP=str(work),TEMP=str(work))
def solve():
    from . import job13
    config=json.loads((work/'request.json').read_bytes())
    paths=tuple(Path(row[0]) for row in config['files'])
    proj=config['projection']
    if job13.read_inputs(paths,proj)!=config:raise ValueError('原片或焦距信息已变化')
    if len(paths)>8:
        try:import onnxruntime
        except ImportError:pass
    from . import main6; from . import read6; from . import guards7; import numpy as np; import tifffile
    from .order18 import sequence, reorder, for_render
    from .output22 import display, profile
    from .verify25 import plan, compact
    from meteor_align.project import signature
    from meteor_align.native29 import encode,write_image
    job13.install_reader(read6)
    order=sequence(paths,proj)
    icc=profile(paths)
    def tick(arr,stage):
        if (work/'early.bin').exists():return
        write_image(work/'frame.tmp',display(np.ascontiguousarray(arr),icc))
        (work/'frame.tmp').replace(work/'early.bin')
    delivered=[]
    def completed(args,zones,mc,masks,field,out):
        b=dict(args=args,zones=zones,mc=mc,masks=masks)
        if field is not None:b['field19']=np.asarray(field)
        if order!=list(range(len(paths))):b['solver_order']=order
        reorder(b,order)
        if tuple(b['args'][0])!=paths:raise ValueError("镜头与素材顺序不符")
        guards7.validate_solution(len(paths),*b['args'][1:5])
        tifffile.imwrite(work/'preview.tif',out.astype(np.uint16)*257,photometric='rgb',
                         extrasamples='unassalpha',iccprofile=icc,metadata=None)
        write_image(work/'image.tmp',display(out,icc))
        (work/'image.tmp').replace(work/'fused.bin')
        delivered.append(b)
    main6.run('scene',config,tick,inputs=[paths[i] for i in order],completed=completed)
    # Do not hold the preview worker's temporary layers while verifying the full-size stars.
    if len(delivered)!=1:raise ValueError('未完成原生几何与选缝')
    b=delivered.pop()
    b['verified22']=compact(plan(for_render(b)))
    if [signature(path) for path in paths]!=config['files']:raise ValueError('核验时照片变化')
    data=encode(b,config['files'],(work/'preview.tif').read_bytes())
    (work/'geometry.mcs').write_bytes(data)
if __name__=='__main__':
    try:solve()
    except Exception as exc:
        (work/'reason.txt').write_text(str(exc) or type(exc).__name__,'utf8')
        traceback.print_exc()
        sys.exit(2)
