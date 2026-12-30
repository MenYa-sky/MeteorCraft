"""Versioned native stitch in a regular MeteorCraft project. Never passed to a PTO tool."""
import base64,hashlib,json,math,os,struct,sys,io,subprocess,zipfile,threading
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import numpy as np
from .project import signature

MAGIC=b'MeteorCraft-sky-v1 '
def native(data):return isinstance(data,bytes) and data.startswith(MAGIC)
def digest(data):return hashlib.sha256(data).hexdigest()

def write_image(path,image):
    h,w=image.shape[:2]
    if image.shape!=(h,w,4) or image.dtype!=np.uint8:raise ValueError('预览格式错误')
    path.write_bytes(struct.pack('<II',w,h)+image.tobytes())

def read_image(path):
    from PyQt6.QtGui import QImage
    data=path.read_bytes()
    w,h=struct.unpack('<II',data[:8])
    if len(data)!=8+4*w*h or not 1<w<=8192 or not 1<h<=8192:raise ValueError('预览数据损坏')
    raw=data[8:]
    return QImage(raw,w,h,4*w,QImage.Format.Format_RGBA8888).copy()

def encode(b,sources,pixels):
    from .sky_engine.star_verification import size
    ps,R,*geometry=b['args']
    stream=io.BytesIO()
    extras={}
    if b.get('zones') is not None:extras.update(zip(['seg','sky','ground'],b['zones']))
    if 'field19' in b:extras['field19']=b['field19']
    np.savez_compressed(stream,R=R,mc=b['mc'],masks=np.packbits(b['masks'],axis=-1),**extras)
    raw=stream.getvalue()
    head=dict(sources=sources,geometry=geometry,native=size(b['args'])[:2],model=digest(raw),
              preview=digest(pixels),verified22=b['verified22'],order=b.get('solver_order'))
    return MAGIC+json.dumps(head,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()+b'\n'+base64.b64encode(raw)+b'\n'

@lru_cache(5)
def head(data):
    end=data.find(b'\n')
    if not native(data) or not 0<end<=1_000_000 or len(data)>96_000_000:raise ValueError('无效的原生配方')
    meta=json.loads(data[len(MAGIC):end])
    f,k1,k2,mode,w,h,hf=meta['geometry']
    n=len(meta['sources'])
    if not (mode in ('stereo','equi','unrolled') and 2<=n<=128 and type(w)==type(h)==int
            and 2<=max(w,h)<=8192 and min(w,h)>1 and n*w*h<=360_000_000 and 0<hf<=720
            and np.isfinite([f,k1,k2,hf]).all() and f>0 and max(abs(k1),abs(k2))<=10):
        raise ValueError('不支持的原生画布')
    from .sky_engine.star_verification import size
    expected=size((None,None,*meta['geometry']))[:2]
    if tuple(meta['native'])!=expected or min(expected)<2 or max(expected)>500_000:
        raise ValueError('成片尺寸与解算不一致')
    return meta

def rebind_sources(data, before, after, preview):
    """Rebind only verified moves. Keep the encoded solve and framing byte-for-byte."""
    from .desktop_framing import unpack
    raw, frame = unpack(data)
    meta = head(raw)
    if (meta["sources"] != before or len(before) != len(after)
            or len({Path(row[0]) for row in after}) != len(after)
            or (frame is None and digest(preview) != meta["preview"])):
        raise ValueError("原生配方与保存的原片或预览不符。")
    for old, new in zip(before, after):
        if old[1:] != new[1:] or (old != new and signature(new[0]) != new):
            raise ValueError("重新关联的原片签名已变化。")
    header = json.dumps(dict(meta, sources=after), separators=(",", ":"),
                        ensure_ascii=True, allow_nan=False).encode()
    updated = MAGIC + header + data[raw.index(b'\n'):]
    rebound, _ = unpack(updated)
    # A folder may be restored in stages. Never accept a changed online input.
    if all(Path(row[0]).is_file() for row in after):
        load(rebound, [row[0] for row in after])
    elif digest(base64.b64decode(rebound.split(b'\n')[1], validate=True)) != meta["model"]:
        raise ValueError("原生解算摘要不一致")
    return updated


def parts(data):
    m=head(data)
    _,_,_,mode,w,h,hf=m['geometry']
    kind={'stereo':4,'unrolled':5,'equi':2}[mode]
    line=f'p f{kind} w{w} h{h} v{hf}'.encode('ascii')
    return line,(0,w,0,h),np.array([[0.,0.],[w-1.,h-1.]]),[(w,h)]*len(m['sources']),False

def grid(data,size):
    m=head(data)
    f,_,_,mode,w,h,hf=m['geometry']
    from .sky_engine.period16 import mercator_scale
    step=w/size[0] if mode=='stereo' else 1/mercator_scale(f,w,h,hf,*size)
    return step,(np.array([w,h])-1-(np.asarray(size)-1)*step)/2

@lru_cache(1)
def _decode(data):
    m=head(data)
    from .sky_engine.guards7 import validate_solution
    from .sky_engine.order18 import for_render
    from .sky_engine.star_verification import checked
    from .sky_engine.local19 import readfield
    f,k1,k2,mode,w,h,hf=m['geometry']
    paths=tuple(Path(row[0]) for row in m['sources'])
    n=len(paths)
    raw=base64.b64decode(data[data.find(b'\n')+1:-1],validate=True)
    if digest(raw)!=m['model']:raise ValueError('原生解算摘要不一致')
    dims=dict(mc=((h,w),'i4'),R=((n,3,3),'f8'),masks=((n,h,(w+7)//8),'u1'),
              seg=((n,320,320),'f4'),sky=((n,3,3),'f8'),ground=((n,3,3),'f8'),
              field19=((n,6,7,2),None))
    vals={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.infolist())>len(dims):raise ValueError('无效的原生数据')
        for info in z.infolist():
            name=info.filename[:-4]
            if name not in dims or name in vals or not info.filename.endswith('.npy'):raise ValueError('未知的原生图层')
            shape,fmt=dims[name]
            if info.file_size>math.prod(shape)*8+512:raise ValueError('数组越界')
            buf=io.BytesIO(z.read(info))
            if np.lib.format.read_magic(buf)!=(1,0):raise ValueError('未知数组版本')
            found,order,dt=np.lib.format.read_array_header_1_0(buf)
            if found!=shape or (dt!=np.dtype(fmt) if fmt else dt not in (np.dtype('f4'),np.dtype('f8'))):
                raise ValueError('图层尺寸或格式不匹配')
            a=np.frombuffer(buf.getbuffer()[buf.tell():],dt).reshape(shape,order='F' if order else 'C')
            if dt.kind=='f' and not np.isfinite(a).all():raise ValueError('无效的投影数据')
            vals[name]=a
    for r in ('R','sky','ground'):
        if r in vals:validate_solution(n,vals[r],f,k1,k2)
    zones=tuple(vals[t] for t in ('seg','sky','ground')) if 'seg' in vals else None
    mc=vals['mc']
    if mc.min()<-1 or not 0<=mc.max()<n:raise ValueError('接缝引用无效的图层')
    b=dict(args=[list(paths),vals['R'],*m['geometry']],identity={'sources':m['sources']},mc=mc,
           masks=np.unpackbits(vals['masks'],axis=-1,count=w).view(bool),zones=zones,verified22=m['verified22'])
    if 'field19'in vals:b['field19']=readfield(vals,n)
    if m['order'] is not None:b['solver_order']=m['order']
    if not b['verified22']:raise ValueError('缺少星点核验')
    checked(for_render(b))
    return b

def load(data,paths,pixels=None):
    try:
        m=head(data)
        if list(map(signature,paths))!=m['sources'] or (pixels is not None and digest(pixels)!=m['preview']):
            raise ValueError('配方与原片顺序、签名或预览不符')
        return _decode(data)
    except (KeyError,IndexError,TypeError,ValueError,OverflowError,zipfile.BadZipFile,EOFError) as e:
        raise ValueError('无法校验原生拼接配方，需核对原片与工程。') from e

def run_preview(worker):
    if worker.projection not in ('mercator','surround','equirectangular') or worker.rotation or worker.replay_geometry is not None:
        return False
    if worker.alignment:return False
    from .sky_engine.job13 import read_inputs
    from . import desktop_stitch as st
    from .preview_seams import PreviewSeams
    from .panorama_encoding import _profile
    import tifffile
    try:
        request=read_inputs(worker.paths,worker.projection)
        with tifffile.TiffFile(worker.paths[0]) as t:icc,name=_profile(t.pages[0])
        for p in worker.paths:
            with tifffile.TiffFile(p) as t:
                if not t.pages[0].tags.get(34675) or _profile(t.pages[0])[0]!=icc:return False
    except (KeyError,ValueError,TypeError,OverflowError):return False
    worker.progress.emit('提取匹配缩略图特征')
    with ExitStack() as stack:
        from . import performance, storage
        # Two RGBA frames + 16-bit TIFF, encoded model, optional feature bank and logs.
        # The 1600 px layout may extend vertically in Mercator (up to 2:1).
        budget = 16 * 2048 * 4096 + 96_000_000 + 36_000_000 + 8 * storage.MIB
        work = storage.project_preview_workspace(stack, worker.project_path, budget)
        limit = performance.workers(limit=12)
        (work/'request.json').write_text(json.dumps(request),'utf8')
        log=work/'run.log'
        job=stack.enter_context(st._WindowsJob()) if os.name=='nt' else None
        shown=set()
        def paint():
            for key,label in [('early','优化相机姿态'),('fused','核对融合输出')]:
                if key not in shown and (work/(key+'.bin')).is_file():
                    shown.add(key)
                    worker.composition_frame.emit(read_image(work/(key+'.bin')))
                    worker.progress.emit(label)
        with log.open('wb') as out:
            task=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u',str(Path(__file__).with_name('sky_engine')/'solve29.py')],cwd=work,
                 env=dict(os.environ, MC_PREVIEW_WORKERS=str(limit)),
                 stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),start_new_session=os.name!='nt')
            try:
                if job:job.assign(task)
                while task.poll() is None:
                    if worker.cancelled.wait(.018):raise InterruptedError('已停止拼接')
                    paint()
            finally:
                if task.poll() is None:st._stop(task,job)
        if task.returncode:
            import logging
            logging.getLogger(__name__).error('原生求解异常 %s',log.read_text('utf8',errors='replace')[-1800:])
            reason=work/'reason.txt'
            raise ValueError(reason.read_text('utf8') if reason.is_file() else '原生求解进程未完成')
        paint()
        worker.preview_tiff=(work/'preview.tif').read_bytes()
        data=(work/'geometry.mcs').read_bytes()
        model=load(data,worker.paths,worker.preview_tiff)
        worker.image=read_image(work/'fused.bin')
        worker.native_size=tuple(head(data)['native'])
        worker.composition=data
        worker.preview_seams=PreviewSeams(worker.paths)
        worker.preview_seams.owners=model['mc']
        worker.preview_seams.bind(data)
        worker.chosen=worker.projection
        worker.reused_alignment=False
        worker.source_profile_name=name
        worker.progress.emit('生成色彩管理预览')
    return True


class Renderer:
    composite_window=None
    base_tiles=None
    base_signature=None
    def __init__(self,data,size,paths,owners=None):
        self.model=load(data,paths)
        if owners is not None and not np.array_equal(self.model['mc'],owners):
            raise ValueError('工程接缝与相机解不符')
        from .sky_engine.detail10 import Detail
        from .sky_engine.job13 import install_reader
        from .sky_engine import read6
        install_reader(read6)
        self.size=tuple(size)
        self.composition=data
        self.paths=tuple(paths)
        self.inner=Detail(self.model,self.size,self.paths)
        self.inner.native16=True
        self.signatures=self.inner.signatures
        self.last=None
    def _check_sources(self,cancelled):return self.inner._check_sources(cancelled)
    def _read_plan(self,folder,cancelled,budget):
        # The framed viewport requests only the ICC profile and seam identity.
        self._check_sources(cancelled)
        self.ownership=digest(self.model["mc"].tobytes())
        return (self.inner.profile,)
    def _crop_box(self,*args):return self.inner._crop_box(*args)
    def render(self,folder,box,cancelled,budget=None,*,observe=None,include_margin=False):
        from .sky_engine.output22 import display
        if not (0<=box[0]<box[2]<=self.size[0] and 0<=box[1]<box[3]<=self.size[1]):raise ValueError('高清视区越界')
        self.inner._check_sources(cancelled)
        observe=observe or (lambda *_:None)
        if self.last is not None and box==self.last[0]:
            observe('view_cache',True)
            return self.last if include_margin else self.last[1].copy()
        context=(self.base_signature,tuple(map(tuple,self.signatures)),self.size,digest(self.composition))
        raw=self.base_tiles.get(context,box) if self.base_tiles else None
        if raw is None:
            raw=self.inner.render(folder,box,cancelled,budget,observe=observe,include_margin=False)
            if self.base_tiles:self.base_tiles.put(context,box,raw)
        if self.composite_window:
            pixels=self.composite_window(raw,box,self.inner.profile,cancelled)
        else:
            pixels=display(raw,self.inner.profile)
        self.inner._check_sources(cancelled)
        if cancelled():raise InterruptedError()
        self.last=box,pixels
        return self.last if include_margin else pixels.copy()



class Mapping:
    def __init__(self, model):
        import tifffile
        from .sky_engine.roi13 import Mapper
        from .sky_engine.period16 import pixels
        self.model=model
        ps,R,f,k1,k2,mode,w,h,hf=model['args']
        stereo=mode=='stereo'
        scale=w/(2*math.tan(math.radians(hf)/4)) if stereo else pixels(w,hf)/(2*math.pi)
        self.chart=dict(kind=4 if stereo else (2 if mode=='equi' else 5),scale=scale,center=[(w-1)/2,(h-1)/2],size=[w,h])
        self.shapes=[];self.raw_shapes=[]
        for p in ps:
            with tifffile.TiffFile(p) as tf:
                self.raw_shapes.append(tf.pages[0].shape[:2][::-1])
                self.shapes.append(np.empty(tuple(a//5 for a in tf.pages[0].shape[:2]),np.uint8))
        self.mapper=Mapper(self.shapes,R,(f,k1,k2),mode,(w,h),hf,model['zones'])
    def transform(self,unused,points):
        from .stitch_meteor import chart_pixels
        from .sky_engine.period16 import pixels as period_px
        # Invert the monotone lens and refine against the actual zoned inverse map.
        points=np.array(points)
        out=np.full((len(points),2),np.nan)
        ps,R,f,k1,k2,mode,w,h,hf=self.model['args']
        for i in np.unique(points[:,0]).astype(int):
            use=points[:,0]==i
            xy=(points[use,1:]-2)/5
            shape=np.array(self.shapes[i].shape[::-1])
            if self.model.get('field19') is not None:
                from .sky_engine.local19 import basis
                xy=(points[use,1:]+.5)*shape/self.raw_shapes[i]-.5
                xy+=basis(xy,shape,6,7)@self.model['field19'][i].reshape(-1,2)
            distorted=(xy-(shape-1)/2)/f
            r=np.linalg.norm(distorted,axis=1)
            u=r.copy()
            for _ in range(12):u-=(u*(1+k1*u*u+k2*u**4)-r)/np.maximum(.01,1+3*k1*u*u+5*k2*u**4)
            rays=np.c_[distorted*(u/np.maximum(1.e-12,r))[:,None],np.ones(len(u))]@R[i].T
            proj=chart_pixels(rays/np.linalg.norm(rays,axis=1)[:,None],self.chart)
            if mode=='unrolled':
                lon=np.arctan2(R[i,0,2],R[i,2,2])
                proj[:,0]+=period_px(w,hf)*np.round((lon*self.chart['scale']+self.chart['center'][0]-proj[:,0])/period_px(w,hf))
            if len(xy)>1:
                alpha,grid=self.mapper.project(i,0,0,w,h)
                def back(at):
                    near=np.clip(np.nan_to_num(at,nan=0),[0,0],[w-1.0001,h-1.0001])
                    x,y=near.astype(int).T
                    dx,dy=(near-near.astype(int)).T[:,:,None]
                    return (grid[y,x]*(1-dx)+grid[y,x+1]*dx)*(1-dy)+(grid[y+1,x]*(1-dx)+grid[y+1,x+1]*dx)*dy
                for _ in range(5):
                    q=back(proj)
                    mat=np.stack([back(proj+[.2,0])-q,back(proj+[0,.2])-q],axis=-1)*5
                    good=np.abs(np.linalg.det(mat))>1e-5
                    proj[good]+=np.clip(np.linalg.solve(mat[good],(xy-q)[good,:,None])[:,:,0],-4,4)
                proj[np.linalg.norm(back(proj)-xy,axis=1)>.025]=np.nan
            out[use]=proj
        return out


def mapping(pto,paths,standard):
    from .desktop_framing import unpack
    raw,_=unpack(pto.read_bytes())
    return Mapping(load(raw,paths)) if native(raw) else standard


def render_file(data,paths,size,folder,progress,cancelled):
    original=load(data,paths)
    from .sky_engine.order18 import for_render
    from .sky_engine.job13 import install_reader
    from .sky_engine.output22 import plans
    from .export_progress import stage
    from .sky_engine import read6; from .sky_engine import render10
    install_reader(read6)
    model=for_render(original)
    target=folder/'scene16.tif'
    def validate():
        if list(map(signature,paths))!=head(data)['sources']:
            raise ValueError("导出期间原片发生变化")
    def report(text,percent):
        stage(progress,1+round(percent*.82),text)
    render10.export('scene','render',model['args'],model['zones'],model['mc'],model['masks'],
                    cancel=cancelled,progress=report,validate=validate,div=1,destination=target,
                    field=model.get('field19'),plans=plans(model,*size),workspace=folder,dimensions=size)
    return target
