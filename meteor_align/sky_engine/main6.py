from pathlib import Path
import sys,os,time,json
from .parallel import bounded
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']=str(bounded(2))
import cv2,numpy as np
cv2.setNumThreads(bounded(3))
cv2.setRNGSeed(16)
clock=time.perf_counter
from . import read6 as read13; from . import preview_renderer

preview_renderer.image=read13.read
from . import cpfast as cp
cp._read_gray=read13.gray
focal=None
from . import cpfast as cp; from . import parallel_pair_selection; from . import rayba
from PIL import Image
from concurrent.futures import ProcessPoolExecutor



P2=os.getenv("P2")=="1"
if P2:from . import feature_matching

P3=os.getenv('P3')=='1'
if P3:from . import spherical_matching; from . import overlap_validation
def ray(mat,xy,spec,size):
 p=(np.array(xy)-(np.array(size)-1)*.5)/spec['f']
 norm=np.linalg.norm(p,axis=1)
 u=norm.copy()
 for _ in range(12):
    r=u*u;den=1+3*spec['k1']*r+5*spec['k2']*r*r
    assert np.all(den>0)
    u-=(u*(1+spec['k1']*r+spec['k2']*r*r)-norm)/den
 a=np.c_[p*(u/np.maximum(norm,1e-12))[:,None],np.ones(len(u))]
 return (a/np.linalg.norm(a,axis=1,keepdims=True))@mat.T

def classic_edges(sizes,pairs,s):
 edges=[]
 R=s['R']
 for i,j,x,y in pairs:
    err=np.linalg.norm(ray(R[i],x,s,sizes[i])-ray(R[j],y,s,sizes[j]),axis=1)*focal
    if (err<2.5).sum()>=8 and (err<2.5).mean()>=.35:edges.append((i,j))
 return edges
def accepted(sizes,pairs,s):
 from .camera_solver import accepted as native
 edges=native(sizes,pairs,s,focal)
 if edges is None:return classic_edges(sizes,pairs,s)
 if os.getenv('CHECK5'):assert edges==classic_edges(sizes,pairs,s)
 return edges
def audit(sizes,pairs,s):
 edges=accepted(sizes,pairs,s)
 seen={0}
 for _ in sizes:
    for i,j in edges:
        if i in seen or j in seen:seen.update((i,j))
 return set(range(len(sizes)))-seen,len(edges)
# Standalone experiment. Keep OpenCV's four-tree and 48-check search.
def graph(sizes,pairs,s):
    sizes=np.array(sizes,dtype=float)
    ia,ib,a,b=zip(*pairs)
    ix=np.array([len(q) for q in a])
    def unit(ids,pts):
        frames=np.repeat(ids,ix)
        d=(np.concatenate(pts)-(sizes[frames]-1)*0.5)/s['f']
        radius=np.linalg.norm(d,axis=1)
        u=radius.copy()
        for _ in range(12):
            r=u*u;den=1+3*s['k1']*r+5*s['k2']*r*r
            if not np.all(den>0):return None
            u-=(u*(1+s['k1']*r+s['k2']*r*r)-radius)/den
        vec=np.c_[d*(u/np.maximum(radius,1e-12))[:,None],np.ones(len(u))]
        return np.einsum('ijk,ik->ij',s['R'][frames],vec/np.linalg.norm(vec,axis=1,keepdims=True))
    left,right=unit(ia,a),unit(ib,b)
    if left is None or right is None:return True,0
    count=np.add.reduceat((np.linalg.norm(left-right,axis=1)*focal<2.5).astype(int),np.cumsum(ix)-ix)
    edges=[(i,j) for i,j,m,n in zip(ia,ib,count,ix) if m>=8 and m>=0.35*n]
    components=parallel_pair_selection._Components(len(sizes))
    return sum(components.join(i,j) for i,j in edges)!=len(sizes)-1,len(edges)

def raw_neighbors(descriptors,index):
    ids,d2=index.knnSearch(descriptors,2,params=dict(checks=48))
    distances=np.sqrt(d2).astype(np.float64)
    ok=distances[:,1]>1e-9
    best=np.where(ok,ids[:,0],-1).astype(np.intp)
    ratio=np.divide(distances[:,0],distances[:,1],out=np.full(len(ids),np.inf),where=ok)
    return best,ratio

def raw_prepare(frames):
    cv2.setNumThreads(1);cv2.setRNGSeed(16)
    cp._imgs=frames
    for frame in frames:
        if len(frame.descriptors)>=2:
            if frame.sift_index is not None:continue
            if getattr(frame,'tree_path',None):
                frame.sift_index=cv2.flann_Index()
                if not frame.sift_index.load(frame.descriptors,frame.tree_path):raise RuntimeError('invalid index')
            else:frame.sift_index=cv2.flann_Index(frame.descriptors,dict(algorithm=1,trees=4))
    from . import sift_search
    cp._sift_neighbors=sift_search.raw_neighbors
    sift_search.install(bool(os.getenv('VERIFY')))
    if os.getenv('THREADS'):
        from threading import Lock
        locks={id(a.sift_index):Lock() for a in frames}
        def exclusive(d,index):
            with locks[id(index)]:return raw_neighbors(d,index)
        cp._sift_neighbors=exclusive

def init(frames):
    from . import fastcp
    cp._prepare=raw_prepare
    fastcp.prepare(frames)

import pickle
from multiprocessing import shared_memory
_shared=None
def attach(job):
    global _shared
    name,item=job
    if _shared is None:
        _shared=shared_memory.SharedMemory(name=name)
        frames=pickle.loads(_shared.buf)
        for f in frames:
            offset,shape,dtype=f.descriptors
            f.descriptors=np.ndarray(shape,dtype=dtype,buffer=_shared.buf,offset=offset)
        init(frames)
    from . import fastcp
    if item is None:return os.getpid()
    from . import sift_search
    sift_search.stats[:]=[0,0,0]
    i,j,fo,promising=item
    cp._imgs[i].idx=i;cp._imgs[j].idx=j
    cp._imgs[i].eligible={(i,j):True} if promising else {}
    points,counts,evidence,hit=overlap_validation.joint(i,j,fo,promising)
    return points,counts+sift_search.stats,evidence,hit
def share(frames):
    import copy
    items=[copy.copy(f) for f in frames]
    pos=0
    for f in items:
        a=f.descriptors
        f.descriptors=(pos,a.shape,a.dtype)
        pos+=a.nbytes
    # reserve for metadata before the large contiguous descriptor buffers
    start=((len(pickle.dumps(items,protocol=5))+65536)//4096+1)*4096
    mem=shared_memory.SharedMemory(create=True,size=start+pos)
    try:
        for f,src in zip(items,frames):
            off,shape,dtype=f.descriptors
            f.descriptors=(start+off,shape,dtype)
            np.ndarray(shape,dtype,buffer=mem.buf,offset=start+off)[:]=src.descriptors
        blob=pickle.dumps(items,protocol=5)
        assert len(blob)<start
        mem.buf[:len(blob)]=blob
        return mem
    except:
        mem.close();mem.unlink();raise

def run(k,request,on_preview=None,*,inputs,completed):
 global focal
 focal=request['focal']
 from .frame13 import layout
 tag=os.getenv("TRIAL","run")
 ps=list(inputs)
 smallmode=len(ps)<=8 and not os.getenv("NOSMALL")
 fast=not os.getenv("CLASSIC")
 if fast:from . import fastcp
 read13.capture=not smallmode
 read13.store.clear();read13.tiles.clear();read13.metrics.clear()
 projection=request['projection']
 meta={'auto_orientation':True,'initial_mm':request['mm']};cv2.setRNGSeed(16)
 start=clock()
 aux=dict(rows=[],reused=0)
 mem=None
 workers_pool=None
 sizes=[tuple(i//5 for i in Image.open(x).size) for x in ps]
 from .parallel import preview_pool
 from . import lens_refinement as rough; from . import guarded_ba as accelerated; from . import lens_model
 from .compare import fit, ray_projection, mapview
 pool0=preview_pool(max_workers=3)
 workers=[];segjob=None;zone_job=None
 early={};future=None
 # Scoped RGB cache is shared only between native ORB extraction and the two paints.
 sources={} if sum(w*ht*3 for w,ht in sizes)<=144_000_000 and len(ps)>8 else None
 def accept(pixels,stage):
    if on_preview is not None:on_preview(pixels,stage)
    return clock()-start
 nums=np.zeros(3,dtype=np.int64)
 def frame19(*args):
    rot,frame=layout(*args)
    mode,w,h,hf=frame['view']
    if 'field19' in meta and mode=='unrolled' and max(w,h)<480:
        # Increase only the preview sample density. Keep physical field and centre.
        mul=min(10,int(np.ceil(640/max(w,h))))
        frame=dict(frame,view=[mode,w*mul,h*mul,hf],period=frame['period']*mul)
    return rot,frame
 def draw(s,sky,ground,masks,ratio):
    R=s['R']
    rot,frame=frame19(sizes,R,s['f'],s['k1'],s['k2'],projection)
    view=list(frame['view']);view[1]//=ratio;view[2]//=ratio
    h=view[2]*ratio
    if ratio==1:
        meta['frame']=frame
        meta['rotation']=rot.tolist()
    else:early['view']=frame['view']
    from . import preview_renderer
    zones=(masks,rot@sky,rot@ground) if len(ps)>8 else None
    camera=rot@R
    if ratio==1 and zones is not None and 'check' in meta.get('bridge16',{}):
        from .separate16 import align
        from .weak16 import check_ground
        camera,zones=align(ps,sizes,camera,view,s,zones,pairs,meta['bridge16'])
        check_ground(meta['bridge16'],camera,s,sizes)
    result=preview_renderer.preview(ps,camera,s['f'],s['k1'],s['k2'],*view,zones=zones,record=(ratio==1),sources=sources)
    if ratio==1:
        result,records=result;early['layers']=records[:h]
        early['current']=([ps,camera,s['f'],s['k1'],s['k2'],*view],zones)
    result=result[:h//ratio]
    return result
 def segment():
    t1=clock()
    from meteor_align import sky_segment
    ms=read13.infer(ps)
    meta.update(seg_start=t1-start,seg=clock()-t1,gpu=sky_segment._gpu_session is not None)
    return ms
 from .compare import project
 grid = [
     np.stack(np.meshgrid(
         np.linspace(0, w - 1, 21), np.linspace(0, ht - 1, 15)
     ), axis=-1).reshape(-1, 2)
     for w, ht in sizes
 ]
 identity = np.eye(3)
 centered=(np.array(grid)-(np.array(sizes)[:,None]-1)*.5).reshape(-1,2)
 def projected(R, f, k1, k2, layers=(), ratio=1):
     spec = dict(f=f, k1=k1, k2=k2)
     rays = ray(identity,centered,spec,(1,1)).reshape(len(sizes),-1,3)
     rot,frame=frame19(sizes,R,f,k1,k2,projection)
     mode,width,height,fov=frame['view']
     worlds = np.einsum("lnij,npj->lnpi", rot @ np.stack((R, *layers)), rays)
     w, ht = width // ratio, height // ratio
     xy = project(worlds, 'merc' if mode=='unrolled' else mode, w, ht, fov)
     return (xy + .5) * np.array([width / w, height / ht]) - .5, np.array([width,height])

 def displacement(a, b):
     a,sz=a
     b,sz2=b
     if not np.array_equal(sz,sz2):return np.inf,np.inf
     def visible(xy):return ((xy>=-.5)&(xy<sz-.5)).all(axis=-1)
     used=visible(a)|visible(b)
     limits = []
     for left, right, keep in zip(a, b, used):
         if keep.any():
             delta = np.linalg.norm(left[keep] - right[keep], axis=-1)
             if not np.isfinite(delta).all():
                 return np.inf, np.inf
             limits.append((np.percentile(delta, 95), delta.max()))
     return np.max(limits, axis=0) if limits else (np.inf, np.inf)

 def preview_gate(before_R, before_lens, after_R, after_lens):
     def positions(R, lens):
         return projected(R, focal * np.exp(lens[0]), lens[1], lens[2])

     p95, peak = displacement(
         positions(before_R, before_lens), positions(after_R, after_lens)
     )
     meta.setdefault("gate",[]).append([float(p95),float(peak)])
     return p95 <= 0.35 and peak <= 0.90


 def spatial(x, size):
     points = np.unique(np.rint(x), axis=0)
     if len(points) < 12:
         return False
     lo, hi = np.percentile(points / np.asarray(size), [10, 90], axis=0)
     cells = np.unique(np.floor(4 * (points + 0.5) / size), axis=0)
     return len(cells) >= 3 and np.linalg.norm(hi - lo) >= 0.12

 def usable_pair(p):
     i, j, x, y = p
     return len(x) >= 20 and spatial(x, sizes[i]) and spatial(y, sizes[j])

 def spanning(pairs):
     components = parallel_pair_selection._Components(len(ps))
     return [p for p in pairs if components.join(*p[:2])]

 def split_layout(sift):
     trusted = [
         p for p in sift if p[:2] in layout_priority and usable_pair(p)
     ]
     need = len(ps) - 1
     tree = spanning(trusted)
     if len(tree) != need:
         return None
     used = {p[:2] for p in tree}
     reserve = spanning(p for p in layout_orb if p[:2] not in used)
     if len(reserve) != need:
         return None
     reserved = {p[:2] for p in reserve}
     fit_pairs = [p for p in trusted if p[:2] not in reserved]
     fit_keys = {p[:2] for p in fit_pairs}
     check_pairs = [p for p in layout_orb if p[:2] not in fit_keys]
     return sorted(fit_pairs, key=lambda p: p[:2]), check_pairs


 def assess(pairs0):
    if len(ps)<=8:return
    subset=split_layout(pairs0)
    meta.update(independent_support=bool(subset),orb_spatial=len(layout_orb),
                matched_spatial=sum(1 for x in pairs0 if x[:2] in layout_priority and usable_pair(x)))
 layout_priority=set();layout_orb=[]
 def propose(pairs0):
    t0=clock()
    try:
        seed=rough.solve(sizes,focal,pairs0)
        if seed is None:return
        R,f,a,c,stats=seed
        weak,edges=audit(sizes,pairs0,dict(R=R,f=f,k1=a,k2=c))
        if weak or stats['lens_at_bound']:return
        early['seed']=seed
        assess(pairs0)
        meta.update(rough_start=t0-start,rough_solve=clock()-t0,early_pairs=len(pairs0),early_edges=edges)

        if os.getenv('PILOT'):
            sol=accelerated.solve(sizes,focal,pairs0,seed)
            R,f,a,c,stats=sol
            if stats['lens_at_bound'] or not stats['optimizer_success'] or not stats['inliers_stable']:return
            pilot=dict(R=R,f=f,k1=a,k2=c)
            if graph(sizes,pairs0,pilot)[0]:return
            from .saferefine import refine
            ms=segjob.result()
            aa,bb,_=refine(sizes,focal,pairs0,R.copy(),f,a,c,ms)
            pixels=draw(pilot,aa,bb,ms,2)
            early['pilot']=pixels
            meta.update(pilot=clock()-start)
            early['pilot_xy']=projected(R,f,a,c,(aa,bb),ratio=2)
    except (ValueError,RuntimeError,np.linalg.LinAlgError,AssertionError) as exc:
        meta['early_error']=str(exc)
 def publish(seed,pairs):
    R,f,a,c,iteration=seed
    weak,edges=graph(sizes,pairs,dict(R=R,f=f,k1=a,k2=c))
    if weak:return
    meta.update(preview_iteration=iteration,preview_start=clock()-start)
    from .saferefine import refine
    t1=clock();ms=segjob.result()
    aa,bb,_=refine(sizes,focal,pairs,R.copy(),f,a,c,ms)
    try:candidate=draw(dict(R=R,f=f,k1=a,k2=c),aa,bb,ms,2)
    except ValueError as err:
        meta['initial_frame_skipped']=str(err);return
    if not early.get('reject'):
        early['pixels']=candidate
        meta.update(first=accept(candidate,'layout'),rough_render=clock()-t1)
 def exact(pairs):
    if future is not None:future.result()
    initial=None if 'bridge16' in meta else early.get('seed')
    meta['coreSeed']=initial is not None
    if initial is None:
        initial=rough.solve(sizes,focal,pairs)
    try:
        callback=None
        if len(ps)>8 and not os.environ.get('RAW_FIRST'):
            callback=lambda snap:workers.append(pool0.submit(publish,snap,list(pairs)))
        x=accelerated.solve(sizes,focal,pairs,initial,callback,preview_gate if callback else None)
        R,f,a,c,stats=x
        if stats['optimizer_success'] and stats['inliers_stable'] and not stats['lens_at_bound'] and not audit(sizes,pairs,dict(R=R,f=f,k1=a,k2=c))[0]:
            return x
    except (ValueError,RuntimeError,np.linalg.LinAlgError,AssertionError) as exc:
        if os.environ.get('MC_BA_V10')=='check':raise
        meta['accelerated_error']=str(exc)
    meta['reference_fallback']=True
    return rayba.solve(sizes,focal,pairs)
 def submit(pool,jobs,fo,promising):
    args=[(mem.name,(i,j,fo,(i,j) in promising)) for i,j in jobs]
    return pool.map(attach,args,chunksize=2)
 ahead=None
 def collect(pool,jobs,fo,trigger=None):
    from itertools import chain
    nonlocal future,segjob,ahead
    out=[]
    if ahead is not None:
        first,count=ahead;ahead=None
        todo=jobs[count:]
        lead=submit(pool,todo[:60],fo,set())
        def schedule():
            yield from first
            yield from lead
            rest=todo[60:]
            held=out[len(aux['core']):]
            # Wait only for the shared camera seed. Keep independent held edges for recovery.
            aux['holdout']=held
            if len(rest)>24:
                yield from submit(pool,rest[:24],fo,set())
                rest=rest[24:]
            future.result()
            seed=early.get('seed')
            poses=[]
            protect=[p[:2] for p,h,c in aux['rows']]+[p[:2] for p in out if len(p[2])>=20]
            skip=overlap_validation.exclusions(rest,sizes,seed,poses,protect)
            meta.update(deferred=sorted(skip),standby=[],tail=len(rest),scoutSeconds=0.)
            ratios=overlap_validation.overlap(rest,sizes,seed,poses) if seed is not None else {}
            order=sorted((e for e in rest if e not in skip),key=lambda e:not (0<ratios.get(e,0)<=.25))
            yield from submit(pool,order,fo,set())
        results=schedule()
    else:results=submit(pool,jobs,fo,set())
    for i,(data,counts,evidence,hit) in enumerate(results,1):
        aux['reused']+=int(hit)
        if evidence is not None:
            aux['rows'].append(evidence)
            e=evidence[0]
            meta['independent_edges'].append([*e[:2],len(e[2])])
            if usable_pair(e):
                layout_priority.add(e[:2]);layout_orb.append(e)
        nums[:]+=counts[:3]
        if len(counts)>3:meta["probes"]=(np.array(meta.get("probes",[0,0,0]))+counts[3:]).tolist()
        if i==1:meta.setdefault('first_result',clock()-start)
        if len(ps)>8 and i==1 and segjob is None and not os.environ.get("RAW_FIRST"):segjob=pool0.submit(segment)
        if data is not None:out.append(data)

        if trigger and i==trigger and future is None:
            aux['core']=sorted(out,key=lambda x:x[:2])
            meta['firstAux']=overlap_validation.overview(aux['rows'],len(ps))
            future=pool0.submit(propose,aux['core'])
    return out
 def rescue(indices,jobs):
    # Only rank still-unchecked edges incident to a weak camera. Never inject control points.
    seed=early.get('seed')
    if seed is None or seed[4]['lens_at_bound'] or not indices or not jobs:return []
    t0=clock()
    try:
        info={}
        poses=overlap_validation.zone_init(sizes,focal,seed,aux['core'],aux['holdout'],segjob.result(),info)
        meta['zoneInit']=info
        eligible=set(jobs)
        rest=[e for e in aux['reserve'] if e in eligible]
        ranked=overlap_validation.proposals(aux['frames'],focal,rest,sizes,seed,poses,set(),meta) if rest else []
        meta.setdefault('scouts',[]).append(dict(weak=sorted(indices),tested=len(rest),approved=ranked))
        return ranked
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
        meta['probeError']=str(error)
        return []
    finally:
        meta['scoutSeconds']+=clock()-t0
 def batch(frames,fo):
    nonlocal mem,workers_pool,ahead,segjob
    n=len(frames);t=clock()
    if n<=8:raise RuntimeError('small needs standalone fallback')
    else:
        if os.getenv("IPC"):
            count=int(os.getenv("IPC"))
            if workers_pool is None:workers_pool=ProcessPoolExecutor(max_workers=count)
            meta['packedStart']=clock()-start
            def sign(frame):frame.signature4=spherical_matching.prepare(frame,fo)[1]
            with preview_pool(3) as prep:list(prep.map(sign,frames))
            mem=share(frames)
            startup=[workers_pool.submit(attach,(mem.name,None)) for _ in range(count)]
        meta['votingStart']=clock()-start
        ordered,other=parallel_pair_selection.select(frames,fo)
        meta['precise_start']=clock()-start
        ahead=(submit(workers_pool,ordered,fo,set(ordered)),len(ordered))
        segjob=pool0.submit(segment)
        allpairs=ordered+other
        # Keep both visual evidence and long-baseline constraints, with rotating partners.
        tiers={}
        for i,j in allpairs:
           gap=min(4,(j-i)*5//n)
           tiers.setdefault(gap,[]).append((i,j))
        selected=set(ordered)
        for g,items in tiers.items():
           selected.update(items[:min(len(items),max(1,round(len(items)*.33)))])
           cnt=np.zeros(n,int)
           for i,j in items:
               if (i,j) in selected:cnt[[i,j]]+=1
           for i,j in items:
               if (i,j) not in selected and (cnt[i]<2 or cnt[j]<2):
                   cnt[[i,j]]+=1;selected.add((i,j))
        jobs=list(ordered)+sorted(selected.difference(ordered))
    aux['frames']=frames
    aux['reserve']=[ij for ij in other if ij not in selected]
    meta['independent_edges']=[]
    meta.update(features=t-start,pre=clock()-t,cached_rgb=sum(i.nbytes for i in sources.values()) if sources else 0)
    for a in frames:a.sift_index=None
    pairs=[];checked=set();rounds=[]
    if workers_pool:
        meta.update(ipc_bytes=mem.size)
        executor=workers_pool
    elif os.getenv('THREADS'):
        init(frames)
        executor=preview_pool(max_workers=int(os.getenv('THREADS')))
    else:executor=ProcessPoolExecutor(max_workers=bounded(9),initializer=init,initargs=(frames,))
    workers_pool=executor
    from contextlib import nullcontext
    with nullcontext(executor) as pool:
        while True:
            t=clock()
            checked.update(jobs)
            pairs.extend(collect(pool,jobs,fo,len(ordered) if n>8 and not rounds else None))
            if not rounds:
                checked.difference_update(map(tuple,meta.get('deferred',[])))

            pairs.sort(key=lambda x:x[:2])
            m=clock()-t;t=clock()
            if n>8 and not rounds:
                degree=np.bincount([index for pair in pairs for index in pair[:2]],minlength=n)
                thin=set(np.flatnonzero(degree<4))
                extra=[(i,j) for i in range(n) for j in range(i+1,n) if (i,j) not in checked and (i in thin or j in thin)]
                if extra:
                    priority=set(rescue(thin,extra))
                    extra.sort(key=lambda e:e not in priority)
                    meta['thin_promoted']=[e for e in extra if e in priority]
                    checked.update(extra)
                    pairs.extend(collect(pool,extra,fo))
                    pairs.sort(key=lambda x:x[:2])
                meta.update(extra=len(extra),thin=sorted(thin))
                m+=clock()-t;t=clock()
            verify_bridge=None
            if len(checked)==n*(n-1)//2 and len(spanning(pairs))<n-1:
                from .rescue16 import bridge
                extra,verify_bridge=bridge(ps,sizes,focal,pairs,meta)
                pairs=sorted(pairs+extra,key=lambda z:z[:2])
            elif not rounds and len(spanning(pairs))==n-1:
                from .weak16 import split_weak
                pairs,verify_bridge=split_weak(ps,sizes,focal,pairs,meta)
            try:
                R,f,k1,k2,stats=exact(pairs)
                if not (stats['optimizer_success'] and stats['inliers_stable'] and not stats['lens_at_bound']):raise RuntimeError('unstable solve')
                result=dict(R=R,f=f,k1=k1,k2=k2,stats=stats)
                if verify_bridge:verify_bridge(result)
                weak,edges=audit(sizes,pairs,result)
                if not rounds and meta.get('deferred'):
                    deferred=list(map(tuple,meta['deferred']))
                    still=overlap_validation.exclusions(deferred,sizes,(R,f,k1,k2,stats),[],[])
                    review=set(deferred)-still if not weak else set(deferred)
                    while review-checked:
                        more=sorted(review-checked)
                        meta.setdefault('replayed',[]).extend(more)
                        checked.update(more)
                        found=collect(pool,more,fo)
                        if not found:break
                        pairs.extend(found)
                        pairs.sort(key=lambda x:x[:2])
                        R,f,k1,k2,stats=exact(pairs)
                        if not (stats['optimizer_success'] and stats['inliers_stable'] and not stats['lens_at_bound']):raise RuntimeError('invalid recheck')
                        result=dict(R=R,f=f,k1=k1,k2=k2,stats=stats)
                        weak,edges=audit(sizes,pairs,result)
                        review=set(deferred)-overlap_validation.exclusions(deferred,sizes,(R,f,k1,k2,stats),[],[]) if not weak else set(deferred)
            except ValueError as issue:
                if type(issue).__name__!='DisconnectedGraphError':raise

                weak=set(range(n));edges=0
                if len(checked)>=n*(n-1)//2:raise
            except RuntimeError:
                weak=set(range(n));edges=0
            rounds.append(dict(jobs=len(jobs),match=m,solve=clock()-t,weak=sorted(weak),strong=edges))
            print(k,rounds[-1],flush=True)
            if not weak:break
            jobs=[(i,j) for i in range(n) for j in range(i+1,n) if (i,j) not in checked and (i in weak or j in weak)]
            if not jobs:raise RuntimeError('unsupported frame after expansion')
            priority=set(rescue(weak,jobs))
            probes=[e for e in jobs if e in priority]
            if probes and not meta.get('weak_promoted'):
                meta['weak_promoted']=probes
                jobs=probes
    if mem is not None:
        # On success all producing futures are done. Keep shared storage until workers exit.
        def retire(ex,shared):
            try:ex.shutdown(wait=True)
            finally:shared.close();shared.unlink()
        workers.append(pool0.submit(retire,executor,mem))
        workers_pool=None;mem=None
    else:executor.shutdown(wait=True)
    meta['sphere']=overlap_validation.overview(aux['rows'],n)
    meta['reuse']=aux['reused']
    meta.update(rounds=rounds,paircount=len(pairs),attempted=len(checked),checked=sorted(checked))
    return pairs,result
 def compact():
    from . import compact6 as small
    from itertools import combinations
    cp._prepare=raw_prepare
    t=clock()
    candidates=list(combinations(range(len(ps)),2))
    memo={}
    def rank(frames):
        rows,indices,order=overlap_validation.compact_plan(frames,focal,sizes,candidates,meta)
        aux['rows']=rows
        memo.update(indices)
        return order
    pairs=small.match(ps,focal,rank,memo)
    nums[:]+=small.counters
    m=clock()-t;t=clock()
    skip=set(meta['deferred'])
    try:
        R,f,k1,k2,stats=exact(pairs)
        if audit(sizes,pairs,dict(R=R,f=f,k1=k1,k2=k2))[0] or overlap_validation.exclusions(list(skip),sizes,(R,f,k1,k2,stats),[],[])!=skip:
            raise RuntimeError('compact geometry changed')
    except (RuntimeError,ValueError,np.linalg.LinAlgError):
        if not skip:raise
        meta['replayed']=list(skip)
        pairs=small.match(ps,focal)
        R,f,k1,k2,stats=exact(pairs)
        skip.clear()
    result=dict(R=R,f=f,k1=k1,k2=k2,stats=stats)
    weak,edges=audit(sizes,pairs,result)
    if weak or not stats['optimizer_success'] or not stats['inliers_stable'] or stats['lens_at_bound']:raise RuntimeError('small reliability gate')
    meta.update(rounds=[dict(match=m,solve=clock()-t,weak=[],strong=edges)],pre=0,features=0,paircount=len(pairs),
        checked=[e for e in candidates if e not in skip],reuse=sum(p.used for p in memo.values()))
    return pairs,result
 def big():
    nonlocal mem,workers_pool
    def warm():
        nonlocal workers_pool
        if os.getenv('IPC') and workers_pool is None:
            count=int(os.environ['IPC'])
            meta['workerStart']=clock()-start
            workers_pool=ProcessPoolExecutor(max_workers=count)
            jobs=[workers_pool.submit(os.getpid) for _ in range(count)]
    if fast:
        cv2.setNumThreads(1)
        try:
            import tempfile
            with tempfile.TemporaryDirectory(dir=os.environ["P20_TEMP"]) as folder:
                def build_bank(pending):
                    cv2.setRNGSeed(16)
                    elapsed=0.;bs=0
                    for i,task in enumerate(pending):
                        frame=task.result()
                        if len(frame.descriptors)<2:continue
                        if bs+256*len(frame.descriptors)+1024>36_000_000:
                            for f0 in pending:f0.result().tree_path=None
                            meta.update(bank_skip=True);return
                        t0=clock()
                        path=str(Path(folder)/(str(i)+'.flann'))
                        idx=cv2.flann_Index(frame.descriptors,dict(algorithm=1,trees=4))
                        idx.save(path); frame.tree_path=path
                        bs+=Path(path).stat().st_size
                        elapsed+=clock()-t0
                    meta.update(index_time=elapsed,index_bytes=bs)
                if os.getenv("BANK"):
                    with preview_pool(max_workers=9) as px:
                        pending=[px.submit(fastcp._extract,path,focal) for path in ps]
                        build_bank(pending)
                        frames=[t.result() for t in pending]
                else:
                    if os.getenv('WARM','early')=='early':warm()
                    frames=fastcp.frames(ps,focal,on_tail=warm)
                if prepared:prepared.result()
                cv2.setNumThreads(bounded(3))
                return batch(frames,focal)
        finally:
            cv2.setNumThreads(bounded(3))
            if prepared:nativepairs.discard_prepared(prepared)
            if workers_pool:workers_pool.shutdown(wait=True)
            if mem:mem.close();mem.unlink()
            if sources is not None:
                nativepairs.image=origin
                cp._read_gray=original_reader
    cp.batch=batch
    return cp.match(ps,focal)
 prepared=None
 if not smallmode and len(ps)>8:
    if P2:nativepairs=feature_matching;nativepairs.image=read13.read
    else:from . import orb_fast as nativepairs
    if sources is not None:
        from threading import Lock
        locks={p:Lock() for p in ps}
        origin=nativepairs.image
        def rgb(p):
            with locks[p]:
                if p not in sources:sources[p]=origin(p)
                return sources[p]
        original_reader=cp._read_gray
        def shared_gray(p):
            rgb_array=rgb(p)
            if rgb_array.ndim!=3 or rgb_array.shape[2]!=3 or rgb_array.dtype!=np.uint8:
                return original_reader(p)
            return cp._scale_bgr(cv2.cvtColor(rgb_array,cv2.COLOR_RGB2BGR))
        if True:
            nativepairs.image=rgb
            cp._read_gray=shared_gray
    # Read-only preparation of independent native features during SIFT extraction.
    prepared=None if P3 else nativepairs.prepare(ps,pool0,sources=sources)
 from .tele16 import small_fov, solve as narrow_solve
 if small_fov(sizes,focal):
    from .rawsolve18 import solve as solve_strip
    if len(ps)>12:pairs,s=solve_strip(ps,sizes,focal,meta)
    else:
        try:pairs,s=narrow_solve(ps,sizes,focal,meta)
        except ValueError as e:
            meta['first_model_error']=str(e)
            pairs,s=solve_strip(ps,sizes,focal,meta)
 elif smallmode:
    try:pairs,s=compact()
    except (ValueError,RuntimeError) as original:
        if str(original)!='small reliability gate' or not (focal>0 and .26<=max(np.linalg.norm(wh) for wh in sizes)/focal<.45):raise
        from .mid17 import solve as medium_solve
        meta['medium_rescue']=str(original)
        try:pairs,s=medium_solve(ps,sizes,focal,meta)
        except ValueError as mid_error:
            from .rawsolve18 import solve as calibrate
            meta['first_model_error']=str(mid_error)
            pairs,s=calibrate(ps,sizes,focal,meta)
 else:pairs,s=big()
 if 'field19' in meta:
    from .local19 import proxies
    sources=proxies(ps,meta['field19'])
 if P2:
    stats=s['stats']
    if not (stats['optimizer_success'] and stats['inliers_stable'] and not stats['lens_at_bound']
            and np.isfinite(s['R']).all() and np.isfinite([s['f'],s['k1'],s['k2']]).all() and s['f']>0):
        raise RuntimeError('invalid final camera')
    verified=accepted(sizes,pairs,s)
    if not feature_matching.verify(len(ps),verified):raise RuntimeError('disconnected residual graph')
    meta['verified13']=verified
    if len(ps)>8 and segjob is not None:
        from .saferefine import refine as final_zones
        final_masks=segjob.result()
        zone_job=pool0.submit(final_zones,sizes,focal,pairs,s['R'].copy(),s['f'],s['k1'],s['k2'],final_masks)
    if P3:meta['confirmation']=spherical_matching.assess(aux['rows'],(s['R'],s['f'],s['k1'],s['k2']),sizes,focal)
 meta['aligned']=clock()-start
 t=clock()
 if len(ps)<=8:
    masks=[];sky=ground=s['R'];info=dict(sky=dict(weight=0),ground=dict(weight=0))
    meta.update(seg=0,gpu=False)
 else:
    masks=segjob.result() if segjob else segment()
    t=clock()
    from .saferefine import refine
    sky,ground,info=zone_job.result() if zone_job is not None else refine(sizes,focal,pairs,s['R'].copy(),s['f'],s['k1'],s['k2'],masks)
 meta.update(zone=clock()-t,info=info)
 pool0.shutdown(wait=True)
 if future:future.result()
 for worker in workers:worker.result()
 t=clock()
 # No sample-based reorientation. Only use the verified current cameras.
 result=draw(s,sky,ground,masks,1)
 if projection=='mercator':
    from .framing13 import unique
    cut=unique(result,meta['frame']['period']);meta['duplicates_removed']=int(cut.sum())
 else:cut=np.zeros(result.shape[:2],bool)
 meta.update(render=clock()-t,total=accept(result,'stable'))
 if 'pixels' in early and (meta.get('reference_fallback') or len(meta['rounds'])>1):
    early.pop('pixels');meta.pop('first',None)
    meta['withdraw']=True
 meta.update(calls=nums.tolist())
 meta.update(view=meta['frame']['view'],originals=read13.metrics)
 if 'hybrid' in meta:
    trusted={(i,j) for i,j,count in meta['independent_edges'] if count>=20}
    meta.update(priority_agree=sum(bool((i,j) in trusted and not audit([sizes[i],sizes[j]],[(0,1,x,y)],dict(R=s['R'][[i,j]],f=s['f'],k1=s['k1'],k2=s['k2']))[0]) for i,j,x,y in pairs))
 name=k+'-'+tag
 handoff=clock()
 from .integrate19 import integrate
 integrate(name,result,early['layers'],cut,*early['current'],handoff,meta.get('field19'),sources,completed=completed)
