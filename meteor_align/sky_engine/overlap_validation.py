"""Phase 4. Shared star lookup, frozen-lens split rotations and bounded overlap probes."""
import ctypes as C
import copy, time
from pathlib import Path
from .parallel import preview_pool
import numpy as np
from . import spherical_matching; from . import cpfast; from . import fastcp; from . import feature_matching
from .overlap4 import screen_overlap
from scipy.spatial import cKDTree

coverage=C.CDLL(str(Path(__file__).with_name("mc_overlap_check.dll"))).coverage
coverage.argtypes=[C.c_int,C.c_void_p,C.c_void_p]+[C.c_double]*5
coverage.restype=C.c_int

class Lookup:
    """Cache a superset query locally to one ordered pair. Preserve all exact rows and ranks."""
    def __init__(self,original):
        self.original=original
        self.last=None
        self.used=False
    def query(self,x,k,distance_upper_bound):
        if self.last is not None and x is self.last[0]:
            if k==1 and distance_upper_bound==.07:
                self.used=True
                d,i=self.last[1]
                return np.where(d[:,0]<.07,d[:,0],np.inf),i[:,0]
            if k==3 and distance_upper_bound==.155:
                self.used=True
                return self.last[1]
        if k in (1,3) and (k,distance_upper_bound) in ((1,.07),(3,.155)):
            self.last=x,self.original.query(x,k=3,distance_upper_bound=.155)
            if k==3:return self.last[1]
            d,i=self.last[1]
            return np.where(d[:,0]<.07,d[:,0],np.inf),i[:,0]
        return self.original.query(x,k=k,distance_upper_bound=distance_upper_bound)

def pack(a,f):
    if not hasattr(a,'_p4'):
        s=a.stars
        if not hasattr(a,'signature4'):
            a.signature4=spherical_matching.prepare(a,f)[1]
        a._p4=(a.signature4,a.rays,s,cKDTree(a.rays[s]) if len(s) else None,
               np.setdiff1d(s,np.unique(a.triangles)))
    return (a,*a._p4)

def joint(i,j,f,primary):
    # Each worker is single-threaded. Only the secondary frame's index is wrapped.
    a,b=cpfast._imgs[i],cpfast._imgs[j]
    old=b.pattern_index
    proxy=Lookup(old)
    try:
        if old is not None:b.pattern_index=proxy
        points,counts=fastcp.counted((i,j,f))
        aux=spherical_matching.match((i,j,pack(a,f),pack(b,f),f)) if primary or points is not None else None
        return points,counts,aux,proxy.used
    finally:
        b.pattern_index=old

def overview(rows,n):
    edges=[r[0][:2] for r in rows]
    return dict(support=len(rows),components=spherical_matching.group(n,edges),full_graph=feature_matching.verify(n,edges),
        points=sum(len(x) for (i,j,x,y),h,c in rows),held=sum(len(h) for p,h,c in rows),
        aux_edges=[[i,j,len(x),len(h)] for (i,j,x,y),h,c in rows])

def zone_init(sizes,nominal,seed,pairs,held,masks,record):
    # Exclude the second batch from both the first rough solve and the zonal fit.
    from . import strongzones as g; from . import safezones
    R,f,k,b,_=seed
    ms=g._prepare_masks(masks,len(R))
    sky,ground,chosen=safezones.refine(sizes,nominal,pairs,R.copy(),f,k,b,masks)
    obs=g._collect(np.asarray(sizes,float),held,ms,f,k,b,g._radial_limit(k,b))
    result=[]
    for key,model in [('sky',sky),('ground',ground)]:
        info=dict(chosen[key])
        record[key]=info
        info.update(accepted=False,holdoutPairs=len(obs[key]))
        if not obs[key] or not np.isfinite(model).all():continue
        before=g._metrics(obs[key],R,nominal)
        after=g._metrics(obs[key],model,nominal)
        u=before.pooled;w=after.pooled
        info.update(unusedBefore=u.tolist(),unusedAfter=w.tolist())
        moved=set(np.flatnonzero(np.linalg.norm(model-R,axis=(1,2))>1e-8))
        # An alternate path through known, precise core pairs must exist for the held edge.
        if not moved or len(obs[key])<3 or not info.get('weight'):continue
        comp=spherical_matching.pair_selection._Components(len(sizes))
        for i,j,x,y in pairs:
            r=spherical_matching.residual(x,y,i,j,(np.asarray(sizes)-1)*.5,seed,nominal)
            if (r<2.5).sum()>=8 and (r<2.5).mean()>=.35:comp.join(i,j)
        rng=np.random.default_rng(281)
        witnesses=set()
        checks=[]
        for o in obs[key]:
            if comp.find(o.i)!=comp.find(o.j):continue
            edge=g._measure_edge(o,R,f,rng)
            if edge is None:continue
            a=g._closure_error(edge,R,nominal);z=g._closure_error(edge,model,nominal)
            if z<=edge.tolerance*nominal/f and z<=a+.15:
                witnesses.update(o.key);checks.append(edge)
        info['closed']=len(checks)
        if not witnesses:continue
        # Only adjust cameras with a confirmed independent loop; audit this restricted pose again.
        kept=R.copy();ix=sorted(witnesses & moved)
        if not ix:continue
        from scipy.spatial.transform import Rotation
        correction=Rotation.from_matrix(model[ix]@R[ix].transpose(0,2,1)).as_rotvec()
        info['trials']=[]
        for strength in (1.,.75,.5,.25):
            kept[ix]=Rotation.from_rotvec(correction*strength).as_matrix()@R[ix]
            check=g._metrics(obs[key],kept,nominal)
            w=check.pooled
            safe=bool(g._safe_metrics(before,check,outer=True))
            closed=all(g._closure_error(e,kept,nominal)<=min(g._closure_error(e,R,nominal)+.15,e.tolerance*nominal/f)
                       for e in checks)
            info['trials'].append([strength,w.tolist(),safe,closed])
            if w[0]<=u[0] and u[1]-w[1]>=max(.1,.02*u[1]) and safe and closed:
                info.update(witnessed=len(ix),restricted=w.tolist(),scale=strength,accepted=True)
                result.append(kept)
                break
    return result

def overlap(jobs,sizes,seed,poses):
    R,f,a,b,_=seed
    samples={}
    for size in set(map(tuple,sizes)):
        grid=np.stack(np.meshgrid(*[(np.arange(n)+.5)*d/n-.5 for n,d in zip((30,20),size)]),-1).reshape(-1,2)
        samples[size]=spherical_matching.lift(grid,(np.array(size)-1)*.5,f,a,b)
    def one(i,j,M):
        rays=samples[tuple(sizes[i])]
        t=np.ascontiguousarray(M[j].T@M[i],np.float64)
        return coverage(len(rays),rays.ctypes.data,t.ctypes.data,f,a,b,*sizes[j])/len(rays)
    return {(i,j):max((one(i,j,M)+one(j,i,M))*.5 for M in [R,*poses]) for i,j in jobs}

def exclusions(jobs,sizes,seed,poses,protected):
    if seed is None or seed[4]['lens_at_bound']:return set()
    R,f,a,b,_=seed
    deferred=set(jobs)
    for M in [R,*poses]:
        _,d=screen_overlap(jobs,sizes,native_hits=protected,R=M,f=f,k1=a,k2=b,pad_deg=[3.]*len(sizes))
        deferred.intersection_update(d)
    return deferred

def proposals(frames,focal,rest,sizes,seed,poses,observed,meta):
    # Independent evidence first, no synthetic/control points generated by the pose.
    ratios=overlap(rest,sizes,seed,poses)
    rank={e:r for r,e in enumerate(rest)}
    order=sorted((e for e,v in ratios.items() if 0<v<=.25),key=lambda e:rank[e])
    chosen=[];degree=np.zeros(len(sizes),int)
    for i,j in order:
        if max(degree[i],degree[j])>=3:continue
        chosen.append((i,j));degree[[i,j]]+=1
        if len(chosen)>=len(sizes):break
    for i in set(j for pair in chosen for j in pair):pack(frames[i],focal)
    def one(ij):
        i,j=ij
        return spherical_matching.match((i,j,pack(frames[i],focal),pack(frames[j],focal),focal))
    with preview_pool(3) as pool:
        candidates=[q for q in pool.map(one,chosen) if q is not None]
    accepted=set()
    for M in [seed[0],*poses]:
        check=spherical_matching.assess(candidates,(M,*seed[1:4]),sizes,focal)
        accepted.update((i,j) for i,j,n,ok,h,g in check['pairs'] if ok>=10 and ok>=.6*n)
    meta.update(low_candidates=[[i,j,ratios[i,j]] for i,j in chosen],low_proposed=len(candidates),low_approved=sorted(accepted))
    return [e for e in chosen if e in accepted and e not in observed]

def compact_plan(frames,f,sizes,candidates,record):
    # Keep the extra k=3 queries local to this invocation, disjoint by directional pair.
    matches={}
    def one(e):
        i,j=e
        a,b=frames[i],copy.copy(frames[j])
        if b.pattern_index is not None:
            matches[e]=b.pattern_index=Lookup(b.pattern_index)
        return spherical_matching.match((i,j,pack(a,f),pack(b,f),f))
    for frame in frames:pack(frame,f)
    with preview_pool(4) as pool:
        rows=[r for r in pool.map(one,candidates) if r is not None]
    info=overview(rows,len(frames))
    seed=spherical_matching.seed(rows,sizes,f,info)
    protected=[p[:2] for p,h,c in rows]
    skip=exclusions(candidates,sizes,seed,[],protected)
    info.update(eligibleSeed=seed is not None,tried=len(candidates))
    record.update(deferred=sorted(skip),sphere=info)
    weights={p[:2]:len(p[2]) for p,h,c in rows}
    return rows,matches,sorted((e for e in candidates if e not in skip),key=lambda e:-weights.get(e,0))
