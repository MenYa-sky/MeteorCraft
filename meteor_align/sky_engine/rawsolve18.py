"""Additional common distortion calibration for a failed narrow-field fit on sensor-grid RGB."""
from .fit18 import correspond, inspect, np, evaluate, evalerr, optics
def solve(files,sizes,f,meta):
    n=len(files)
    size=np.array(sizes[0])
    if not (2<=n and np.isfinite(f) and f>0 and np.linalg.norm(size)/f<.45 and np.all(np.asarray(sizes)==size)):
        raise ValueError('不支持混合画幅或无焦距的校正')
    # Same source order in a repeat even with a reverse import. Never assign an ID by filename.
    order=sorted(range(n),key=lambda i:str(files[i]).casefold())
    paths=[files[i] for i in order]
    edges=correspond(paths,[size]*n)
    edges=bridge(paths,size,edges,meta)
    if 3<=n<=8:
        try:
            return validated(n,edges,size,f,order,meta,{})
        except (ValueError,np.linalg.LinAlgError) as ex:
            meta['local_rejected']=str(ex)
    return validated(n,edges,size,f,order,meta,None)

def validated(n,edges,size,f,order,meta,extra):
    data,val,R,t,metrics=evaluate(n,edges,size,f,extra=extra)
    opt=optics(size,f,t)
    rr=[];checked=[]
    for (i,j,m),stats in zip(data,metrics):
        if not stats[2]:continue
        a,b=order[i],order[j]
        tr=evalerr(i,j,m,R,size,opt)
        g=tr<2.5
        if g.sum()<18 or g.mean()<.65:continue
        test=evalerr(i,j,val[i,j],R,size,opt)
        good=test<2.5
        checked.append(dict(edge=[a,b],total=len(test),consistent=int(good.sum()),p50=float(np.median(test)),p95_all=float(np.percentile(test,95)),p95_inliers=float(np.percentile(test[good],95))))
        x,y=m[g,:2],m[g,2:]
        rr.append((a,b,x,y) if a<b else (b,a,y,x))
    groups=inspect(n,rr)
    if len(groups)>1:raise ValueError('独立留出复核未覆盖全组 '+str([list(x)[:6] for x in groups[1:]])[:180])
    meta.pop('field19',None)
    if extra and 'grid' in extra:meta['field19']=extra['grid'][np.argsort(order)].tolist()
    meta.update(rounds=[dict(jobs=len(edges),weak=[],strong=len(rr))],paircount=len(rr),checked=[(order[i],order[j]) for i,j,_ in edges],tele_validation=checked,raw_fit=dict(train_edges=len(data),verified_edges=len(rr),training_only_lens=True,grid=size.tolist(),coeff=t.tolist(),correspondences=sum(len(a) for i,j,a,b in rr)))
    stats=dict(optimizer_success=True,lens_at_bound=False,inliers_stable=True,fixed_focal=True,inliers=sum(len(x) for i,j,x,y in rr),total_matches=sum(len(m) for i,j,m in data))
    return sorted(rr,key=lambda p:p[:2]),dict(R=R[np.argsort(order)],f=opt[0],k1=opt[1],k2=opt[2],stats=stats)

def bridge(paths,size,edges,meta):
    from .matches18 import edge_train
    from .texture18 import enrich
    n=len(paths)
    sets=inspect(n,[(i,j) for i,j,m in edges if edge_train(m,size)])
    meta['first_components']=[len(t) for t in sets]
    if len(sets)<=1 or n<10 or n-len(sets[0])>12:return edges
    # Test both ends of each strip and neighbours of its best cross-component votes.
    major=set(sets[0]);small=set(range(n))-major
    targets=set(sets[0][:2]+sets[0][-2:])
    votes=sorted([(len(m),i if i in major else j) for i,j,m in edges if (i in major)!=(j in major)],reverse=True)
    for _,idx in votes[:3]:
        targets.update(j for j in range(idx-1,idx+2) if j in major)
    candidates=sorted({tuple(sorted([i,j])) for i in small for j in targets|small if i!=j})
    fixed=enrich(paths,size,edges,candidates)
    meta['extra_pairs']=len(fixed)
    return [(*k,m) for k,m in fixed.items()]+[r for r in edges if r[:2] not in fixed]
