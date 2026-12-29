"""Constrained common-lens solve on RAW correspondences; no exposure, seam or blend changes."""
from .matches18 import *
from .feature16 import rays, fit, Rotation
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation as SO
from .job13 import get
import json,sys
def inspect(n,edges):
    C=[{i} for i in range(n)]
    for i,j,*_ in edges:
        g=C[i]|C[j]
        for k in g:C[k]=g
    return sorted(set(map(lambda v:tuple(sorted(v)),C)),key=lambda v:-len(v))
def seed(n,sets,size,f):
    poses={0:np.eye(3)}
    if len(inspect(n,sets))>1:
        small=[g[:10] for g in inspect(n,sets)[1:]]
        raise ValueError('可靠重叠区域不足 '+str(small)[:230])
    use=sorted(sets,key=lambda a:-len(a[-1]))
    while len(poses)<n:
        for i,j,m in use:
            if (i in poses)==(j in poses):continue
            r=fit(rays(m[:,:2],size,f),rays(m[:,2:],size,f))
            if i in poses:poses[j]=poses[i]@r.T
            else:poses[i]=poses[j]@r
            break
    return np.array([poses[k] for k in range(n)])
def optics(size,f,x):
    radius=np.linalg.norm(size)*.5
    ff=f*(1+x[0]/radius)
    r=ff/radius
    return float(ff),float(x[1]*r*r/radius),float(x[2]*r**4/radius)
def refine(n,sets,size,f,steps=25,model=2,initial=None):
    radius=np.linalg.norm(size)*.5
    i=np.repeat([p for p,q,m in sets],[len(m) for p,q,m in sets])
    j=np.repeat([q for p,q,m in sets],[len(m) for p,q,m in sets])
    M=np.vstack([m for p,q,m in sets])
    R,x=(seed(n,sets,size,f),np.zeros(3)) if initial is None else initial
    x=x.copy()
    nc=n*3+model
    ai=np.arange(3)+i[:,None]*3;aj=np.arange(3)+j[:,None]*3
    cols=np.c_[ai,aj,np.tile(n*3+np.arange(model),(len(M),1))]
    indices=np.repeat(cols,3,axis=0).astype(np.int32).ravel()
    ptr=np.arange(3*len(M)+1,dtype=np.int32)*(6+model)
    scale=np.array([f,f,radius])
    sig=np.array([0.001,.02,.009])[:model]*radius
    def project(par):
        opt=optics(size,f,par)
        src=rays(M[:,:2],size,*opt);dst=rays(M[:,2:],size,*opt)
        return np.einsum('nxy,ny->nx',R[i],src),np.einsum('nxy,ny->nx',R[j],dst)
    previous=None
    for a in range(steps):
        A,B=project(x);err=(A-B)*f
        width=max(.58,4*.62**a)
        norm=np.linalg.norm(err,axis=1)
        h=(1+(norm/width)**2)**(-.25)
        jac=np.empty((len(i),3,6+model))
        # delta in local camera coordinates, postmultiplied onto each camera
        for k in range(3):
            jac[:,:,k]=np.cross(R[i,:,k],A)*(f/scale[k])
            jac[:,:,k+3]=-np.cross(R[j,:,k],B)*(f/scale[k])
        jac[:,:,6]=0.0  # The equivalent focal is an exact anchor on narrow fields.
        for k in range(1,model):
            t=x.copy();t[k]+=.01
            C,D=project(t)
            jac[:,:,6+k]=((C-D)*f-err)/.01
        J=csr_matrix(((jac*h[:,None,None]).ravel(),indices,ptr),shape=(3*len(i),nc))[:,3:]
        L=(J.T@J).toarray();v=-J.T@(err*h[:,None]).ravel()
        L[-model:,-model:]+=np.diag(1/sig**2)
        v[-model:]-=x[:model]/sig**2
        step=np.linalg.solve(L+np.eye(len(L))*1.e-9,v)
        dx=step[-model:]
        x[:model]+=dx
        if np.any(np.abs(x)>radius*np.array([.08,.055,.025])):raise ValueError('共同镜头超出标定范围 '+str(x))
        R[1:]=R[1:]@SO.from_rotvec(step[:-model].reshape(-1,3)/scale).as_matrix()
        mask=norm<2.5
        if np.max(abs(step))<.003 and a>5 and np.array_equal(previous,mask):break
        previous=mask
    if not np.isfinite(R).all() or not np.allclose(np.linalg.det(R),1.,atol=1e-6) or a>=steps-1:raise ValueError('求解未收敛')
    t=np.linspace(0,1.3,64)
    if np.min(1+3*x[1]/radius*t**2+5*x[2]/radius*t**4)<.75:raise ValueError('畸变不可逆')
    return R,x
def evalerr(i,j,m,R,size,opt):
    return np.linalg.norm(rays(m[:,:2],size,*opt)@R[i].T-rays(m[:,2:],size,*opt)@R[j].T,axis=1)*opt[0]
def cells(a,size):return len(set(map(tuple,np.floor((a+.5)/size*[13,11]).astype(int))))
def evaluate(n,edges,size,f,model=2,extra=None):
    val={};sets=[]
    for i,j,x in edges:
        trial=edge_train(x,size)
        if not trial:continue
        tr,v=trial
        if len(v)<8:continue
        sets.append((i,j,tr[:260]));val[i,j]=v
    print('Training',len(sets),[len(x) for x in inspect(n,sets)][:12],flush=True)
    R,t=refine(n,sets,size,f,model=model)
    print('Optics',t,flush=True)
    opt=optics(size,f,t)
    if extra is not None and 3<=n<=8 and len(sets)>=n:
        from .local19 import learn, corrected
        pool=[]
        for i,j,raw in edges:
            if (i,j) not in val:continue
            a,_=split(raw,size)
            good=evalerr(i,j,a,R,size,opt)<11
            if good.sum()>=26:pool.append((i,j,a[good]))
        g=learn(pool,R,size,opt)
        sets=corrected(sets,size,g)
        val={(i,j):m for i,j,m in corrected([(i,j,v) for (i,j),v in val.items()],size,g)}
        extra['grid']=g
    result=[]
    for i,j,x in sets:
        tr=evalerr(i,j,x,R,size,opt)
        v=val[i,j];err=evalerr(i,j,v,R,size,opt);ok=err<2.5
        a,b=np.percentile(tr,[50,90])
        # Near duplicates can help lens calibration but do not certify connectivity.
        angle=np.arccos(np.clip(R[i,:,2]@R[j,:,2],-1,1))*opt[0]
        motion=np.median(np.linalg.norm(x[:,:2]-x[:,2:],axis=1))
        good=bool(angle>=.023*min(size) and motion>=.03*min(size) and a<=1.42 and b<=2.75 and ok.sum()>=8 and ok.mean()>=.55 and np.median(err)<=1.65 and min(cells(v[ok,:2],size),cells(v[ok,2:],size))>=3)
        result.append((i,j,good,len(tr),len(v),int(ok.sum()),*np.round([a,b,np.median(err),np.percentile(err,95)],3).tolist()))
    print('Accepted edges',sum(v[2] for v in result),[len(x) for x in inspect(n,[r for r in result if r[2]])],flush=True)
    return sets,val,R,t,result
