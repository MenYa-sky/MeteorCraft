import numpy as np
def validate_files(paths):
    if not paths or len(paths)<2:raise ValueError("not enough frames")
    for i,path in enumerate(paths):
        if not path.is_file():raise FileNotFoundError("missing input %d: %s"%(i,path.name))
        if path.stat().st_size==0:raise ValueError("empty input %d"%i)
def validate_solution(n,pose,f,k1,k2):
    if pose.shape!=(n,3,3) or not np.isfinite(pose).all() or not np.allclose(pose@pose.transpose(0,2,1),np.eye(3),rtol=0,atol=1e-9):
        raise ValueError('invalid camera rotations')
    if not np.allclose(np.linalg.det(pose),1.,rtol=0,atol=1.e-9):raise ValueError('improper rotation')
    if f<=0 or not np.isfinite([f,k1,k2]).all():raise ValueError("invalid lens")
