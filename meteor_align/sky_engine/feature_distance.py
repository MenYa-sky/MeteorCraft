import sys,os
from pathlib import Path
import ctypes as ct
import numpy as np,cv2,os
fun=ct.CDLL(str(Path(__file__).with_name("mc_feature_distance.dll"))).best2
fun.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
fun.restype=None
def native(a,b):
    a,b=[np.ascontiguousarray(x,dtype=np.uint8) for x in (a,b)]
    assert a.shape==(len(a),32) and b.shape==(len(b),32) and len(b)>=2
    out=np.empty((len(a),4),np.int32)
    fun(a.ctypes.data,len(a),b.ctypes.data,len(b),out.ctypes.data)
    return out
def ref(a,b):
    m=cv2.BFMatcher(cv2.NORM_HAMMING)
    return np.array([(p.trainIdx,q.trainIdx,p.distance,q.distance) for p,q in m.knnMatch(a,b,k=2)],np.int32)
def hits(a,b):
    out=native(a,b)
    if os.getenv("HAM_VERIFY"):np.testing.assert_array_equal(out,ref(a,b))
    return out
