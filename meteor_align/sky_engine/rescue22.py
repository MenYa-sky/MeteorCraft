"""Retry only verified pairs that failed a neighbour/core test, applying identical guards."""
from .seam22 import preflight, check
import numpy as np
def alternative(job,raw,r):
    dx=np.linalg.norm(np.subtract(r['xy'],r['other']))
    if dx<6.5 and r['support']>=40 and r['snr']>9:
        for margin in (5.,6.5,8.):
            q=dict(r,balanced=True,radius=int(np.ceil(margin+1.22*dx)))
            if check(job,raw,q)=='safe':
                return dict(q,reversed=False)
    return None
