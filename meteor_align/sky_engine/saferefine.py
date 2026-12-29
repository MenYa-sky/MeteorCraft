import numpy as np
from . import strongzones as gate
from . import safezones as previous

def refine(sizes,focal,pairs,R,f,k1,k2,masks):
    # Keep clear improvements on the original spatial validation.
    # Marginal ones require independent camera pairs and loop support.
    if len(R)<3 or masks is None:
        return R.copy(),R.copy(),dict(sky=dict(weight=0),ground=dict(weight=0))
    sky,ground,report=previous.refine(sizes,focal,pairs,R,f,k1,k2,masks)
    candidates=[sky,ground]
    obs=None
    for idx,key in enumerate(('sky','ground')):
        meta=report[key]
        base=meta.get('base')
        final=meta.get('check')
        if base and final and final[0]<=base[0] and base[1]-final[1]>=max(.10,.02*base[1]):
            meta['policy']='retained_spatial_gain'
            continue
        if obs is None:
            prepared=gate._prepare_masks(masks,len(R))
            obs=gate._collect(np.asarray(sizes,float),pairs,prepared,f,k1,k2,gate._radial_limit(k1,k2))
        candidates[idx],audit=gate._refine_zone(obs[key],R,focal,f,(2713,4021)[idx])
        report[key]=dict(audit,policy='pair_holdout',spatial=meta)
    return candidates[0],candidates[1],report
