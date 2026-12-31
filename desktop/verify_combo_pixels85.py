"""Compare real hardware previews, committed overviews, and full-resolution exports."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
from verify_combo85 import SUITE, CASES
from verify_frame_pixels84 import compare, read, ROOT, originals, digest
import numpy as np
import cv2
import tifffile
from tiles import TiffSource
from device import Device
from pano_preview import PreviewSession
import processing as proc


def register(drag, output):
    """Cross-correlate sky features on the displayed and downsampled full TIFF grids."""
    h,w = drag.shape[:2]
    # Review in screen units. Full panorama scale is determined by width,
    # centring both grids vertically, including any fractional last row.
    assert round(output.shape[0]*w/output.shape[1]) == h
    reduced = cv2.resize(output,(w,h),interpolation=cv2.INTER_AREA)
    a = drag[...,3]>.5
    b = reduced[...,3]>32767
    kernel = np.ones((5,5),np.uint8)
    beyond = int(np.count_nonzero(a & ~cv2.dilate(b.astype('uint8'),kernel).astype(bool))+
                 np.count_nonzero(b & ~cv2.dilate(a.astype('uint8'),kernel).astype(bool)))
    mask = cv2.erode((a & b).astype('uint8'),np.ones((35,35),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    # Choose isolated bright maxima in the upper half of the covered sky.
    ys,xs = np.nonzero(a)
    mask[int(np.median(ys)):]=0
    def contrast(y):
        return cv2.GaussianBlur(y,(3,3),.65)-cv2.GaussianBlur(y,(13,13),2.4)
    src = contrast(np.maximum(drag[...,1],0)**(1/2.2))
    dst = contrast(reduced[...,1].astype(np.float32)/65535)
    cy,cx = np.nonzero((src == cv2.dilate(src,np.ones((23,23),np.uint8))) & (src>.012) & (mask>0))
    shifts = []
    for i in np.argsort(-src[cy,cx])[:200]:
        y,x = cy[i],cx[i]
        patch = src[y-8:y+9,x-8:x+9]
        roi = dst[y-12:y+13,x-12:x+13]
        scores = cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
        j,k = np.unravel_index(scores.argmax(),scores.shape)
        if scores[j,k] < .65 or j in (0,8) or k in (0,8):
            continue
        def sub(l,c,r):
            return .5*(l-r)/(l-2*c+r) if 2*c>l+r else 0.
        dx = k-4+sub(*scores[j,k-1:k+2])
        dy = j-4+sub(*scores[j-1:j+2,k])
        shifts.append([x,y,float(dx),float(dy)])
    lengths=np.linalg.norm(np.asarray(shifts)[:,2:],axis=1)
    return dict(alpha_beyond_two=beyond, candidates=min(200,len(cx)),matches=len(lengths),
                median=float(np.median(lengths)),p95=float(np.percentile(lengths,95)),
                max_shift=float(lengths.max()),mean_xy=np.mean(np.asarray(shifts)[:,2:],0).tolist())


def preview(dev,src,after,spec,wrap,size,rect,content):
    clip=(0,0,*size)
    dev.begin(*size)
    dev.panorama('source',src.framing_overview,rect,clip,spec,wrap,
                 overview_grid=True,encoding=src.framing_encoding)
    drag=dev.read(linear=True).astype(np.float32)
    dev.begin(*size)
    dev.layer(after.uid,after.overview,rect,clip)
    committed=dev.read(linear=True).astype(np.float32)
    delta=abs(drag-committed)
    return drag,dict(rgb=float(delta[...,:3].max()),alpha=float(delta[...,3].max()),
                     p999=float(np.percentile(delta[...,:3],99.9)),bounds=content)


def main(source, full):
    doc=json.loads(source.read_bytes())
    origin,paths=originals(doc)
    raw=Path(origin['geometry']).read_bytes()
    src=TiffSource(Path(origin['path']))
    session=PreviewSession(ROOT/'.cache'/'combo85',SimpleNamespace(
        selected=proc.selected,verify=proc.verify,stamp=proc.stamp,check=lambda:None))
    if full:
        receipt=json.loads(next((ROOT/'artifacts/speed83/records').glob('ref83-source16-*.json')).read_bytes())
        assert receipt['geometry']==digest(Path(origin['geometry']))
        base,icc=read(Path(receipt['file']),receipt['sha256'])
        contour,_=cv2.findContours((base[...,3]>0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        edge=np.concatenate(contour)[:,0,:]
    devices=[Device(None,warp=flag) for flag in (False,True)]
    results={}
    try:
        assert not devices[0].warp
        for key,values in CASES.items():
            data=session.geometry(doc,values)
            spec=data['spec']
            entry,=(SUITE/'records').glob('fast-'+key+'-*.json')
            record=json.loads(entry.read_bytes())
            assert spec==record['spec'] and record['preview_sha256']==digest(Path(record['preview']))
            after=TiffSource(Path(record['preview']))
            assert data['content']==list(after.content)
            w,h=data['size']
            result=results[key]={}
            for dev in devices:
                for label,size,rect in [('grid',(w,h),(0,0,w,h)),
                                        ('fractional',(1569,917),(-36.125,9.375,w*.875,h*.875))]:
                    drag,stats=preview(dev,src,after,spec,data['wrap'],size,rect,data['content'])
                    result[('warp_' if dev.warp else 'gpu_')+label]=stats
                    if not dev.warp and label=='grid':
                        pixels=tifffile.imread(record['file'],maxworkers=3)
                        result['registration']=register(drag,pixels)
                        del pixels
            print(key,result,flush=True)
            if full:
                compare(key,'fast',base,icc,edge,raw,paths,suite=SUITE,cases=CASES)
            check=json.loads((SUITE/'checks'/entry.name).read_bytes())
            assert not check['max_diff'] and not check['boundary']['missing']
            assert (check['boundary']['outside']>0)==(key=='tight')
            assert check['sha256']==digest(Path(record['file']))
    finally:
        for dev in devices:dev.close()
    (SUITE/'preview.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    for result in results.values():
        for label,stats in result.items():
            if label!='registration':
                assert stats['rgb']<.01 and stats['alpha']<.01 and stats['p999']<.004
        metrics=result['registration']
        assert metrics['matches']>=30 and metrics['p95']<1 and metrics['alpha_beyond_two']==0


if __name__=='__main__':
    main(Path(sys.argv[1]),'--full' in sys.argv)
