"""ICC replay from verified exports, independent of the accelerated writer."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import sys

from verify_frame_pixels84 import (framing, enc, read, export_plan, outline_report,
                                   digest, originals, ROOT, cv2, np, tifffile)
from verify_combo_pixels85 import Device, TiffSource, PreviewSession, proc, preview, CASES
from verify_icc86 import SUITE
from PIL import ImageCms
import color_management
import imagecodecs as cms
from meteor_align import native29

SRGB=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def pixel_check(base, profile, spec, output, target):
    grid=base.shape[1::-1]
    size=output.shape[1::-1]
    assert framing.raw_size(spec,size)==grid

    def fetch(box):
        x,y,r,b=box
        return base[y:b,x:r]

    def evaluate(box):
        x,y,r,b=box
        mx,my=framing.maps(spec,size,box,grid)
        expected=framing.sample_windows(fetch,grid,mx,my,lambda:False,False)
        if profile!=target:
            expected[...,:3]=cms.cms_transform(
                np.ascontiguousarray(expected[...,:3]),profile,target,
                colorspace='RGB',outcolorspace='RGB',outdtype='uint16',
                intent=cms.CMS.INTENT.RELATIVE_COLORIMETRIC,flags=cms.CMS.FLAGS.NOOPTIMIZE)
        diff=cv2.absdiff(expected,output[y:b,x:r])
        return np.count_nonzero(diff[...,:3]),np.count_nonzero(diff[...,3]),int(diff.max())

    w,h=size
    boxes=[(x,y,min(w,x+512),min(h,y+512)) for y in range(0,h,512) for x in range(0,w,512)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        delta=np.asarray(list(pool.map(evaluate,boxes)))
    rgb,alpha=delta[:,:2].sum(0).tolist()
    return dict(size=size,rgb_diff=rgb,alpha_diff=alpha,max_diff=int(delta[:,2].max()))


def view(linear):
    a=linear[...,:3].clip(0,1)
    return np.where(a<=.0031308,a*12.92,1.055*a**(1/2.4)-.055)


def summary(a,b,mask):
    def lab(x):
        return cv2.cvtColor(x,cv2.COLOR_RGB2Lab)[mask]
    delta=np.linalg.norm(lab(a)-lab(b),axis=-1)
    bias=(a[mask]-b[mask]).mean(axis=0,dtype=np.float64)*255
    return dict(samples=len(delta),bias8=bias.tolist(),mean=float(delta.mean()),
                p50=float(np.median(delta)),p95=float(np.percentile(delta,95)),
                p99=float(np.percentile(delta,99)),max=float(delta.max()))


def screen(devices,src,after,data,output,target):
    result={}
    w,h=data['size']
    assert data['content']==list(after.content)
    for gpu in devices:
        for label,size,rect in [('grid',(w,h),(0,0,w,h)),
                                ('fractional',(1569,917),(-36.125,9.375,w*.875,h*.875))]:
            drag,stats=preview(gpu,src,after,data['spec'],data['wrap'],size,rect,data['content'])
            result[('warp_' if gpu.warp else 'gpu_')+label]=stats
            if gpu.warp or label!='grid':
                continue
            committed=gpu.read(linear=True).astype(np.float32)
            reduced=cv2.resize(output,(w,h),interpolation=cv2.INTER_AREA)
            full=enc._convert_rgb(reduced[...,:3],target,SRGB).astype(np.float32)/65535
            mask=(drag[...,3]>.999)&(committed[...,3]>.999)&(reduced[...,3]>65520)
            mask=cv2.erode(mask.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
            assert mask.sum()>w*h*.15
            a,b=view(drag),view(committed)
            result.update(drag_release=summary(a,b,mask),release_final=summary(b,full,mask),
                          drag_final=summary(a,full,mask))
            # Separately expose low-frequency color bias with the same filter
            # on both sides, excluding all mixed transparency pixels.
            def smooth(x):
                return cv2.GaussianBlur(x,(17,17),3)
            interior=cv2.erode(mask.astype('uint8'),np.ones((17,17),np.uint8)).astype(bool)
            result['smooth']=summary(smooth(b),smooth(full),interior)
            result['smooth_drag']=summary(smooth(a),smooth(full),interior)
    return result


def main(key,only):
    color_management.install(ROOT)
    group=json.loads((SUITE/(key+'.json')).read_bytes())
    doc=group['doc']
    pano,paths=originals(doc)
    assert len(paths)==8 and all(digest(p)==row['sha256'] for p,row in zip(paths,group['inputs'],strict=True))
    raw=Path(pano['geometry']).read_bytes()
    home=Path(json.loads((SUITE/('refined-'+key+'.json')).read_bytes()))
    src=TiffSource(home/'overview.tif')
    refined=(home/'geometry.mcs').read_bytes()
    assert dict(native29.head(raw),preview=None)==dict(native29.head(refined),preview=None)
    native29.load(refined,paths,(home/'overview.tif').read_bytes())
    assert src.framing_encoding==dict(srgb=2,p3=3,prophoto=4)[key],src.framing_encoding
    session=PreviewSession(ROOT/'.cache/color_management',SimpleNamespace(
        selected=proc.selected,verify=proc.verify,stamp=proc.stamp,check=lambda:None))
    devices=[Device(None,warp=flag) for flag in (False,True)]
    assert not devices[0].warp and devices[1].warp
    directory=SUITE/'final'
    directory.mkdir(exist_ok=True)
    try:
        for previous in sorted((SUITE/'records').glob(key+'-*.json')):
            file=previous
            if (key!='srgb' and '-srgb-' in file.name) or file.name.startswith('srgb-keep-'):
                if only and previous.name.split('-')[1] not in only:
                    continue
                file,=(SUITE/'precision').glob(previous.stem.rsplit('-',1)[0]+'-*.json')
            row=json.loads(file.read_bytes())
            case=row['case']
            if only and case!='base' and case not in only:
                continue
            p=row['panorama']
            assert row['geometry']==digest(Path(p['geometry'])) and row['preview']==digest(Path(p['path']))
            output=Path(row['file'])
            meta=export_plan.verify_output(output,row['options'],tuple(p['native']),paths[0])
            pixels,target=read(output,row['sha256'])
            assert pixels.dtype==np.uint16 and pixels.shape==(*p['native'][::-1],4)
            result=dict(sha256=row['sha256'],**meta)
            if case=='base':
                assert row['geometry']==digest(Path(pano['geometry']))
                base,profile=pixels,target
                contours,_=cv2.findContours((base[...,3]>0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                edge=np.concatenate(contours)[:,0,:]
                continue
            data=session.geometry(doc,CASES[case])
            spec=data['spec']
            assert framing.unpack(Path(p['geometry']).read_bytes())==(
                raw if file==previous else refined,spec)
            assert (profile==target)==(key=='srgb' or row['options']['color']=='source')
            after=TiffSource(home/case/'overview.tif')
            assert framing.unpack((home/case/'geometry.mcs').read_bytes())==(refined,spec)
            if file!=previous:
                assert np.array_equal(tifffile.imread(p['path']),tifffile.imread(home/case/'overview.tif'))
            result['boundary']=outline_report(edge,raw,spec,pixels,base.shape[1::-1])
            result['screen']=screen(devices,src,after,data,pixels,target)
            print(file.stem,result['screen']['drag_release'],result['screen']['release_final'],flush=True)
            prior=SUITE/'checks'/file.name
            if prior.is_file() and profile==target:
                checked=json.loads(prior.read_bytes())
                assert checked['sha256']==row['sha256']
                result.update({k:checked[k] for k in ('size','alpha_diff','rgb_diff','max_diff')})
            else:
                result.update(pixel_check(base,profile,spec,pixels,target))
            del pixels
            (directory/file.name).write_text(json.dumps(result,indent=2),encoding='utf8')
            print(file.stem,result['max_diff'],result['boundary']['missing'],flush=True)
            assert not result['max_diff'] and not result['boundary']['missing']
            assert result['screen']['drag_release']['p95']<1
            assert (result['boundary']['outside']>0)==(case=='tight')
            for k,v in result['screen'].items():
                if 'rgb' in v:
                    assert v['rgb']<.01 and v['alpha']<.01 and v['p999']<.004,(k,v)
    finally:
        for gpu in devices:
            gpu.close()


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
