"""Check the precision upgrade on exactly the same signed real-world models."""
from copy import deepcopy
from io import BytesIO
from base64 import b64decode
from uuid import uuid4
import sys
from pathlib import Path
from types import SimpleNamespace
import json
from verify_icc_pixels86 import (SUITE,ROOT,color_management,Device,TiffSource,PreviewSession,proc,CASES,
                                 screen,framing,originals,digest,read,np,cv2,tifffile,summary,SRGB,enc)
from meteor_align import native29
from PIL import Image
import panorama_overview
import processing_worker as worker
import panorama_source


def main(key):
    color_management.install(ROOT)
    doc=json.loads((SUITE/(key+'.json')).read_bytes())['doc']
    origin,paths=originals(doc)
    original=Path(origin['geometry']).read_bytes()
    raw,img=panorama_overview.rebuild(original,Path(origin['path']).read_bytes(),paths,lambda:False,print)
    a,b=[dict(native29.head(data),preview=None) for data in (original,raw)]
    assert a==b
    old=tifffile.imread(origin['path'])
    refined=tifffile.imread(BytesIO(img))
    assert np.array_equal(old[...,3],refined[...,3])
    levels=len(np.unique(refined[...,1]))
    assert levels>256
    home=SUITE/'refined'/(key+'-'+uuid4().hex[:8])
    home.mkdir(parents=True)
    image=home/'overview.tif'
    model=home/'geometry.mcs'
    image.write_bytes(img)
    model.write_bytes(raw)
    doc['pano']=dict(origin,**worker.describe(image),geometry=str(model),geometry_stamp=proc.stamp(model))
    ctx=SimpleNamespace(check=worker.check,verify=proc.verify,selected=proc.selected,stamp=proc.stamp,
        cancelled=worker.cancelled,space=worker.space,changed=proc.changed,progress=print,describe=worker.describe)
    devices=[Device(None,warp=flag) for flag in (False,True)]
    assert not devices[0].warp and devices[1].warp
    src=TiffSource(image)
    session=PreviewSession(ROOT/'.cache/color_management',ctx)
    try:
        for case,values in CASES.items():
            ctx.out=home/case
            ctx.out.mkdir()
            framed=deepcopy(doc)
            data=session.geometry(doc,values)
            panorama_source.frame(framed,ctx,values)
            p=framed['pano']
            assert framing.unpack(Path(p['geometry']).read_bytes())==(raw,data['spec'])
            after=TiffSource(Path(p['path']))
            proxy=session.frame(doc,values,1280)
            assert proxy['native']==p['native']
            cpu=np.asarray(Image.open(BytesIO(b64decode(proxy['image']))))
            with tifffile.TiffFile(p['path']) as tif:
                sample=tif.asarray()
                icc=tif.pages[0].tags[34675].value
            small=cv2.resize(sample,cpu.shape[1::-1],interpolation=cv2.INTER_AREA)
            mask=cv2.erode(((cpu[...,3]==255)&(small[...,3]==65535)).astype('uint8'),
                           np.ones((9,9),np.uint8)).astype(bool)
            display=enc._convert_rgb(small[...,:3],icc,SRGB).astype(np.float32)/65535
            fallback=summary(cpu[...,:3].astype(np.float32)/255,display,mask)
            records=list((SUITE/'records').glob(key+'-'+case+'-*.json'))
            assert len(records)==(2 if key!='srgb' and case=='tight' else 1)
            for file in records:
                row=json.loads(file.read_bytes())
                assert framing.unpack(Path(row['panorama']['geometry']).read_bytes())==(original,data['spec'])
                pixels,target=read(Path(row['file']),row['sha256'])
                stats=screen(devices,src,after,data,pixels,target)
                del pixels
                print(file.stem,levels,[(name,round(stats[name]['mean'],3),round(stats[name]['p95'],3))
                    for name in ('drag_release','release_final','smooth')],fallback['mean'],flush=True)
                result=dict(sha256=row['sha256'],model=a['model'],levels=levels,screen=stats,
                            fallback=fallback,overview=str(image),released=p['path'])
                (home/file.name).write_text(json.dumps(result,indent=2),encoding='utf8')
                for k,v in stats.items():
                    if 'rgb' in v:
                        assert v['rgb']<.01 and v['alpha']<.01 and v['p999']<.004,(k,v)
                assert stats['drag_release']['p95']<1
    finally:
        for dev in devices:dev.close()
    (SUITE/('refined-'+key+'.json')).write_text(json.dumps(str(home)),encoding='utf8')


if __name__=='__main__':
    main(sys.argv[1])
