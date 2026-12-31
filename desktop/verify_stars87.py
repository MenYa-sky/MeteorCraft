"""Real-project replay, comparing each displayed pixel to the matching full export."""
from verify_icc_pixels86 import (
    ROOT, SUITE, CASES, framing, proc, read, digest, screen, summary,
    color_management, np, cv2, tifffile, Device, TiffSource, PreviewSession, originals,
    enc, SRGB, view,
)
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json,sys
import processing_worker as worker
import panorama_source
from verify_frame_pixels84 import native29
from time import perf_counter
from processing_worker import describe
import panorama_overview,panorama_detail
color_management.install(ROOT)
R=ROOT/'artifacts/stars87/final'


def source(k):
    if k=='adobe':
        d=load(ROOT/'.cache/stage82/framed.json')
        o=d['base']['adopted_pano']
        d['pano']=d['base']['adopted_pano']=o.get('frame_origin') or o
        return d
    return load(SUITE/(k+'.json'))['doc']

def load(path):
    return json.loads(path.read_bytes())


def gates(row):
    stats=row['screen']
    for sample in ('gpu_grid','gpu_fractional','warp_grid','warp_fractional'):
        assert max(stats[sample]['rgb'],stats[sample]['alpha'])<.01
        assert stats[sample]['p999']<.004
    assert stats['drag_release']['max']<1
    for pair in ('release_final','drag_final'):
        assert stats[pair]['p95']<1 and stats[pair]['max']<15
    assert row['peak']['above10']/row['peak']['valid']<.00001


def cpu(key):
    """Exercise software-only preview and commit without calling D3D11."""
    from unittest.mock import patch
    from base64 import b64decode
    from io import BytesIO
    from PIL import Image
    home=R/key
    doc=load(home/'source.json')['doc']
    ctx=SimpleNamespace(check=worker.check,verify=proc.verify,selected=proc.selected,stamp=proc.stamp,
        cancelled=worker.cancelled,space=worker.space,changed=proc.changed,progress=print,describe=worker.describe,
        out=home/'cpu')
    ctx.out.mkdir(exist_ok=True)
    preview=PreviewSession(ROOT/'.cache/stars87',ctx).frame(doc,CASES['tight'],1024)
    drag=np.asarray(Image.open(BytesIO(b64decode(preview['image']))))
    with patch.object(panorama_detail,'resolve',return_value=None):
        panorama_source.frame(doc,ctx,CASES['tight'])
    out=tifffile.imread(doc['pano']['path'])
    ref=tifffile.imread(home/'checked/tight/overview.tif')
    assert np.array_equal(out[...,3],ref[...,3])
    with tifffile.TiffFile(doc['pano']['path']) as tif:
        icc=tif.pages[0].tags[34675].value
    a,b=[enc._convert_rgb(x[...,:3],icc,SRGB).astype(np.float32)/65535 for x in (out,ref)]
    valid=cv2.erode((ref[...,3]>65520).astype('uint8'),np.ones((5,5),np.uint8))
    size=drag.shape[1::-1]
    mask=(drag[...,3]==255)&(cv2.resize(valid,size,interpolation=cv2.INTER_AREA)>0)
    stats=dict(commit_gpu=summary(a,b,valid>0),drag_commit=summary(
        drag[...,:3].astype(np.float32)/255,cv2.resize(a,size,interpolation=cv2.INTER_AREA),mask))
    print(key,stats,flush=True)
    (ctx.out/'comparison.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    assert stats['commit_gpu']['p95']<1 and stats['drag_commit']['p95']<3


def register_delivery(key):
    from verify_combo_pixels85 import register,preview
    home=R/key
    final=load(home/'tight/delivery.json')
    reference=load(home/'checked/tight/stats.json')['srgb']
    assert final['same_pixels'] and final['before']==reference['sha256']
    pixels,icc=read(Path(final['file']),final['sha256'])
    src=TiffSource(home/'overview.tif')
    after=TiffSource(home/'checked/tight/overview.tif')
    spec=framing.unpack((home/'checked/tight/geometry.mcs').read_bytes())[1]
    size=(after.width,after.height)
    device=Device(None)
    try:
        drag,_=preview(device,src,after,spec,False,size,(0,0,*size),list(after.content))
        result=register(drag,pixels)
        point=peaks(device,after,pixels,icc,key)
        assert abs(point['worst']-reference['peak']['worst'])<.01
        assert result['alpha_beyond_two']==0 and result['matches']>=100 and result['p95']<.5
        (home/'registration.json').write_text(json.dumps(dict(result,peak=point),indent=2),encoding='utf8')
        print(key,result,flush=True)
    finally:
        device.close()


def build(k):
    folder=R/k
    folder.mkdir(parents=True)
    doc=source(k)
    p,paths=originals(doc)
    assert len(paths)==8
    if k!='adobe':
        assert all(digest(path)==item['sha256'] for path,item in
                   zip(paths,load(SUITE/(k+'.json'))['inputs'],strict=True))
    old=Path(p['geometry']).read_bytes()
    start=perf_counter()
    new,img=panorama_overview.rebuild(old,Path(p['path']).read_bytes(),paths,lambda:False,print)
    elapsed=perf_counter()-start
    assert dict(native29.head(new),preview=None)==dict(native29.head(old),preview=None)
    f,g=folder/'overview.tif',folder/'geometry.mcs'
    f.write_bytes(img)
    g.write_bytes(new)
    assert TiffSource(f).framing_overview.detail
    doc['pano']=dict(p,**describe(f),geometry=str(g),geometry_stamp=proc.stamp(g))
    (folder/'source.json').write_text(json.dumps(dict(doc=doc,seconds=elapsed)),encoding='utf8')


def records(key,case):
    if key=='adobe':
        entry,=(ROOT/'artifacts/combo85/records').glob('fast-'+case+'-*.json')
        yield load(entry)
        return
    for file in sorted((SUITE/'final').glob(key+'-'+case+'-*.json')):
        record=load(next(f for f in (SUITE/'precision'/file.name,SUITE/'records'/file.name) if f.is_file()))
        checks=load(file)
        assert record['sha256']==checks['sha256'] and not checks['max_diff']
        yield record


def peaks(dev,after,full,icc,key):
    actual=dev.read(linear=True).astype(np.float32)
    size=(after.width,after.height)
    small=cv2.resize(full,size,interpolation=cv2.INTER_AREA)
    mask=cv2.erode(((small[...,3]>65520)&(actual[...,3]>.999)).astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
    target=enc._convert_rgb(small[...,:3],icc,SRGB).astype(np.float32)/65535
    a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2Lab) for x in (view(actual),target)]
    delta=np.linalg.norm(a-b,axis=2)*mask
    y,x=np.unravel_index(delta.argmax(),delta.shape)
    result=dict(x=int(x),y=int(y),worst=float(delta[y,x]),above10=int((delta>10).sum()),valid=int(mask.sum()))
    if key!='adobe':
        old=load(SUITE/'peaks.json')[key]
        x,y=old['x'],old['y']
        result.update(previous=old['peak'],now=float(delta[y,x]),L=[float(t[y,x,0]) for t in (a,b)])
    return result


def check(key,only):
    home=R/key
    doc=load(home/'source.json')['doc']
    old,paths=originals(source(key))
    raw=(home/'geometry.mcs').read_bytes()
    assert dict(native29.head(raw),preview=None)==dict(native29.head(Path(old['geometry']).read_bytes()),preview=None)
    native29.load(raw,paths,(home/'overview.tif').read_bytes())
    ctx=SimpleNamespace(check=worker.check,verify=proc.verify,selected=proc.selected,stamp=proc.stamp,
        cancelled=worker.cancelled,space=worker.space,changed=proc.changed,progress=print,describe=worker.describe)
    devices=[Device(None,warp=flag) for flag in (False,True)]
    assert not devices[0].warp and devices[1].warp
    src=TiffSource(home/'overview.tif')
    session=PreviewSession(ROOT/'.cache/stars87',ctx)
    try:
        for case in only or ('tight','keep','reverse','edge'):
            values=CASES[case]
            ctx.out=home/'checked'/case
            ctx.out.mkdir(exist_ok=True,parents=True)
            framed=deepcopy(doc)
            data=session.geometry(doc,values)
            start=perf_counter()
            panorama_source.frame(framed,ctx,values)
            elapsed=perf_counter()-start
            p=framed['pano']
            assert framing.unpack(Path(p['geometry']).read_bytes())==(raw,data['spec'])
            prior=home/case/'framed.json'
            if prior.exists():
                previous=load(prior)['pano']
                assert p['footprints']==previous['footprints']
                assert digest(Path(p['geometry']))==digest(Path(previous['geometry']))
            after=TiffSource(Path(p['path']))
            report={}
            for row in records(key,case):
                name=row['options']['color']
                if key=='adobe':
                    assert data['spec']==row['spec']
                    old_file=Path(row['preview'])
                else:
                    assert data['spec']==framing.unpack(Path(row['panorama']['geometry']).read_bytes())[1]
                    old_file=Path(json.loads((SUITE/('refined-'+key+'.json')).read_bytes()))/case/'overview.tif'
                assert np.array_equal(tifffile.imread(p['path'])[...,3],tifffile.imread(old_file)[...,3])
                pixels,target=read(Path(row['file']),row['sha256'])
                assert pixels.dtype==np.uint16 and pixels.shape==(*p['native'][::-1],4)
                stats=screen(devices,src,after,data,pixels,target)
                rect=(0,0,after.width,after.height)
                devices[0].begin(*rect[2:])
                devices[0].layer(after.uid,after.overview,rect,rect)
                info=peaks(devices[0],after,pixels,target,key if case=='tight' and name=='srgb' else 'adobe')
                del pixels
                report[name]=dict(sha256=row['sha256'],file=row['file'],seconds=elapsed,
                       native=p['native'],screen=stats,peak=info)
                print(key,case,name,round(elapsed,3),info,stats['gpu_grid'],flush=True)
            assert report
            for row in report.values():
                gates(row)
            (ctx.out/'stats.json').write_text(json.dumps(report,indent=2),encoding='utf8')
            (ctx.out/'framed.json').write_text(json.dumps(framed,ensure_ascii=False),encoding='utf8')
    finally:
        for dev in devices:dev.close()


if __name__=='__main__':
    for k in sys.argv[1:]:
        if not (R/k/'source.json').exists():
            build(k)
        check(k,[])
