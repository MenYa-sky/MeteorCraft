"""Local ICC acceptance. Native standalone jobs only, never write the originals."""
from pathlib import Path
import sys
import json
import os
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_combo85 import ROOT, CASES
from verify_full82 import configure, originals, lab, digest

SUITE = ROOT/'artifacts'/'color_management'
BUNDLE = ROOT/'dist'/'MeteorCraft-1.4.0-win64'/'payload'
PROFILES = ('prophoto','srgb','p3')


def prepare(source, key):
    import imagecodecs as codecs
    import tifffile
    import numpy as np
    from PyQt6.QtGui import QColorSpace as S

    base = Path(os.environ['SystemRoot'])/'System32/spool/drivers/color'
    icc = {'prophoto':(base/'ProPhoto.icm').read_bytes(),
           'srgb':(base/'sRGB Color Space Profile.icm').read_bytes(),
           'p3':bytes(S(S.NamedColorSpace.DisplayP3).iccProfile())}[key]
    assert S.fromIccProfile(icc).isValid()
    _, paths=originals(json.loads(source.read_bytes()))
    pins=json.loads((ROOT/'artifacts/full82/originals.json').read_bytes())
    folder=SUITE/'inputs'/key
    folder.mkdir(parents=True,exist_ok=True)
    files=[]
    for p in paths:
        assert digest(p)==pins[p.name][1]
        with tifffile.TiffFile(p) as tif:
            page=tif.pages[0]
            assert not tif.is_bigtiff and tif.byteorder=='<' and page.compression==1
            assert page.shape==(6000,4000,3) and page.dtype==np.uint16
            offset,=page.dataoffsets
            length,=page.databytecounts
            rgb=page.asarray()
            profile=page.tags[34675].value
        converted=codecs.cms_transform(rgb,profile,icc,colorspace='RGB',outcolorspace='RGB',
                     outdtype='uint16',intent=codecs.CMS.INTENT.RELATIVE_COLORIMETRIC)
        assert converted.shape==rgb.shape and converted.dtype==np.uint16 and converted.nbytes==length
        # Retain the camera and EXIF IFDs, including the lens information required
        # by the stitcher. The only writable handle is for a new test derivative.
        target=folder/p.name
        if not target.exists():
            with p.open('rb') as src,target.open('xb') as dst:
                dst.write(src.read(offset))
                dst.write(converted.tobytes())
                src.seek(offset+length)
                dst.write(src.read())
            with tifffile.TiffFile(target,mode='r+') as tif:
                tif.pages[0].tags[34675].overwrite(icc)
        with tifffile.TiffFile(target) as tif:
            assert tif.pages[0].tags[34675].value==icc
            assert np.array_equal(tif.pages[0].asarray(),converted)
        files.append(dict(path=str(target),sha256=digest(target)))
        print('verified',key,target.name,flush=True)
    return files


def job(proc,kind,doc,**opts):
    task=proc.Job(kind,doc,**opts)
    print(kind,task.id,flush=True)
    task.process.wait(timeout=480)
    return task.finish()


def solve(proc,source,key):
    files=prepare(source,key)
    doc=proc.fresh()
    doc['projection']='mercator'
    doc=job(proc,'scan',doc,role='pano',paths=[x['path'] for x in files],classify_images=False)
    assert len(doc['photos'])==8 and not doc['issues'],doc['issues']
    doc=job(proc,'stitch',doc)
    doc=job(proc,'adopt_preview',doc,allow_reset=True)
    pano, paths=originals(doc)
    assert list(map(str,paths))==[f['path'] for f in files] and pano['projection']=='mercator'
    print(key,pano['native'],pano['icc'],flush=True)
    with (SUITE/(key+'.json')).open('x',encoding='utf8') as out:
        json.dump(dict(doc=doc,inputs=files),out,ensure_ascii=False)


def export(proc,root,key,case,color,precision=False):
    group=json.loads((SUITE/(key+'.json')).read_bytes())
    doc=group['doc']
    pano,paths=originals(doc)
    assert all(digest(p)==row['sha256'] for p,row in zip(paths,group['inputs'],strict=True))
    if precision:
        from processing_worker import describe
        home=Path(json.loads((SUITE/('refined-'+key+'.json')).read_bytes()))
        geometry=home/'geometry.mcs'
        doc['pano']=dict(pano,**describe(home/'overview.tif'),geometry=str(geometry),
                         geometry_stamp=proc.stamp(geometry))
    if case!='base':
        doc=job(proc,'frame',doc,values=CASES[case])
        doc=job(proc,'adopt_preview',doc,allow_reset=True)
    pano,_=originals(doc)
    tag='-'.join((key,case,color,uuid4().hex[:9]))
    work=SUITE/'work'/tag
    dest=root/tag
    for p in (work,dest):p.mkdir(parents=True)
    assert work.stat().st_dev!=dest.stat().st_dev
    options=dict(percent=100,width=None,format='tiff',bits=16,color=color,acceleration='auto',
                 quality=95,background='#000000')
    result=lab(doc,options,work,dest)
    assert not list(work.iterdir()) and not list(dest.glob('*.partial')) and not result['retained_ready']
    result.update(key=key,case=case,panorama=pano,source_color=doc['photos'][0]['icc'],
                  geometry=digest(Path(pano['geometry'])),preview=digest(Path(pano['path'])))
    folder=SUITE/('precision' if precision else 'records')
    folder.mkdir(exist_ok=True)
    with (folder/(tag+'.json')).open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(tag,pano['native'],result.get('timings',{}).get('total_s'),flush=True)


if __name__=='__main__':
    source,root,key,*args=sys.argv[1:]
    assert key in PROFILES and Path(sys.executable).is_relative_to(BUNDLE)
    configure(ROOT/'.cache/color_management'/uuid4().hex)
    sys.path.insert(0,str(BUNDLE/'desktop'))
    import processing as proc
    assert proc.ENGINE==BUNDLE/'runtime'/'engine'
    if not args:solve(proc,Path(source),key)
    else:export(proc,Path(root),key,*args[:2],precision=args[2:]==['precision'])
