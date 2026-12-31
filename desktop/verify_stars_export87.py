"""Use the standalone app to publish and compare full-size tight crops."""
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_icc86 import ROOT,BUNDLE,job,configure,lab,digest


def run(key):
    import shutil,ctypes
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    configure(ROOT/'.cache/stars87'/uuid4().hex)
    sys.path.insert(0,str(BUNDLE/'desktop'))
    import processing as proc
    import numpy as np
    import tifffile
    assert proc.ENGINE==BUNDLE/'runtime/engine'
    parent=ROOT/'artifacts/stars87/final'/key/'tight'
    checked=parent.parent/'checked'/parent.name
    parent.mkdir(parents=True,exist_ok=True)
    source=json.loads((checked/'framed.json').read_bytes())
    folder=proc.STORE/'runs'/uuid4().hex
    folder.mkdir()
    doc=proc.fresh()
    doc['pano']=source['pano']
    doc['photos']=[p for p in source['photos'] if p['role']=='pano']
    for row in doc['photos']:
        if 'thumb' in row:row['thumb']=str(shutil.copy2(row['thumb'],folder))
    for sub,row in [('current',doc['pano']),('original',doc['pano']['frame_origin'])]:
        (folder/sub).mkdir()
        for field,signature in [('path','stamp'),('geometry','geometry_stamp')]:
            row[field]=str(shutil.copy2(row[field],folder/sub))
            row[signature]=proc.stamp(row[field])
    proc.validate(doc)
    (parent/'input.json').write_text(json.dumps(doc),encoding='utf8')
    ref=json.loads((checked/'stats.json').read_bytes())['srgb']
    doc=job(proc,'adopt_preview',doc,allow_reset=True)
    options=dict(percent=100,width=None,format='tiff',bits=16,color='srgb',acceleration='auto',
                 quality=95,background='#000000')
    work=parent/'work'
    work.mkdir(exist_ok=True)
    result=lab(doc,options,work,parent)
    assert not list(work.iterdir()) and not result['retained_ready']
    assert digest(Path(ref['file']))==ref['sha256']
    with tifffile.TiffFile(ref['file']) as old,tifffile.TiffFile(result['file']) as new:
        a,b=old.pages[0],new.pages[0]
        assert a.shape==b.shape==(*ref['native'][::-1],4) and a.dtype==b.dtype==np.uint16
        assert a.extrasamples==b.extrasamples==(2,)
        first,second=[t.tags[34675].value for t in (a,b)]
        # A generated sRGB profile may have a new creation date.
        assert first[:24]+first[36:]==second[:24]+second[36:]
        assert np.array_equal(a.asarray(maxworkers=3),b.asarray(maxworkers=3))
    result.update(before=ref['sha256'],same_pixels=True)
    (parent/'delivery.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('verified',key,ref['native'])


if __name__=='__main__':
    run(sys.argv[1])
