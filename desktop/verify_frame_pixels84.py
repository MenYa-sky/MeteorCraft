"""Recompute full TIFFs from the verified unframed 1.3.1 source, without the export adapter."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys

from verify_frame84 import ROOT, BASE, SUITE, CASES, digest, originals

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', OPENCV_OPENCL_CACHE_ENABLE='0')
if os.name == 'nt':
    import ctypes
    ctypes.WinDLL('msvcp140.dll', winmode=0x0200 | 0x0800)
sys.path[:0] = [str(BASE/'src'), str(BASE)]
import cv2
import numpy as np
import tifffile
from meteor_align import desktop_framing as framing, native29, panorama_encoding as enc
import local_chart
import export_plan


def read(path, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError('File changed ' + path.name)
    with tifffile.TiffFile(path) as tif:
        return tif.asarray(maxworkers=4), tif.pages[0].tags[34675].value


def outline_report(edge, raw, spec, pixels, grid):
    """Track both ends of the real native Alpha contour, separately from color checks."""
    h, w = pixels.shape[:2]
    step, origin = native29.grid(raw, grid)
    points = edge * step + origin
    target = framing.resize_chart(spec['target'], (w,h))
    xy = local_chart.present(points, dict(spec, target=target))
    rounded = np.rint(xy).astype(int)
    inside = ((rounded >= 0) & (rounded < (w,h))).all(axis=1)
    x, y = rounded[inside].T
    covered = np.zeros(x.size, bool)
    for j in (-1,0,1):
        for i in (-1,0,1):
            covered |= pixels[(y+j).clip(0,h-1),(x+i).clip(0,w-1),3] > 0
    tips = []
    for k in (points[:,0].argmin(), points[:,0].argmax()):
        x,y = rounded[k].tolist()
        distance = None
        if inside[k]:
            sx,sy = framing.maps(spec,(w,h),(x,y,x+1,y+1),grid)
            distance = float(np.linalg.norm([sx.item()-edge[k,0], sy.item()-edge[k,1]]))
        tips.append(dict(source=edge[k].tolist(), dest=[x,y], error_px=distance))
    return dict(count=len(edge), outside=int((~inside).sum()), missing=int((~covered).sum()), tips=tips)


def compare(case, version, base, profile, edge, geometry, paths, *, suite=SUITE, cases=CASES):
    entry, = (suite/'records').glob(f'{version}-{case}-*.json')
    record = json.loads(entry.read_bytes())
    spec = record['spec']
    size = tuple(record['native'])
    output = Path(record['file'])
    grid = base.shape[1::-1]
    assert framing.raw_size(spec, size) == grid
    file = Path(record['geometry_file'])
    assert digest(file) == record['geometry']
    assert framing.unpack(file.read_bytes()) == (geometry, spec)
    assert [p.name for p in paths] == record['sources']
    assert all(spec['values'][key] == value for key,value in cases[case].items())
    assert bool(spec.get('continuous')) == (version == 'fast')
    meta = export_plan.verify_output(output, record['options'], size, paths[0])
    pixels, target = read(output,record['sha256'])
    boundary = outline_report(edge, geometry, spec, pixels, grid)
    print(entry.stem, boundary, flush=True)
    def fetch(box):
        l,t,r,b = box
        return base[t:b,l:r]

    def evaluate(box):
        x,y,r,b = box
        mx,my = framing.maps(spec,size,box,grid)
        expected = framing.sample_windows(fetch,grid,mx,my,lambda:False,False)
        expected[...,:3] = enc._convert_rgb(expected[...,:3],profile,target)
        actual = pixels[y:b,x:r]
        diff = cv2.absdiff(expected, actual)
        return (np.count_nonzero(actual[...,3]), np.count_nonzero(diff[...,3]),
                np.count_nonzero(np.any(diff[:,:,:3],axis=2)), int(diff.max()))
    w,h = size
    boxes = [(x,y,min(w,x+512),min(h,y+512)) for y in range(0,h,512) for x in range(0,w,512)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        delta = np.asarray(list(pool.map(evaluate,boxes)))
    valid, alpha, rgb = delta[:,:3].sum(0).tolist()
    result = dict(name=entry.stem, size=size, valid=valid, alpha_diff=alpha, rgb_diff=rgb,
                  max_diff=int(delta[:,3].max()), boundary=boundary, sha256=record['sha256'], **meta)
    directory = suite/'checks'
    directory.mkdir(exist_ok=True)
    (directory/(entry.stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    print(entry.stem,valid,alpha,rgb,result['max_diff'],flush=True)
    return result


def compare_matching_grids(case):
    pair = [json.loads(next((SUITE/'records').glob(f'{v}-{case}-*.json')).read_bytes())
            for v in ('ref','fast')]
    a,b = pair
    if a['native'] != b['native']:
        return
    for key in ('size','center','scale','axes','pose'):
        assert a['spec']['target'][key] == b['spec']['target'][key]
    ref, fast = [tifffile.imread(d['file'],maxworkers=3) for d in pair]
    rgb = alpha = both = absolute = maximum = 0
    for y in range(0,len(ref),128):
        r,f = ref[y:y+128],fast[y:y+128]
        covered = (r[...,3]>0) & (f[...,3]>0)
        delta = cv2.absdiff(r,f)
        alpha += int(np.count_nonzero(delta[...,3]))
        diff = delta[covered,:3]
        if len(diff):
            both += len(diff)
            absolute += int(diff.sum())
            maximum = max(maximum,int(diff.max()))
            rgb += int(np.count_nonzero(diff.any(axis=1)))
    report = dict(overlap=both,alpha_changed=alpha,rgb_changed_overlap=rgb,
                  mean_abs_rgb_overlap=absolute/(both*3),max_rgb_overlap=maximum)
    print(case,report,flush=True)
    (SUITE/('pair-'+case+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')


def main():
    source = json.loads(Path(sys.argv[1]).read_bytes())
    pano, paths = originals(source)
    raw = Path(pano['geometry']).read_bytes()
    src, = (ROOT/'artifacts'/'speed83'/'records').glob('ref83-source16-*.json')
    baseline = json.loads(src.read_bytes())
    assert baseline['geometry'] == digest(Path(pano['geometry']))
    assert baseline['sources'] == [p.name for p in paths]
    assert baseline['options']['color'] == 'source' and baseline['options']['bits'] == 16
    assert baseline['sha256'] == '3ae9caefbb0d821c96146e2db918e552c14862200845099e199acbbca9e39d88'
    base, profile = read(Path(baseline['file']),baseline['sha256'])
    assert base.shape == (10164,15640,4) and base.dtype == np.uint16
    assert not local_chart.stitch._composition_parts(raw)[-1]
    contour, _ = cv2.findContours((base[...,3] > 0).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    edge = np.concatenate(contour)[:,0,:]
    errors = []
    for case in sys.argv[2:] or CASES:
        for version in ('fast','ref'):
            result = compare(case,version,base,profile,edge,raw,paths)
            boundary = result['boundary']
            if result['max_diff'] or (version == 'fast' and case != 'crop' and
                    (boundary['outside'] or boundary['missing'] or
                     any(t['error_px'] > 1.5 for t in boundary['tips']))):
                errors.append(result['name'])
        compare_matching_grids(case)
    if errors:
        raise ValueError(errors)


if __name__ == '__main__':
    main()
