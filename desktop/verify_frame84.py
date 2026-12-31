"""Generate each application's own composition and export from the same eight original TIFFs."""
from pathlib import Path
import sys
import os
import json
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_full82 import configure, reference, lab, originals, digest, ROOT, BASE

SUITE = ROOT / 'artifacts' / 'frame84'
CASES = dict(yaw=dict(yaw=4.), rotate=dict(rotation=7.), pitch=dict(pitch=3.),
             roll=dict(roll=-4.), zoom=dict(zoom=.95),
             crop=dict(left=3., right=5., top=4., bottom=7.))


def frame(doc, case, folder, version, cases=CASES):
    pano, paths = originals(doc)
    if len(paths) != 8 or pano['native'] != [15640, 10164]:
        raise ValueError('Unexpected source')
    raw = Path(pano['geometry']).read_bytes()
    if version == 'ref':
        sys.path[:0] = [str(BASE/'src'), str(BASE)]
        import tifffile
        from meteor_align import desktop_framing as framing
        outline = framing.outline(tifffile.imread(pano['path'])[..., 3])
        spec = framing.make_spec(raw, pano['native'], outline, dict(framing.DEFAULT, **cases[case]))
        path = folder / 'frame.mcs'
        path.write_bytes(framing.pack(raw, spec))
        stat = path.stat()
        doc['base']['adopted_pano'] = dict(pano, native=spec['native'], geometry=str(path),
                                           geometry_stamp=[str(path), stat.st_size, stat.st_mtime_ns])
    else:
        bundle = ROOT/'dist'/'MeteorCraft-1.4.0-win64'/'payload'
        sys.path.insert(0, str(bundle/'desktop'))
        import processing as p
        if p.ENGINE != bundle/'runtime'/'engine' or not Path(sys.executable).is_relative_to(bundle):
            raise ValueError('Run with the packaged interpreter')
        doc = p.adopted_doc(doc)
        doc['width'] = 0
        for kind, options in [('frame', dict(values=cases[case])), ('adopt_preview', dict(allow_reset=True))]:
            job = p.Job(kind, doc, **options)
            print(kind, job.id, flush=True)
            job.process.wait(timeout=150)
            doc = job.finish()
        path = Path(doc['base']['adopted_pano']['geometry'])
        spec = json.loads(path.read_bytes().split(b'# meteorcraft-local-frame-v1 ')[-1])
        if not spec.get('continuous'):
            raise ValueError('Missing open chart')
    if not path.read_bytes().startswith(raw):
        raise ValueError('Different base geometry')
    return doc, spec


def run(source, root, version, case, *, suite=SUITE, cases=CASES):
    task = version+'-'+case+'-'+uuid4().hex[:10]
    config = ROOT/'.cache'/suite.name/task
    configure(config)
    os.environ['MC_EXPORT_PROFILE'] = '1'
    folder = suite/'inputs'/task
    folder.mkdir(parents=True)
    work = suite/'work'/task
    work.mkdir(parents=True)
    directory = root/task
    directory.mkdir(parents=True)
    if work.stat().st_dev == directory.stat().st_dev:
        raise ValueError('Expected separate volumes')
    doc, spec = frame(json.loads(source.read_bytes()), case, folder, version, cases)
    pano, paths = originals(doc)
    print(task, spec['native'], flush=True)
    settings = dict(percent=100, width=None, format='tiff', bits=16, color='srgb',
                    acceleration='auto', quality=95, background='#000000')
    function = reference if version == 'ref' else lab
    result = function(doc, settings, work, directory)
    output = Path(result['file'])
    if list(work.iterdir()) or list(directory.glob('*.partial')) or result.get('retained_ready'):
        raise ValueError('Unreleased stage')
    result.update(case=case, version=version, geometry=digest(Path(pano['geometry'])),
                  geometry_file=pano['geometry'], native=spec['native'], spec=spec,
                  sources=[p.name for p in paths], bytes=output.stat().st_size,
                  sha256=result.get('sha256') or digest(output))
    result.update(preview=pano['path'], preview_sha256=digest(Path(pano['path'])))
    receipts = suite/'records'
    receipts.mkdir(exist_ok=True)
    with (receipts/(task+'.json')).open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, default=str)
    print(task, result['timings'], flush=True)


def direct_check(root, case):
    """Repeat the identical adopted grid through the menu, forcing the disk path."""
    from unittest.mock import patch
    bundle = ROOT/'dist'/'MeteorCraft-1.4.0-win64'/'payload'
    sys.path.insert(0, str(bundle/'desktop'))
    import processing as p
    import preferences
    if p.ENGINE != bundle/'runtime'/'engine' or not Path(sys.executable).is_relative_to(bundle):
        raise ValueError('Run with the packaged interpreter')
    previous, = (SUITE/'records').glob('fast-'+case+'-*.json')
    result = json.loads(previous.read_bytes())
    request = json.loads((p.WORK/result['job']/'request.json').read_bytes())
    doc = p.adopted_doc(request['doc'])
    assert digest(Path(doc['pano']['geometry'])) == result['geometry']
    tag = 'direct-'+case+'-'+uuid4().hex[:10]
    configure(ROOT/'.cache'/'frame84'/tag)
    os.environ['MC_EXPORT_PROFILE'] = '1'
    folder = root/tag
    folder.mkdir()
    with patch.object(preferences,'read',return_value=dict(preferences.read(),performance_mode='eco')):
        job = p.Job('pano_export',doc,destination=folder,options=result['options'])
    print(tag,job.id,flush=True)
    job.process.wait(timeout=480)
    record = job.finish()['pano_export']
    item, = record['files']
    path = Path(record['directory'])/item['path']
    timings = json.loads((job.folder/'encoding.json').read_bytes())
    assert timings['ram_bytes'] == 0 and record['size'] == result['native']
    assert digest(path) == item['sha256']
    import tifffile
    import numpy as np
    expected = tifffile.imread(result['file'],maxworkers=2)
    actual = tifffile.imread(path,maxworkers=2)
    assert np.array_equal(expected,actual)
    saved = dict(file=str(path),sha256=item['sha256'],job=job.id,source=previous.name,
                 byte_equal=item['sha256']==result['sha256'],pixels_equal=True,timings=timings)
    with (SUITE/(tag+'.json')).open('x',encoding='utf8') as stream:
        json.dump(saved,stream,ensure_ascii=False,indent=2)
    print(saved,flush=True)


if __name__ == '__main__':
    src, root, version, case = sys.argv[1:]
    if version == 'direct':
        direct_check(Path(root).resolve(strict=True),case)
    else:
        run(Path(src).resolve(strict=True), Path(root).absolute(), version, case)
