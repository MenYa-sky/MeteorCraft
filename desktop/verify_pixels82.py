"""Full-frame acceptance companion to verify_full82. Use only on local test receipts."""
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import warnings

import numpy as np
from PIL import Image, ImageCms
import tifffile

from verify_full82 import CASES, ROOT, digest


def require(test, message):
    if not test:
        raise ValueError(message)


def decode(record):
    path = Path(record['file'])
    options = record['options']
    fmt = options['format']
    require(path.stat().st_size == record['bytes'] and digest(path) == record['sha256'], path)
    width, height = record['native']
    require(width * height <= 170_000_000 and options['percent'] == 100 and not options['width'], 'Not full size')
    if fmt == 'tiff':
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            require(len(tif.pages) == 1 and page.compression.name == 'LZW' and
                    [s.name for s in page.extrasamples] == ['UNASSALPHA'] and
                    page.shape == (height, width, 4) and page.photometric.name == 'RGB', path)
            pixels = page.asarray(maxworkers=3)
            icc = page.tags.valueof(34675)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', Image.DecompressionBombWarning)
            with Image.open(path) as image:
                require(image.size == (width, height) and image.format == fmt.upper() and
                        image.mode == ('RGBA' if fmt == 'png' else 'RGB'), path)
                icc = image.info['icc_profile']
                pixels = np.asarray(image)
        if fmt == 'png':
            with path.open('rb') as stream:
                require(stream.read(26)[24:26] == b'\x08\x06', path)
        else:
            expected = np.array(list(bytes.fromhex(options['background'][1:])))
            require(np.max(np.abs(pixels[0, 0] - expected)) <= 3, 'JPEG matte')
    require(pixels.dtype == np.dtype('uint' + str(options['bits'])), path)
    name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    if options['color'] == 'srgb':
        require(name in ('sRGB built-in', 'sRGB IEC61966-2.1'), name)
    else:
        require(sha256(icc).hexdigest() == 'e5f6ffb83b6d3491301dd750975684cc5cc2a1951c994a14b08cfdaa0d75a041', name)
    result = dict(profile=name, icc=sha256(icc).hexdigest(), icc_no_date=sha256(icc[:24] + icc[36:]).hexdigest(),
                  pixels=sha256(pixels).hexdigest(), corner=pixels[0, 0].tolist(), shape=list(pixels.shape))
    if pixels.shape[2] == 4:
        a = sha256()
        empty = opaque = 0
        for start in range(0, height, 128):
            alpha = np.ascontiguousarray(pixels[start:start+128, :, 3])
            a.update(alpha)
            empty += np.count_nonzero(alpha == 0)
            opaque += np.count_nonzero(alpha == np.iinfo(alpha.dtype).max)
        require(empty > 0 and opaque > 0, 'Missing transparent or opaque area')
        result.update(alpha=a.hexdigest(), empty=empty, opaque=opaque)
    return pixels, result


def pair(left, right):
    for key in ('sources', 'geometry', 'native'):
        require(left[key] == right[key], key)
    require(len(left['sources']) == 8, 'Eight frames required')
    require(left['options'] == dict(right['options'], acceleration=left['options']['acceleration']), 'Settings')
    if left['case'] == right['case']:
        require(left['options'] == right['options'], 'Acceleration')
    a, am = decode(left)
    b, bm = decode(right)
    require(am['icc_no_date'] == bm['icc_no_date'], 'ICC')
    changed = maximum = 0
    for y in range(0, len(a), 128):
        diff = np.abs(a[y:y+128].astype(np.int32) - b[y:y+128])
        maximum = max(maximum, int(diff.max()))
        changed += np.count_nonzero(np.any(diff, axis=2))
    return dict(left=left['file'], right=right['file'], first=am, second=bm,
                files_equal=left['sha256'] == right['sha256'], changed=changed, max_error=maximum)


def compare(folder, baseline, candidate, cases):
    records = {}
    def load(version, case):
        if (version, case) not in records:
            # Each successful export creates an immutable receipt. Compare the
            # newest completed pair when rerunning an individual case.
            path = max((folder / 'records').glob(f'{version}-{case}-*.json'),
                       key=lambda p: p.stat().st_mtime_ns)
            r = json.loads(path.read_bytes())
            if case in ('auto16', 'cpu16'):
                text = str(r.get('log', r['progress']))
                device = 'NVIDIA GeForce RTX 5070 Ti' if case == 'auto16' else 'CPU'
                require(re.search(r'色彩转换：' + device + r' 636 块', text), f'{version} {case} backend')
            records[version, case] = r
        return records[version, case]
    output = {}
    for case in cases:
        output[case] = pair(load(baseline, case), load(candidate, case))
        print(case, output[case]['changed'], output[case]['max_error'], flush=True)
    if {'auto16', 'cpu16'} <= set(cases):
        for version in (baseline, candidate):
            output[version] = pair(load(version, 'auto16'), load(version, 'cpu16'))
            print(version, output[version]['changed'], output[version]['max_error'], flush=True)
    if {'auto16', 'source16'} <= set(cases):
        require(output['auto16']['first']['alpha'] == output['source16']['first']['alpha'], 'Alpha drift')
    import uuid
    receipt = folder / f'pixels-{baseline}-{candidate}-{uuid.uuid4().hex[:8]}.json'
    with receipt.open('x', encoding='utf8') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
    print(receipt)
    require(all(not row['changed'] for row in output.values()), 'Pixel differences')


if __name__ == '__main__':
    baseline, candidate, *cases = sys.argv[1:]
    import os
    suite = 'speed83' if os.environ.get('MC_ACCEPTANCE_DIR') == 'speed83' else 'full82'
    compare(ROOT / 'artifacts' / suite, baseline, candidate, cases or list(CASES))
