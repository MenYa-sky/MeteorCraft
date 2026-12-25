"""Target full-resolution CPFind at the weakest overlapping camera pairs."""
from .i18n import tr
from collections import Counter
from itertools import combinations
import io
import re
import subprocess

import numpy as np

from .hugin_geometry import run_stage, tool


def control_points(data):
    rows = []
    for line in data.splitlines():
        if not line.startswith(b'c '):
            continue
        fields = dict(re.findall(rb' ([nNxyXYt])([-+.\deE]+)', line))
        if fields.get(b't', b'0') == b'0':
            rows.append((int(fields[b'n']), int(fields[b'N']),
                         *(float(fields[key]) for key in (b'x', b'y', b'X', b'Y'))))
    return rows


def transform(pto, points, inverse=False):
    args = [tool('pano_trafo'), *(['-r'] if inverse else []), str(pto)]
    data = ''.join(f'{i} {x:.8f} {y:.8f}\n' for i, x, y in points)
    result = subprocess.run(args, cwd=pto.parent, input=data.encode(), capture_output=True, check=True)
    return np.loadtxt(io.BytesIO(result.stdout), ndmin=2)


def errors(pto, rows):
    pano = transform(pto, [(i, x, y) for i, j, x, y, u, v in rows])
    predicted = transform(pto, [(row[1], *xy) for row, xy in zip(rows, pano)], True)
    return np.linalg.norm(predicted - np.array([row[4:] for row in rows]), axis=1)


def weak_pairs(pto, count, size, rows):
    hits = Counter(tuple(sorted(row[:2])) for row in rows)
    w, h = size
    grid = [(x*w, y*h) for x in (.15, .5, .85) for y in (.15, .5, .85)]
    pano = transform(pto, [(i, x, y) for i in range(count) for x, y in grid])
    candidates = [pair for pair in combinations(range(count), 2) if hits[pair] < 8]
    if not candidates:
        return []
    xy = transform(pto, [(j, *point) for i, j in candidates
                         for point in pano[i*len(grid):(i+1)*len(grid)]], True)
    inside = ((xy > 0) & (xy < [w-1, h-1])).all(axis=1).reshape(-1, len(grid)).sum(axis=1)
    # Prefer overlap already confirmed by a few real features. A predicted
    # overlap alone often contains only dark sky or featureless foreground.
    ranked = sorted((not hits[pair], -int(n), hits[pair], pair)
                    for pair, n in zip(candidates, inside) if n >= 3)
    return [pair for _, _, _, pair in ranked[:3]]


def refine(pto, items, size, progress, cancelled):
    report = dict(accepted=False, pairs=[])
    coarse = pto.read_bytes()
    original = control_points(coarse)
    if not original or min(size) <= 2000:
        return None, report
    out = pto.parent

    def run(stage, name, args, frames):
        run_stage(stage, args, frames, out, out / (name + '.log'), progress, cancelled)

    try:
        additions = []
        holdout = []
        for i, j in weak_pairs(pto, len(items), size, original):
            pair = [items[i], items[j]]
            entry = dict(frames=[item['id'] for item in pair], added=0)
            report['pairs'].append(entry)
            stem = f'fine-{i}-{j}'
            source = out / (stem + '.pto')
            matched = out / (stem + '-matches.pto')
            run(tr('建立局部精匹配工程'), stem, [tool('pto_gen'), '-o', str(source),
                *[item['path'] for item in pair]], pair)
            run(tr('原尺寸核对重叠区域'), stem+'-match', [tool('cpfind'), '--fullscale',
                '--allpairs', '--keypath', str(out), '-o', str(matched), str(source)], pair)
            pair_ids = (i, j)
            points = [(pair_ids[a], pair_ids[b], x, y, u, v)
                      for a, b, x, y, u, v in control_points(matched.read_bytes())]
            if not points:
                continue
            eligible = [p for p, err in zip(points, errors(pto, points)) if err <= 32]
            known = [p[2:4] if p[0] == i else p[4:] for p in original if set(p[:2]) == {i, j}]
            fresh = []
            for p in eligible:
                xy = np.array(p[2:4] if p[0] == i else p[4:])
                if all(np.linalg.norm(xy-old) >= 48 for old in known):
                    known.append(xy)
                    fresh.append(p)
            if len(fresh) >= 6:
                check = fresh[::3]
                train = [point for index, point in enumerate(fresh) if index % 3]
                additions.extend(train)
                holdout.extend(check)
                entry.update(added=len(train), held_out=len(check))
        if not additions:
            return None, report
        seeded = out / 'fine-seeded.pto'
        candidate = out / 'refined.pto'
        extra = ''.join('c n%d N%d x%.6f y%.6f X%.6f Y%.6f t0\n' % p for p in additions)
        seeded.write_bytes(coarse + b'\n' + extra.encode())
        run(tr('精匹配相机求解'), 'fine-optimize', [tool('autooptimiser'), '-a', '-o',
            str(candidate), str(seeded)], items)
        run(tr('检查精匹配连通性'), 'fine-check', [tool('checkpto'), str(candidate)], items)
        for label, sample in [('original', original), ('held_out', holdout)]:
            distances = [errors(path, sample) for path in (pto, candidate)]
            before, after = [np.percentile(values, [50, 95]) for values in distances]
            report[label] = dict(before=before.tolist(), after=after.tolist())
            if not np.all(after <= before + (0.5 if label == 'original' else 0.0)):
                return None, report
            if label == 'held_out':
                for pair in set(point[:2] for point in sample):
                    mask = [point[:2] == pair for point in sample]
                    local_before, local_after = [np.median(values[mask]) for values in distances]
                    if local_after > local_before + 0.5:
                        return None, report
        return candidate, report
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, InterruptedError):
            raise
        report['retained_coarse'] = str(exc)
        return None, report
