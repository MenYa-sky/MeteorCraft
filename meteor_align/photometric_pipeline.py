"""Fixed sky-sample photometry, independent of display projection and cropping."""
from .i18n import tr
from pathlib import Path
import numpy as np
import cv2
from .project import signature
from .reuse_cache import ReuseCache, fingerprint
from .local_checkpoint import file_hash
from .photometric_fit import fit


def sample_points(image,points):
    """Bounded remap rows; OpenCV uses signed 16-bit destination dimensions."""
    q=np.asarray(points,np.float32)
    return np.concatenate([cv2.remap(image,p[:,0,None],p[:,1,None],cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT).reshape(len(p),-1) for p in np.array_split(q,max(1,int(np.ceil(len(q)/16000))))])


def relative_sky_mask(probability, item):
    from .local_matte import sky_matte

    trustworthy = (probability >= .95) & (sky_matte(probability, item, wide=True) <= .001)
    # Leave sky near uncertain pixels and silhouettes at its original color.
    safe = cv2.erode(trustworthy.astype(np.uint8), np.ones((11, 11), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    core = cv2.erode(safe, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.GaussianBlur(core.astype(np.float32), (9, 9), 2.) * safe


def sample_sky_color_weight(mask, points, size):
    q = (points + .5) * np.asarray(mask.shape[::-1]) / size - .5
    return sample_points(mask, q)[:, 0]


def correct_relative_sky(rgb, points, size, parameters, strength, weight):
    corrected = correct_samples(rgb, points, size, parameters, strength)
    return rgb + (corrected - rgb) * weight[..., None]


def _separate_source_footprints(mask, held, positions, size):
    # Photometry uses area downsampling and a sigma-three blurred image.
    # Exclude the overlap between both filter footprints in sensor space,
    # including across the longitude seam and near the poles.
    w, h = size
    factor = min(1., 1000 / w)
    width, height = round(w * factor), round(h * factor)
    centers = positions[mask] * (np.hypot(w, h) / 2) + [(w - 1) / 2, (h - 1) / 2]
    x, y = np.clip(np.floor((centers + .5) * factor).astype(int), [0, 0], [width - 1, height - 1]).T
    held_here = held[mask]
    pixels = np.zeros((height, width), np.uint8)
    pixels[y[held_here], x[held_here]] = 1
    forbidden = cv2.dilate(pixels, np.ones((49, 49), np.uint8))
    result = mask.copy()
    result[mask] = forbidden[y, x] == 0
    return result


def _native_source_guard(data, parameters, strength, sky_offset, ground_offset, *, sky_mask=None):
    """Check original sky and a conservative envelope of mixed terrain colour."""
    h, w = data.shape[:2]
    limits = {'high_clipped': 0, 'dark_clipped': 0, 'detail_edges': 0,
              'detail_regressions': 0, 'source_pixels': h*w}
    sky_offset = np.asarray(sky_offset, np.float32)
    ground_offset = np.asarray(ground_offset, np.float32)
    mixed_sky_offset = ground_offset + strength * (sky_offset - ground_offset)
    residual = parameters.get('residual_to_offsets', False)
    if sky_mask is not None:
        limits['source_pixels'] = 0

    for top in range(0, h, 64):
        end = min(h, top + 65)
        rows = data[top:end, :, :3].astype(np.float32)
        y, x = np.mgrid[top:end, :w]
        coords = np.stack((x, y), axis=-1)
        visible = slice(None, min(64, end - top))

        def corrected(offset, field_weight, original_offset):
            result = correct_samples(rows + offset if residual else rows, coords, (w, h),
                                     parameters, strength, np.full(rows.shape[:2], field_weight, np.float32))
            if not residual:
                result += (1. - strength) * original_offset
            return result

        if sky_mask is not None:
            weight = sample_sky_color_weight(sky_mask, coords.reshape(-1, 2), (w, h)).reshape(rows.shape[:2])
            limits['source_pixels'] += int(np.count_nonzero(weight[visible]))

        def check_clipping(before, lower, upper):
            old = before[visible]
            limits['high_clipped'] += int(np.count_nonzero((old < 65534.5) & (upper[visible] >= 65534.5)))
            limits['dark_clipped'] += int(np.count_nonzero((old >= .5) & (lower[visible] < .5)))

        def check_edges(before, after):
            for axis in (0, 1):
                old_edge = np.abs(np.diff(before, axis=axis))[visible]
                new_edge = np.abs(np.diff(after, axis=axis))[visible]
                detail = old_edge >= 8192
                changed = (new_edge < .85 * old_edge) | (new_edge > 1.20 * old_edge)
                limits['detail_edges'] += int(np.count_nonzero(detail))
                limits['detail_regressions'] += int(np.count_nonzero(changed & detail))

        before_sky = rows + sky_offset
        if sky_mask is None:
            sky = corrected(sky_offset, 1., sky_offset)
        else:
            sky = correct_relative_sky(before_sky, coords, (w, h), parameters, strength, weight)
        check_clipping(before_sky, sky, sky)
        check_edges(before_sky, sky)
        del sky, before_sky
        if sky_mask is not None:
            continue

        # A mixed ground-layer sample interpolates both preparation offset
        # and background-field weight. At one pixel the transfer is monotone
        # in each independently, so the four rectangle corners bound clipping
        # for every shared weight including interior extrema.
        before_ground = rows + ground_offset
        lower = upper = None
        for offset in (ground_offset, mixed_sky_offset):
            for field_weight in (0., 1.):
                value = corrected(offset, field_weight, ground_offset)
                if lower is None:
                    lower, upper = value.copy(), value.copy()
                else:
                    np.minimum(lower, value, out=lower)
                    np.maximum(upper, value, out=upper)
                check_edges(before_ground, value)
        check_clipping(before_ground, lower, upper)
    limits['passed'] = bool(limits['source_pixels']) and not (
        limits['high_clipped'] or limits['dark_clipped'] or limits['detail_regressions'])
    return limits


def _select_candidates(colors, valid, positions, encodings, candidates, held, strength=1., native_guard=None,
                       *, blocks=None):
    """Rank candidates on spatial blocks omitted from every fit."""
    from .photometric_field import evaluate

    luminance = np.asarray([.29736, .62736, .07528] if all(e == 'adobe_rgb' for e in encodings)
                           else [.2126, .7152, .0722])
    channels = ('brightness', 'chroma')

    def difference(a, b):
        a_luma = np.maximum(a @ luminance, 1e-6)
        b_luma = np.maximum(b @ luminance, 1e-6)
        brightness = np.abs(np.log(a_luma / b_luma))
        chroma = np.abs(np.log(np.maximum(a / a_luma[:, None], 1e-6)
                               / np.maximum(b / b_luma[:, None], 1e-6))).mean(axis=1)
        return np.asarray([brightness, chroma]).T

    overlap_pairs = [(i, j, valid[i] & valid[j])
                     for i in range(len(valid)) for j in range(i + 1, len(valid))
                     if np.count_nonzero(valid[i] & valid[j]) >= 80]
    held_pairs = [(i, j, overlap[held]) for i, j, overlap in overlap_pairs]
    verified = {i for i, j, overlap in held_pairs if overlap.sum() >= 24}
    verified.update(j for i, j, overlap in held_pairs if overlap.sum() >= 24)
    enough = len(verified) == len(valid) and all(overlap.sum() >= 24 for _, _, overlap in held_pairs)
    if blocks is not None:
        enough &= all(len(np.unique(blocks[held][overlap])) >= 2 for _, _, overlap in held_pairs)

    def scores(values):
        return np.asarray([np.quantile(difference(values[i][overlap], values[j][overlap]), [.5, .95], axis=0)
                           for i, j, overlap in held_pairs if overlap.sum() >= 24])

    original = scores([value[held] for value in colors])
    selected = None
    ranking = (0., 0.)
    reports = []
    for name, entries in candidates:
        corrected = []
        max_chroma = max_detail_gain = 0.
        for rgb, points, encoding, parameters, mask in zip(colors, positions, encodings, entries, valid):
            used = mask & held
            xy = points[used]
            gain = np.asarray(parameters['exposure_log']) + parameters['radial_log'] * np.sum(xy * xy, axis=1)[:, None]
            field = parameters.get('field')
            if field is not None:
                gain = gain + evaluate(field, xy)
            gain = np.broadcast_to(gain, (len(xy), 3)) * strength
            current = rgb[held].copy()
            valid_held = mask[held]
            changed = current[valid_held] * np.exp(np.clip(gain, -np.log(2), np.log(2)))
            if len(gain):
                max_chroma = max(max_chroma, float(np.max(np.ptp(gain, axis=1))))
                # A bounded gain conservatively bounds the local detail
                # amplitude change of a strongly exposed feature.
                max_detail_gain = max(max_detail_gain, float(np.max(np.abs(gain))))
            current[valid_held] = changed
            corrected.append(current)
        trial = scores(corrected)
        record = dict(name=name, tested_edges=len(original),
                      max_log_channel_spread=max_chroma, max_log_gain=max_detail_gain, accepted=False)
        reports.append(record)
        if not enough or not len(original) or max_chroma > .12 or max_detail_gain > .20:
            record['reason'] = 'independent samples for each overlapping pair/source or bounded colour/detail gain gate'
            continue
        summary = {channel: dict(before=original[:, :, i].tolist(), after=trial[:, :, i].tolist())
                   for i, channel in enumerate(channels)}
        record.update(summary)
        change = original - trial
        improvement = float(np.mean(change[:, 0, :]))
        if np.min(change) < -.003 or improvement < .001:
            record['reason'] = 'held overlap median/tail regression or insufficient improvement'
            continue
        if native_guard is not None:
            report = native_guard(entries)
            record['native_guard'] = report
            if not all(source['passed'] for source in report):
                record['reason'] = 'native-source clipping or strong edge change'
                continue
        record['accepted'] = True
        rank = (improvement, -max_detail_gain)
        if rank > ranking:
            selected, ranking = (name, entries), rank
    return selected, dict(selected=selected[0] if selected else 'original', candidates=reports,
                          holdout='fixed spherical blocks excluded from all candidate fits')


def prepare(project,folder,progress=print,offsets=None,*,strength=1.,ground_offsets=None, relative_geometry=None):
    from .astrometry import bound_model
    from .image_input import read_image
    from .final_export import image_info
    from .meteor_background import srgb_to_linear
    from .local_matte import sky_matte,strict_sky_sampling
    from .panorama import SphericalCanvas
    from .relative_panorama import SKY_COLOR_CAPABILITY, geometry_hash, sky_model

    relative = relative_geometry is not None
    frame = relative_geometry['coordinate_frame'] if relative else 'ICRS'
    canvas = SphericalCanvas(720, coordinate_frame=frame)
    # The anchor optical axis is the anchor-frame pole. Put it on the
    # sampling equator so held tiles are well spaced on the anchor sensor.
    axes = np.asarray([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    binding = dict(frame=frame, geometry_hash=geometry_hash(relative_geometry),
                   capability=SKY_COLOR_CAPABILITY, grid=canvas.payload(),
                   grid_to_relative_axes=axes.tolist()) if relative else None
    folder=Path(folder);items=[i for i in project['sources'] if i.get('content_role')!='ground']
    versions={p.name:file_hash(p) for p in Path(__file__).parent.glob('photometric_*.py')}
    for name in ('image_input','local_matte','meteor_background','astrometry','panorama','catalog_solver'):
        versions[name]=file_hash(Path(__file__).with_name(name+'.py'))
    if relative:
        for name in ('relative_panorama', 'ground_camera', 'relative_lens', 'render_sampling',
                     'display_color', 'final_export', 'sky_region', 'multiband'):
            versions[name] = file_hash(Path(__file__).with_name(name + '.py'))
    cache=ReuseCache('photometry',versions)
    offsets=offsets or {}
    ground_offsets=ground_offsets or {}
    key=[[i['id'],signature(i['path']),None if relative else i['astrometry'],i['content_role'],bool(i.get('sky_edge_exclusion_required')),signature(folder/(i['id']+'-prob.npy')),offsets.get(i['id'],[0,0,0])] for i in items]
    measurement_key = dict(sources=key, binding=binding) if relative else key

    def measure():
        y,x=np.mgrid[0:360,0:720];sky=canvas.pixel_to_sky_points(np.c_[x.ravel(),y.ravel()])
        if relative:
            from .catalog_solver import vectors
            from .relative_panorama import spherical_angles
            sky = spherical_angles(vectors(sky) @ axes)
        colors=[];valid=[];positions=[];encodings=[];sizes=[]
        for k,item in enumerate(items):
            progress(tr("颜色与暗角重叠测量 {v0}/{v1}：{v2}", v0=k + 1, v1=len(items), v2=item['id']))
            try:size,encoding=image_info(item['path'], panorama=True)
            except ValueError as error:return dict(error=np.asarray(str(error)))
            encodings.append(encoding);sizes.append(size);w,h=size;data=read_image(item['path']);factor=min(1.,1000/w)
            coverage = None
            if data.shape[2] == 4:
                from .image_input import premultiplied_rgba
                data = premultiplied_rgba(data)
            small=cv2.resize(data,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA).astype(np.float32)
            if small.shape[2] == 4:
                coverage = small[..., 3].copy()
                small = np.divide(small[..., :3], coverage[..., None], out=small[..., :3], where=coverage[..., None] > 0)
            small /= 65535
            small=np.clip(small+np.asarray(offsets.get(item['id'],[0,0,0]))/65535,0,1)
            if encoding=='srgb':small=srgb_to_linear(small)
            elif encoding=='adobe_rgb':small=small**(563/256)
            small=cv2.GaussianBlur(small,(0,0),3)
            model = sky_model(item, relative_geometry, canvas) if relative else bound_model(item['astrometry'], item['path'])
            coords = model.sky_to_pixel_points(sky)
            okay=np.isfinite(coords).all(1)&(coords[:,0]>20)&(coords[:,0]<w-21)&(coords[:,1]>20)&(coords[:,1]<h-21)
            coords=np.nan_to_num(coords,nan=-10000,posinf=-10000,neginf=-10000)
            def sample(image,points):
                return sample_points(image,points)
            rgb=sample(small,(coords+.5)*factor-.5)
            if coverage is not None:
                okay &= sample(coverage,(coords+.5)*factor-.5)[:, 0] > 0
            probability=np.load(folder/(item['id']+'-prob.npy'))
            if relative:
                valid_region = sample_sky_color_weight(relative_sky_mask(probability, item), coords, (w, h)) >= .999
            else:
                envelope=sky_matte(probability,item,wide=True)
                ground=sample(envelope,(coords+.5)*np.array(envelope.shape[::-1])/[w,h]-.5)[:,0]
                valid_region=ground==0 if strict_sky_sampling(item) else ground<.001
            okay&=valid_region&(rgb.min(1)>.002)&(rgb.max(1)<.8)
            colors.append(rgb);valid.append(okay);positions.append((coords-[(w-1)/2,(h-1)/2])/(np.hypot(w,h)/2))
            del data,small
        return dict(colors=np.asarray(colors),valid=np.asarray(valid),positions=np.asarray(positions,np.float32) if relative else np.asarray(positions),
                    encodings=np.asarray(encodings), sizes=np.asarray(sizes))
    def compute():
        # Measured overlaps survive changes to the optimizer and are independent
        # of preview resolution. Never reread originals for a new fit alone.
        measurements=ReuseCache('photometry-samples',dict(schema=1,measurement=file_hash(Path(__file__)),
            dependencies={k:v for k,v in versions.items() if not k.startswith('photometric_')})).fetch(measurement_key,measure,arrays=True)
        if 'colors' not in measurements:return dict(status='skipped',reason=str(measurements.get('error','颜色测量不可用')),sources={})
        colors=measurements['colors'];valid=measurements['valid'];positions=measurements['positions'];encodings=measurements['encodings']
        remaining=set(range(len(items)));sources={};reports=[]
        while remaining:
            group={min(remaining)};remaining-=group
            for _ in range(len(items)):
                more={j for j in remaining if any(np.count_nonzero(valid[i]&valid[j])>=80 for i in group)}
                group|=more;remaining-=more
                if not more:break
            ids = sorted(group)
            group_colors, group_valid, group_positions = ([array[i] for i in ids] for array in (colors, valid, positions))
            group_encodings = [str(encodings[i]) for i in ids]
            yy, xx = np.mgrid[:360, :720]
            block_y, block_x = yy // 12, xx // 12
            held = ((block_x + 2 * block_y) % 5 == 0).ravel()
            blocks = None
            if relative:
                blocks = (block_y * 60 + block_x).ravel()
                train = [_separate_source_footprints(mask, held, xy, measurements['sizes'][i])
                         for i, mask, xy in zip(ids, group_valid, group_positions)]
            else:
                # Keep a one-degree guard around held blocks for the absolute path.
                excluded = cv2.dilate(held.reshape(360, 720).astype(np.uint8), np.ones((5, 5), np.uint8)).ravel() > 0
                train = [mask & ~excluded for mask in group_valid]
            args = (group_colors, train, group_positions)
            exposure = fit(*args, radial=False)
            vignette = fit(*args, radial=True)
            candidates = []
            zero = [[0., 0., 0.] for _ in ids]

            def candidate(exposure_values, radial, fields):
                return [dict(exposure_log=value, radial_log=radial, encoding=encoding,
                             residual_to_offsets=bool(offsets), field=field)
                        for value, encoding, field in zip(exposure_values, group_encodings, fields)]

            for name, model in (('exposure', exposure), ('vignette', vignette)):
                if model['status'] == 'accepted':
                    candidates.append((name, candidate(model['exposure_log'], model['radial_log'], [None] * len(ids))))
            from .photometric_field import fit as fit_field
            field = fit_field(*args)
            if field['status'] == 'accepted':
                candidates.append(('background', candidate(zero, 0., field['fields'])))
            def native_guard(entries):
                results = []
                for index, parameters in zip(ids, entries):
                    item = items[index]
                    sid = item['id']
                    progress(tr("颜色候选原片保护检查：{sid}", sid=sid))
                    source = read_image(item['path'])
                    sky_offset = offsets.get(sid, [0, 0, 0])
                    ground_offset = ground_offsets.get(sid, sky_offset)
                    sky_mask = relative_sky_mask(np.load(folder / (sid + '-prob.npy')), item) if relative else None
                    results.append(dict(id=sid, **_native_source_guard(
                        source, parameters, strength, sky_offset, ground_offset, sky_mask=sky_mask)))
                    del source
                return results

            selected, selection = _select_candidates(group_colors, group_valid, group_positions, group_encodings,
                                                      candidates, held, strength, native_guard, blocks=blocks)
            reports.append(dict(ids=[items[i]['id'] for i in ids], exposure=exposure, vignette=vignette,
                                background=field, selection=selection))
            if selected:
                for i, parameters in zip(ids, selected[1]):
                    sources[items[i]['id']] = parameters
        return dict(status='accepted' if sources else 'skipped',sources=sources,groups=reports,
                    measurement=f'fixed {frame} 720x360 grid, step 1 (0.5 degree); source linear-light background')
    selection_key = dict(sources=key, strength=strength, ground_offsets=ground_offsets)
    if relative:
        selection_key['binding'] = binding
    result = cache.fetch(selection_key,compute)
    return dict(result, selection_id=fingerprint([versions, selection_key, result]),
                **({'binding': binding} if relative else {}))


def correct_samples(rgb,coords,size,parameters,strength=1.,sky_weight=None):
    from .meteor_background import srgb_to_linear,linear_to_srgb
    from .photometric_field import evaluate
    if not parameters or strength==0:return rgb
    if not 0<=strength<=1:raise ValueError(tr('颜色协调强度须在 0 到 1 之间'))
    w,h=size;result=rgb.copy();radius=np.hypot(w,h)/2
    flat=result.reshape(-1,3);points=coords.reshape(-1,2)
    sky=None if sky_weight is None else sky_weight.reshape(-1)
    for first in range(0,len(flat),65536):
        last=min(len(flat),first+65536);xy=(points[first:last]-[(w-1)/2,(h-1)/2])/radius
        xy=np.nan_to_num(xy,nan=0,posinf=0,neginf=0)
        gain=np.asarray(parameters['exposure_log'])+parameters['radial_log']*np.sum(xy*xy,axis=1)[:,None]
        if parameters.get('field') is not None:
            field=evaluate(parameters['field'],xy)
            if sky is not None:field*=sky[first:last,None]
            gain=gain+field
        gain=np.exp(np.clip(strength*gain,-np.log(2),np.log(2)))
        value=np.clip(flat[first:last]/65535,0,1)
        if parameters['encoding']=='srgb':value=srgb_to_linear(value)
        elif parameters['encoding']=='adobe_rgb':value=value**(563/256)
        value*=gain
        if parameters['encoding']=='srgb':value=linear_to_srgb(value)
        elif parameters['encoding']=='adobe_rgb':value=value**(256/563)
        flat[first:last]=value*65535
    return result


def apply(data,parameters,strength=1.):
    h,w=data.shape[:2];result=np.empty_like(data)
    for first in range(0,h,128):
        last=min(h,first+128);y,x=np.mgrid[first:last,:w]
        value=correct_samples(data[first:last].astype(np.float32),np.stack([x,y],-1),(w,h),parameters,strength)
        result[first:last]=np.rint(value).clip(0,65535).astype(np.uint16)
    return result
