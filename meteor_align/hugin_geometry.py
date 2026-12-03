"""Build source-bound relative poses from Hugin's own full-frame projection samples."""
from pathlib import Path
import io
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np
from scipy.optimize import least_squares

from .ground_camera import pixels, rays
from .relative_lens import sample_grid, warp
from .scene_graph import fit_rotation


def tool(name):
    exe = name + '.exe' if os.name == 'nt' else name
    bundled = Path(__file__).resolve().parents[1] / '.local/project-dependencies/hugin-2026/Hugin/bin' / exe
    if bundled.is_file():
        return str(bundled)
    candidates = []
    if env_dir := os.environ.get('HUGIN_BIN'):
        candidates.append(Path(env_dir) / exe)
    if os.sys.platform == 'darwin':
        for directory in ('/Applications/Hugin/Hugin.app/Contents/MacOS',
                          '/Applications/Hugin.app/Contents/MacOS', '/opt/homebrew/bin', '/usr/local/bin'):
            candidates.append(Path(directory) / exe)
    if found := shutil.which(exe) or shutil.which(name):
        candidates.append(Path(found))
    for root in (os.environ.get('ProgramFiles'), os.environ.get('ProgramFiles(x86)')):
        if root:
            candidates.append(Path(root) / 'Hugin/bin' / exe)
    for path in candidates:
        if path.is_file():
            return str(path)
    raise ValueError(
        f'缺少 Hugin 工具：{bundled}。请安装 Hugin（并将 Hugin\\bin 加入 PATH 或设置 HUGIN_BIN），'
        '或直接使用 Releases 提供的独立 MSI 安装包。'
    )


def project_samples(pto, count, size):
    data = pto.read_bytes()
    panorama = next(line for line in data.splitlines() if line.startswith(b'p '))
    fields = dict(re.findall(rb'(?:^| )([fwhv])([-+.\d]+)', panorama))
    if fields[b'f'] != b'2' or float(fields[b'v']) != 360:
        raise ValueError('Hugin 对齐输出须使用 360° 等距柱状坐标')
    w, h = (float(fields[k]) for k in (b'w', b'h'))
    points = sample_grid(size, 11)
    coordinates = ''.join(f'{index} {x} {y}\n' for index in range(count) for x, y in points)
    run = subprocess.run([tool('pano_trafo'), str(pto)], input=coordinates.encode(),
                         capture_output=True, cwd=pto.parent, check=True)
    xy = np.loadtxt(io.BytesIO(run.stdout)).reshape(count, len(points), 2)
    lon = (xy[:, :, 0] + .5 - w/2) * (2*np.pi/w)
    lat = (h/2 - xy[:, :, 1] - .5) * (2*np.pi/w)
    directions = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
    return points, directions


def convert(pto, items, size, initial):
    points, targets = project_samples(pto, len(items), size)
    train = np.arange(len(points)) % 2 == 0
    span = max(size)

    def geometry(params):
        f, x, y, k = params
        return dict(source_size=size, intrinsics=[f, x, y],
                    relative_lens=dict(kind='radial_inverse_v1', center=[x, y], span=span, k=k))

    def residual(params):
        camera = rays(points[train], geometry(params), None)
        target = targets[0, train]
        pose = fit_rotation(camera, target).T
        return ((camera @ pose - target)*span).ravel()

    params = least_squares(residual, [*initial, 0.], x_scale='jac',
                           bounds=([span*.02, 0, 0, -.35], [span*30, *size, .35])).x
    model = geometry(params)
    camera = rays(points[train], model, None)
    rotations = {}
    errors = {}
    for item, target in zip(items, targets):
        pose = fit_rotation(camera, target[train]).T
        # Use unconstrained inverse projection at the image edges for the holdout.
        vectors = target[~train] @ pose.T
        pinhole = pixels(vectors, dict(intrinsics=model['intrinsics']), None)
        error = np.linalg.norm(warp(pinhole, model['relative_lens']) - points[~train], axis=1)
        maximum = float(np.max(error))
        if not np.isfinite(maximum) or maximum > 2:
            raise ValueError(f"Hugin 全幅几何转换超差：{item['id']}（{maximum:.2f} px）")
        rotations[item['id']] = pose
        errors[item['id']] = maximum
    # Preserve the native convention that the anchor is the identity.
    inverse = rotations[items[0]['id']].T
    return model['intrinsics'], model['relative_lens'], {k: v @ inverse for k, v in rotations.items()}, errors


def run_stage(stage, command, items, out, log_path, progress, cancelled):
    progress(stage + f' · {len(items)} 张')
    with log_path.open('wb') as log, log_path.open('rb') as monitor:
        task = subprocess.Popen(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        try:
            seen = set()
            partial = b''
            matched_pairs = 0
            optimizing = False
            while task.poll() is None:
                if cancelled():
                    raise InterruptedError('Hugin 对齐已取消')
                lines = (partial + monitor.read()).split(b'\n')
                partial = lines.pop()
                for line in lines:
                    match = re.match(rb'i(\d+) : Analyzing image', line)
                    if match:
                        frame = int(match[1])
                        if frame < len(items) and frame not in seen:
                            seen.add(frame)
                            progress('@@RENDER ' + json.dumps(dict(done=len(seen), total=len(items),
                                message=f"Hugin 特征分析已开始 {len(seen)}/{len(items)} · {items[frame]['id']}")))
                    elif re.match(rb'i\d+ <> i\d+ :', line):
                        matched_pairs += 1
                        if matched_pairs == 1 or matched_pairs % 10 == 0:
                            progress(f'Hugin 正在匹配 · 已检查 {matched_pairs} 对照片')
                    elif not optimizing and line.startswith(b'Iteration:'):
                        optimizing = True
                        progress(f'Hugin 正在优化全景参数 · {len(items)} 张')
                time.sleep(.2)
        finally:
            if task.poll() is None:
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/T', '/F', '/PID', str(task.pid)], capture_output=True)
                else:
                    task.kill()
                task.wait()
    if task.returncode:
        raise ValueError(f'{stage}失败，退出码 {task.returncode}，详见 {log_path.name}')


def solve(items, size, initial, out, progress, cancelled):
    started = time.perf_counter()
    pto = out / 'alignment.pto'
    stages = {}
    tool('pano_trafo')
    commands = [('建立 Hugin 工程', [tool('pto_gen'), '-o', str(pto), *[i['path'] for i in items]]),
                ('Hugin 同名点匹配与相机求解', [tool('hugin_executor'), '--assistant', str(pto)]),
                ('检查 Hugin 连通性', [tool('checkpto'), str(pto)])]
    for index, (stage, command) in enumerate(commands):
        before = time.perf_counter()
        run_stage(stage, command, items, out, out / f'hugin-{index}.log', progress, cancelled)
        stages[stage] = time.perf_counter() - before
    image_lines = [line for line in pto.read_bytes().splitlines() if line.startswith(b'i ')]
    if len(image_lines) != len(items):
        raise ValueError('Hugin 工程输入张数不一致')
    for row, item in zip(image_lines, items):
        name = re.search(rb' n"([^"]+)"', row)
        encodings = ['utf-8', 'mbcs'] if os.name == 'nt' else ['utf-8']
        for encoding in encodings:
            try:
                if name and (out / name[1].decode(encoding)).resolve() == Path(item['path']).resolve():
                    break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError('Hugin 工程素材顺序或路径不一致：' + item['id'])
    progress('核对 Hugin 全幅投影')
    intrinsics, lens, rotations, errors = convert(pto, items, size, initial)
    from .hugin_refine import refine
    candidate, report = refine(pto, items, size, progress, cancelled)
    if candidate is not None:
        try:
            refined = convert(candidate, items, size, initial)
        except ValueError as exc:
            report['retained_coarse'] = str(exc)
        else:
            candidate.replace(pto)
            intrinsics, lens, rotations, errors = refined
            report['accepted'] = True
    stages['full_resolution_refinement'] = report
    stages.update(engine='Hugin', geometry_total_s=time.perf_counter()-started, max_transfer_error_px=errors)
    return intrinsics, lens, rotations, stages
