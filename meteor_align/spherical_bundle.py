"""Ground control-point bundle adjustment for rectilinear panoramas.

Rotations map world directions to camera coordinates. Fit one focal length
and one shared radial term against corresponding unit rays, with a fixed anchor.
"""
from .i18n import tr
from itertools import combinations
import hashlib
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .scene_graph import camera_rays, fit_rotation


def _rays(points, f, k, center, span):
    xy = (points - center) / span
    ideal = xy * (1 + k * np.sum(xy * xy, axis=1, keepdims=True))
    return camera_rays(ideal * span + center, [f, *center])


def _views(features):
    result = {}
    for name, (points, desc, size) in features.items():
        # Repeated SIFT orientations at the same point are one observation.
        _, unique = np.unique(np.round(points, 1), axis=0, return_index=True)
        keep = np.sort(unique)
        if len(keep) < 24:
            continue
        descriptors = np.ascontiguousarray(desc[keep], dtype=np.float32)
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=36))
        matcher.add([descriptors])
        matcher.train()
        result[name] = (points[keep], descriptors, matcher)
    return result


def _controls(first, second):
    a, descriptors, reverse_index = first
    b, _, index = second
    matches = [m for m, n in index.knnMatch(descriptors, k=2) if m.distance < .76*n.distance]
    if len(matches) < 35:
        return None
    # A repeated column or paving pattern can be distinctive in just one
    # direction. Require both neighbours' appearance tests before fitting.
    back = reverse_index.knnMatch(np.ascontiguousarray(second[1][[m.trainIdx for m in matches]]), k=2)
    matches = [m for m, (p,q) in zip(matches,back) if p.trainIdx == m.queryIdx and p.distance < .76*q.distance]
    by_target = {}
    for m in sorted(matches, key=lambda m:m.distance):
        by_target.setdefault(m.trainIdx, m.queryIdx)
    if len(by_target) < 35:
        return None
    ia = np.fromiter(by_target.values(), int)
    ib = np.fromiter(by_target.keys(), int)
    return a[ia], b[ib]


def consistent_tracks(raw, span):
    """Partition multiview tracks once, before any geometric fit. An observation
    held out in one view is held out on every edge on which its track occurs.
    """
    parent = {}
    def root(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def observation(name, point):
        return (name, float(point[0]), float(point[1]))

    for (a, b), (x, y) in raw.items():
        for px, py in zip(x, y):
            u, v = root(observation(a, px)), root(observation(b, py))
            if u != v:
                parent[v] = u
    seen, conflicts = {}, set()
    for node in parent:
        track = root(node)
        frames = seen.setdefault(track, set())
        if node[0] in frames:
            conflicts.add(track)
        frames.add(node[0])
    canonical = {}
    for node in parent:
        tag = root(node)
        canonical[tag] = min(canonical.get(tag,node), node)
    holdout = {tag for tag,node in canonical.items()
               if hashlib.blake2s(repr(node).encode(),digest_size=2).digest()[0] < 52}
    clean = {}
    for (a,b),(x,y) in raw.items():
        tags = [root(observation(a,pt)) for pt in x]
        train = [i for i,t in enumerate(tags) if t not in conflicts and t not in holdout]
        check = [i for i,t in enumerate(tags) if t not in conflicts and t in holdout]
        if len(train)<24 or len(check)<8:
            continue
        tx,ty=x[train],y[train]
        homography, inliers = cv2.findHomography(tx,ty,cv2.RANSAC,span*.0018)
        if homography is None or inliers.sum()<20:
            continue
        valid = inliers.ravel().astype(bool)
        tx,ty=tx[valid],ty[valid]
        if min(cv2.contourArea(cv2.convexHull(v.astype('f'))) for v in (tx,ty)) < span**2*.012:
            continue
        select=np.linspace(0,len(tx)-1,min(96,len(tx)),dtype=int)
        clean[a,b] = tx[select],ty[select],x[check],y[check]
    return clean, dict(total=len(seen), ambiguous=len(conflicts),
                       three_or_more=sum(len(v)>=3 and t not in conflicts for t,v in seen.items()))


def _pose_tree(anchor, rotations, weights):
    # Cross the frontier once per iteration so a weak edge cannot take
    # precedence over a better edge newly reachable from the growing tree.
    ranked = sorted(rotations, key=lambda edge: weights[edge], reverse=True)
    poses, tree = {anchor: np.eye(3)}, set()
    while True:
        for a, b in ranked:
            if (a in poses) == (b in poses):
                continue
            rotation = rotations[a, b]
            if a in poses:
                poses[b] = rotation @ poses[a]
            else:
                poses[a] = rotation.T @ poses[b]
            tree.add((a, b))
            break
        else:
            return poses, tree


def solve(features, intrinsics, size, cancelled=lambda:False, progress=lambda text:None):
    views = _views(features)
    names = list(views)
    f0, cx, cy = intrinsics
    center = np.array([cx, cy])
    span = max(size)
    evidence = dict(method='control_point_bundle_v1', frames=names, attempted=0, checks=[])
    if len(names) < 2:
        evidence.update(pending=list(features), reason=tr('可用于地景连接的照片不足两张'))
        return None, evidence
    # A small descriptor probe ranks distant frames without assuming row order.
    scores = {name:[] for name in names}
    for a,b in combinations(names,2):
        if cancelled():
            raise InterruptedError(tr('全景求解已取消'))
        desc = views[a][1]
        probe = np.ascontiguousarray(desc[::max(1, len(desc)//128)][:128])
        votes = sum(m.distance < .78*n.distance for m,n in views[b][2].knnMatch(probe,k=2))
        scores[a].append((votes,b))
        scores[b].append((votes,a))
    pairs = set()
    for i,a in enumerate(names):
        for _,b in sorted(scores[a],reverse=True)[:7]:
            pairs.add(tuple(sorted((a,b))))
        for step in (1,2):
            b=names[(i+step)%len(names)]
            if a!=b:
                pairs.add(tuple(sorted((a,b))))
    raw = {}
    rotations = {}
    def try_pair(a, b):
        if cancelled():
            raise InterruptedError(tr('全景求解已取消'))
        evidence['attempted'] += 1
        match = _controls(views[a],views[b])
        if match is not None:
            raw[a,b] = match

    for a,b in sorted(pairs):
        try_pair(a,b)
    from .pair_candidates import rescue_pairs
    reserve = [pair for pair in combinations(sorted(names),2) if pair not in pairs]
    controls, _ = consistent_tracks(raw, span)
    rescue = rescue_pairs(reserve,[dict(source=a,target=b) for a,b in controls])
    evidence['primary_pairs'] = len(pairs)
    evidence['rescue_pairs'] = len(rescue)
    for a,b in rescue:
        try_pair(a,b)
    controls, evidence['tracks'] = consistent_tracks(raw, span)
    tried = set(rescue)
    extra = rescue_pairs([e for e in reserve if e not in tried],
                         [dict(source=a,target=b) for a,b in controls])
    if extra:
        for a,b in extra:
            try_pair(a,b)
        evidence['rescue_pairs'] += len(extra)
        controls, evidence['tracks'] = consistent_tracks(raw, span)
    for (a,b),(x,y,_,_) in controls.items():
        rotations[a,b] = fit_rotation(camera_rays(x,intrinsics),camera_rays(y,intrinsics))
    if not controls:
        evidence.update(pending=list(features), reason=tr('没有覆盖足够且可独立验证的同名地物'))
        return None,evidence
    neighbours = {name:set() for name in names}
    for a,b in controls:
        neighbours[a].add(b)
        neighbours[b].add(a)
    unseen = set(names)
    components = []
    while unseen:
        pending = [min(unseen)]
        group = set()
        while pending:
            name = pending.pop()
            if name not in group:
                group.add(name)
                pending.extend(neighbours[name] - group)
        components.append(sorted(group))
        unseen -= group
    components.sort(key=lambda group: (-len(group), group))
    evidence['components'] = components
    anchor=max(components[0],key=lambda n:len(neighbours[n]))
    weights = {edge: len(points[0]) for edge, points in controls.items()}
    poses, _ = _pose_tree(anchor, rotations, weights)
    mobile=[n for n in poses if n!=anchor]
    idx={n:2+3*i for i,n in enumerate(mobile)}
    edges=[(a,b) for a,b in controls if a in poses and b in poses]
    initial=np.r_[0.,0.,np.concatenate([Rotation.from_matrix(poses[n]).as_rotvec() for n in mobile])]
    def unpack(v):
        return {anchor:np.eye(3),**{n:Rotation.from_rotvec(v[i:i+3]).as_matrix() for n,i in idx.items()}}
    def residual(v):
        if cancelled(): raise InterruptedError(tr('全景求解已取消'))
        f=f0*np.exp(v[0]); k=v[1]; current=unpack(v); rows=[]
        for a,b in edges:
            x,y=controls[a,b][:2]
            rows.append((_rays(x,f,k,center,span)@current[a]-_rays(y,f,k,center,span)@current[b]).ravel()*f0)
        return np.concatenate(rows)
    sparse=lil_matrix((sum(3*len(controls[e][0]) for e in edges),len(initial)),dtype=int)
    row=0
    for a,b in edges:
        end=row+3*len(controls[a,b][0]);sparse[row:end,:2]=1
        for n in (a,b):
            if n in idx:sparse[row:end,idx[n]:idx[n]+3]=1
        row=end
    lo=np.full(len(initial),-np.inf);hi=-lo
    lo[:2]=[-.25,-.35];hi[:2]=[.25,.35]
    progress(tr('联合求解各帧朝向、焦距和共享径向畸变'))
    fit=least_squares(residual,initial,jac_sparsity=sparse.tocsr(),bounds=(lo,hi),loss='soft_l1',f_scale=2.,max_nfev=65)
    f=float(f0*np.exp(fit.x[0]));k=float(fit.x[1]);poses=unpack(fit.x)
    evidence.update(anchor=anchor,focal_px=f,radial=k,train_edges=len(edges),converged=bool(fit.success))
    # Re-fit each pair on training rays at the solved focal/distortion.
    # Non-tree constraints must close a loop without the global fit forcing it shut.
    pair_rotations = {}
    confidence = {}
    for a, b in edges:
        x, y = controls[a, b][:2]
        ra = _rays(x, f, k, center, span)
        rb = _rays(y, f, k, center, span)
        rotation = fit_rotation(ra, rb)
        pair_rotations[a, b] = rotation
        deviation = np.linalg.norm(ra @ rotation.T - rb, axis=1)
        confidence[a, b] = (np.count_nonzero(deviation <= np.deg2rad(.18)), -np.median(deviation))
    tree_poses, tree_edges = _pose_tree(anchor, pair_rotations, confidence)
    pixel_limit = f * np.tan(np.deg2rad(.18))
    evidence['pixel_limit'] = float(pixel_limit)
    for a,b in edges:
        x,y=controls[a,b][2:]
        ra=_rays(x,f,k,center,span)@poses[a];rb=_rays(y,f,k,center,span)@poses[b]
        err=np.degrees(np.arccos(np.clip((ra*rb).sum(1),-1,1)))
        # Project independent observations through the fitted shared lens to
        # report errors in original-image pixels, including wrong associations.
        from .ground_camera import pixels
        geometry = dict(intrinsics=[f, cx, cy], source_size=size,
                        relative_lens=dict(kind='radial_inverse_v1', center=center, span=span, k=k))
        projected = pixels(ra @ poses[b].T, geometry, b)
        px = np.linalg.norm(projected-y, axis=1)
        px[~np.isfinite(px)] = np.inf
        rank = int(np.ceil(.95*len(px)))-1
        p95_px = float(np.sort(px)[rank])
        cycle = None
        if (a,b) not in tree_edges:
            discrepancy = tree_poses[b] @ tree_poses[a].T @ pair_rotations[a,b].T
            cycle = float(np.degrees(Rotation.from_matrix(discrepancy).magnitude()))
        deg = float(np.percentile(err,95))
        support = err <= .18
        coverage = 0.
        if support.sum() >= 3:
            coverage = min(cv2.contourArea(cv2.convexHull(v[support].astype('f'))) for v in (x,y)) / np.prod(size)
        passed = bool(coverage >= .015 and deg <= .18 and p95_px <= pixel_limit and (cycle is None or cycle <= .18))
        evidence['checks'].append(dict(source=a,target=b,count=len(err),p95_deg=deg,passed=passed,closure_deg=cycle,
                                       p95_px=p95_px if np.isfinite(p95_px) else None,
                                       support=float(support.mean()),coverage=float(coverage)))
    evidence['pending']=[n for n in features if n not in poses]
    axes = np.stack([p[2] for p in poses.values()])
    spread = float(np.degrees(np.arccos(np.clip((axes @ axes.T).min(),-1,1))))
    evidence['view_span_deg'] = spread
    evidence['source_size'] = list(size)
    evidence['frames_with_failed_checks'] = sorted({row[key] for row in evidence['checks']
                                                    if not row['passed'] for key in ('source','target')})
    # Only permit a shared optical model supported by a connected cyclic graph
    # with broad spatial support and independent geometric checks on every edge.
    if (len(poses)<3 or len(edges)<len(poses) or evidence['pending'] or not fit.success or spread < 5.
        or any(not c['passed'] for c in evidence['checks'])):
        return None,evidence
    return (poses,[f,cx,cy],k),evidence
