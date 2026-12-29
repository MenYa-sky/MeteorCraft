"""Run the external-TIFF acceptance case through the desktop session and TIFF writer."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import tifffile
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication

from meteor_align import auto_target_sky, target_sky
from meteor_align.display_color import display_pixels, is_linear_srgb
from meteor_align.image_input import normalize
from meteor_align.project import signature
from meteorcraft_ui.application import reference_actions, relative_tools
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.sky_mask_controller import SkyMasks
from meteorcraft_ui.ui.stitch_candidates import CandidateEditor


ROOT = Path(__file__).resolve().parents[2]


def process(session, kind, **settings):
    request = session.create_processing_request(kind, settings=settings)
    result = session.run_processing_request(request)
    summary = session.apply_processing_result(request, result)
    if summary['state'] != 'completed':
        raise ValueError(summary['message'])
    return summary, result


def verify_files(base_path, files, preview, matte):
    with tifffile.TiffFile(base_path) as tif:
        page = tif.pages[0]
        base = normalize(page.asarray())
        icc = page.tags[34675].value
        linear = is_linear_srgb(page)
    output = {}
    for row in files:
        with tifffile.TiffFile(row['path']) as tif:
            page = tif.pages[0]
            assert page.dtype == np.uint16 and page.shape == base.shape
            assert page.tags[34675].value == icc and tuple(map(int, page.extrasamples)) == (2,)
            output[row['key']] = page.asarray()
    layer, composite = output['meteors'], output['composite']
    np.testing.assert_array_equal(composite[..., 3], base[..., 3])
    alpha = layer[..., 3:4].astype(np.uint64)
    # Integer source-over on the TIFF's native straight-alpha grid.
    rgb = ((65535 - alpha) * base[..., :3] + alpha * layer[..., :3] + 32767) // 65535
    np.testing.assert_array_equal(composite[..., :3], rgb)
    np.testing.assert_array_equal(preview, display_pixels(composite, linear, icc))
    visible = layer[..., 3] > 0
    assert visible.any() and not visible[matte == 0].any()
    return dict(size=list(base.shape[1::-1]), bits=16, icc_sha256=hashlib.sha256(icc).hexdigest(),
                icc_preserved=True, base_alpha_preserved=True, exact_alpha_overlay=True,
                preview_matches_export=True, masked_layer_pixels=int(visible.sum()),
                files=[str(Path(row['path']).relative_to(ROOT)) for row in files])


def run(panorama, meteor, negative, report_path, additional=None):
    start = perf_counter()
    app = QApplication.instance() or QApplication([])
    session = ProjectSession(ROOT)
    # Formal output must live outside the application's disposable cache.
    workspace = ROOT / '.local' / 'external-meteor-run' / uuid4().hex[:10]
    workspace.mkdir(parents=True)
    inputs = [panorama, meteor, negative] + ([additional] if additional else [])
    stamps = [signature(p) for p in inputs]
    try:
        session.create('external-meteor', workspace)
        path = session.path
        base = reference_actions.inspect_image(session, panorama.resolve())
        reference_actions.apply(session, relative_tools.capture(session), base)
        imported = session.apply_material_import(session.scan_materials([meteor, negative]), 'meteor',
                                                 session.material_token)
        assert imported['added'] == 2, imported
        captured = relative_tools.capture(session)
        project, deps, outcomes = relative_tools.solve(session, captured, None, lambda: False,
                                                       lambda msg: print(msg, flush=True))
        relative_tools.apply(session, captured, project, deps)
        source, rejected = project['sources']
        assert 'stitch_alignment' in source, outcomes
        assert 'stitch_alignment' not in rejected and rejected.get('error'), outcomes
        chart = project['meteorcraft_ui']['selected_reference']['external_chart']
        assert chart['kind'] == 4 and 'stitch_geometry' not in base
        assert all(r['usage'] == 'meteor' for r in project['sources']) and not project.get('reference_astrometry')
        captured = relative_tools.capture(session)
        reviewed = deepcopy(captured[2])
        editor = CandidateEditor(source)
        assert editor.rows and editor.index == 0
        editor.handles[0].setPos(editor.handles[0].pos() + QPointF(.25, .25))
        editor.decide('accepted')
        for index in range(1, len(editor.rows)):
            editor.choice.setCurrentIndex(index)
            editor.decide('rejected')
        candidates = editor.decisions()
        reviewed['sources'][0]['stitch_alignment']['candidates'] = candidates
        relative_tools.apply(session, captured, reviewed, deps)
        editor.close()
        app.processEvents()
        reference = session.project['meteorcraft_ui']['selected_reference']
        assert target_sky.radial_chart(reference) is not None
        matte, flags = auto_target_sky.generate(reference, lambda: False)
        mask = target_sky.automatic_mask(reference, matte, flags)
        SkyMasks.publish(session._active, mask)
        session.save()
        saved = session.project
        session.close()
        session.open(path)
        restored = session.project
        for field in ('selected_reference', 'target_sky_mask'):
            assert restored['meteorcraft_ui'][field] == saved['meteorcraft_ui'][field]
        for field in ('stitch_alignment', 'metrics', 'binding'):
            assert restored['sources'][0][field] == saved['sources'][0][field]
        assert restored['sources'][1]['error'] == rejected['error']
        np.testing.assert_array_equal(target_sky.load_mask(restored), matte)
        _, preview = process(session, 'meteor_preview', view='composite', source_id=source['id'])
        session.set_export_settings(dict(output_directory=str(workspace), bits=16, percent=100))
        inspection, _ = process(session, 'export_inspect')
        assert inspection['inspection']['can_export'], inspection
        delivered, _ = process(session, 'export_run')
        evidence = verify_files(panorama, delivered['delivery']['files'], preview['pixels'], matte)
        reused = None
        if additional:
            from meteor_align.external_panorama import solve
            model, metrics, reused_chart = solve(additional, restored['meteorcraft_ui']['selected_reference'],
                                                 lambda: False, print)
            assert reused_chart == model['chart'] == chart
            reused = dict(frame=additional.name, identical_saved_chart=True, **metrics)
        assert [signature(p) for p in inputs] == stamps
        report = dict(passed=True, external_image=stamps[0], meteor_frame=stamps[1],
                      project=str(path.relative_to(ROOT)), base_photos=0, pto=False, external_json=False,
                      projection='stereographic', kind=chart['kind'], chart_verification=chart['verification'],
                      frame_verification=source['metrics'], detected_candidates=len(candidates),
                      trimmed_candidate=candidates[0]['id'], saved_and_reopened=True,
                      ai_mask=dict(origin=mask['origin'], method='radial', sky_pixels=int(np.count_nonzero(matte)),
                                   review_pixels=int(np.count_nonzero(flags)), digest=mask['digest']),
                      rejection=dict(frame=negative.name, message=rejected['error']), export=evidence,
                      seconds=round(perf_counter()-start, 2))
        if reused:
            report['additional_frame'] = reused
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    finally:
        session.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('panorama', 'meteor', 'negative'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--additional', type=Path, help='check a second meteor frame against the reopened chart')
    parser.add_argument('--report', type=Path, default=ROOT / '.cache/external-tiff-meteor/acceptance.json')
    args = parser.parse_args()
    run(args.panorama, args.meteor, args.negative, args.report, args.additional)
