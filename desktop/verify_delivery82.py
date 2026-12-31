"""Exercise Windows file contention, cancellation, publication and layer resume on real paths."""
from pathlib import Path
import json
import os
import sys
import time
from tempfile import TemporaryDirectory
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_full82 import ROOT, configure, digest


def check(ok, error):
    if not ok:
        raise RuntimeError(error)


def verify(source, output):
    name = 'transactions-' + uuid4().hex[:10]
    suite = 'speed83' if os.environ.get('MC_ACCEPTANCE_DIR') == 'speed83' else 'full82'
    configure(ROOT / '.cache' / suite / name)
    import export_plan
    import processing as p
    import task_center
    work = ROOT / 'artifacts' / suite / name
    work.mkdir()
    check(work.stat().st_dev != output.stat().st_dev, 'Expected two volumes')
    doc = p.validate(json.loads(source.read_bytes()))
    doc['output'].update(preset=1, scale=2, width=0, include=['base'],
                         panorama=dict(format='tiff', bits=16, color='source', percent=100))
    report = {}
    with TemporaryDirectory(dir=output, prefix=name) as location:
        target = Path(location)
        marker = target / 'existing.txt'
        marker.write_bytes(b'preserve')

        def pano(full=False, workdir=work):
            settings = export_plan.options(doc)
            if not full:
                settings.update(width=512)
            return p.Job('pano_export', doc, options=settings, delivery=True,
                         work_parent=str(workdir), output_parent=location, destination=location)

        def expect(job, reason, label):
            job.process.wait(timeout=240)
            try:
                job.finish()
            except reason as exc:
                report[label] = [job.id, str(exc)]
            else:
                raise AssertionError(label)
            check(not Path(job.delivery_temp.name).exists(), 'Temporary delivery left behind')
            check(not list(work.iterdir()), 'Renderer retained working data')
            check(marker.read_bytes() == b'preserve', 'Existing file modified')
            print(label, report[label], flush=True)

        # Hold an actual reader without FILE_SHARE_DELETE through at least one progress event.
        job = pano(full=True)
        status = job.folder / 'status.json'
        until = time.monotonic() + 100
        while not status.exists() and job.process.poll() is None and time.monotonic() < until:
            time.sleep(.01)
        with status.open('rb') as reader:
            report['first_status'] = json.load(reader)
            while job.process.poll() is None and time.monotonic() < until:
                if '本次仅记录日志' in (job.folder/'run.log').read_text(encoding='utf8', errors='replace'):
                    break
                time.sleep(.04)
        job.process.wait(timeout=240)
        result = p.validate(job.finish())
        check('本次仅记录日志' in (job.folder/'run.log').read_text(encoding='utf8'), 'Did not provoke sharing conflict')
        record = export_plan.result(result)
        item, = record['files']
        file = Path(record['directory']) / item['path']
        check(digest(file) == item['sha256'] and not Path(job.delivery_temp.name).exists(), 'Locked progress export')
        report['held_reader'] = [job.id, record['size'], item['sha256']]
        print('held reader', report['held_reader'], flush=True)

        job = pano(full=True)
        until = time.monotonic() + 100
        while job.process.poll() is None and time.monotonic() < until:
            if '全尺寸重投影' in job.progress():
                break
            time.sleep(.04)
        check(job.process.poll() is None and '全尺寸重投影' in job.progress(), 'Missed active render')
        job.cancel()
        expect(job, InterruptedError, 'cancel_running')
        check(not (target / job.id).exists(), 'Cancelled job was published')

        job = pano()
        job.process.wait(timeout=240)
        check((Path(job.delivery_temp.name) / 'ready').is_dir(), 'No staged output')
        job.cancel()
        expect(job, InterruptedError, 'cancel_ready')
        check(not (target / job.id).exists(), 'Late cancellation ignored')

        job = pano(workdir=marker)
        expect(job, ValueError, 'invalid_workdir')
        check(not (target / job.id).exists(), 'Failed job was published')
        job = pano()
        occupied = target / job.id
        occupied.mkdir()
        (occupied / 'prior').write_bytes(b'prior')
        expect(job, FileExistsError, 'collision')
        check([f.name for f in occupied.iterdir()] == ['prior'] and (occupied/'prior').read_bytes() == b'prior',
              'Existing delivery changed')

        for action in ('moved', 'modified'):
            job = pano()
            job.process.wait(timeout=240)
            staged = Path(job.delivery_temp.name) / 'ready'
            file, = staged.glob('*.tif')
            if action == 'moved':
                file.rename(target / 'moved.tif')
            else:
                with file.open('ab') as stream:
                    stream.write(b'external edit')
            try:
                job.finish()
            except ValueError as exc:
                check('变化' in str(exc) and staged.exists() and not (target / job.id).exists(), action)
                report[action] = [job.id, str(exc)]
                print(action, report[action], flush=True)
            else:
                raise AssertionError('Unverified file published')
            # Both cases belong to this isolated fixture. The surrounding
            # TemporaryDirectory releases them after the retention check.
            job.delivery_temp.cleanup()

        doc['output'].update(preset=0, scale=3, width=1024, include=['base'])
        job = p.Job('export', doc, destination=location)
        job.process.wait(timeout=240)
        check((job.folder/'transferred.json').exists(), (job.folder/'run.log').read_text(encoding='utf8')[-500:])
        job.cancel()
        expect(job, InterruptedError, 'layer_cancel')
        args = task_center.resumable(dict(id=job.id, state='已取消', kind='export', destination=location), doc)
        check(args and args['resume'] == job.id, 'Lost layer checkpoint')
        job = p.Job('export', doc, **args)
        job.process.wait(timeout=240)
        result = p.validate(job.finish())
        log = (job.folder/'run.log').read_text(encoding='utf8')
        check('复用并复核' in log and '跨盘交付' in log, 'No verified resume')
        check(not (p.STORE/'runs'/job.id/'ready').exists(), 'Duplicate layer output')
        for item in result['export']['files']:
            check(digest(target/job.id/item['path']) == item['sha256'], 'Layer hash')
        check(not list(target.glob('*.partial')) and marker.read_bytes() == b'preserve', 'Unreleased delivery')
        report['layer_resume'] = [job.id, result['export']['files']]
        print('resume', job.id, flush=True)
        with TemporaryDirectory(dir=work) as local:
            job = p.Job('export', doc, destination=local)
            job.process.wait(timeout=240)
            local_result = p.validate(job.finish())
            check(job.delivery_temp is None and
                  local_result['export']['files'] == result['export']['files'], 'Same-volume layer mismatch')
            report['same_volume'] = job.id
            print('same volume', job.id, flush=True)
    receipt = work.with_suffix('.json')
    with receipt.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(receipt)


if __name__ == '__main__':
    verify(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
