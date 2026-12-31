"""Engine-backed regression checks for revisions, relinking and resumable exports."""
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import tifffile
from test_project8 import Context, ENGINE, ProjectBackend
import processing as proc
import processing_worker as worker
import project_transfer
from project_geometry import digest
from project_package import ProjectLock
import project_resume as resume
import task_center


class Projects89(unittest.TestCase):
    def setUp(self):
        self.root=Path(os.environ['PROJECT82_TEST_ROOT'])/uuid4().hex
        self.store=self.root/'processing'
        self.work=self.root/'work'
        self.runs=self.store/'runs'
        self.runs.mkdir(parents=True)
        for module in (proc,worker,task_center):
            patches=patch.multiple(module,STORE=self.store,WORK=self.work)
            patches.start()
            self.addCleanup(patches.stop)
        self.target=self.root/'portable.mcproj'
        self.api=ProjectBackend(ENGINE)

    def test_external_replace_and_disappear(self):
        doc=proc.fresh()
        with ProjectLock(self.target) as guard:
            proc.save(doc,path=self.target,guard=guard)
            doc.update(bits=8,projection='rectilinear')
            proc.save(doc,path=self.target,guard=guard)
            with self.assertRaisesRegex(ValueError,'有效的工程锁'):
                proc.save(proc.fresh(),path=self.target)
            outside=self.root/'external.mcproj'
            proc.save(dict(proc.fresh(),projection='cylindrical'),path=outside)
            outside.replace(self.target)
            other=digest(self.target)
            with self.assertRaisesRegex(ValueError,'另存'):
                proc.save(doc,path=self.target,guard=guard)
            self.assertEqual(digest(self.target),other)
            self.assertEqual(proc.restore(self.target)['projection'],'cylindrical')
            self.target.rename(self.root/'other.mcproj')
            with self.assertRaisesRegex(ValueError,'另存'):
                proc.save(doc,path=self.target,guard=guard)
            self.assertFalse(self.target.exists())
            self.assertEqual(doc['bits'],8)

    def test_conflict_during_publish(self):
        proc.save(proc.fresh(),path=self.target)
        other=self.root/'other.mcproj'
        proc.save(dict(proc.fresh(),bits=8),path=other)
        expected=digest(other)
        with ProjectLock(self.target) as guard, patch('os.fsync',side_effect=lambda _:other.replace(self.target)):
            with self.assertRaisesRegex(ValueError,'另存'):
                proc.save(proc.fresh(),path=self.target,guard=guard)
        self.assertEqual(digest(self.target),expected)
        self.assertFalse(list(self.root.glob('*.tmp')))

    def offline(self):
        folder=self.root/'found'
        folder.mkdir()
        photo=folder/'source.tif'
        tifffile.imwrite(photo,np.zeros((30,32,3),dtype=np.uint16),photometric='rgb')
        missing=self.root/photo.name
        polygon=[[1,1],[10,1],[10,10],[1,10]]
        original=dict(id='original',path=str(missing),usage='meteor',file_size=photo.stat().st_size,
                      manual_selection_signature=[str(missing),*proc.stamp(photo)[1:]],
                      polygons=[polygon],image_size=[32,30],bit_depth=16)
        document=dict(schema_version=1,name='legacy',sources=[original],meteorcraft_ui={})
        source=self.root/'legacy.mcproj'
        with ZipFile(source,'x') as archive:
            archive.writestr('manifest.json',json.dumps(project_transfer._MANIFEST))
            archive.writestr('project.json',json.dumps(document))
        doc=proc.fresh()
        project_transfer.import_copy(doc,self.api,Context(self.runs,'import'),source)
        self.assertEqual(doc['photos'],[])
        self.assertEqual(doc['package']['offline'][0]['legacy_id'],'original')
        doc['strength']=25
        proc.save(doc,path=self.target)
        return proc.restore(self.target),photo

    def test_relink_offline_review_after_reopen(self):
        doc,photo=self.offline()
        project_transfer.relink_copy(doc,self.api,Context(self.runs,'repair'),photo.parent,[0])
        row=proc.validate(doc)['photos'][0]
        self.assertEqual(row['legacy_id'],'original')
        self.assertEqual(row['path'],str(photo))
        self.assertEqual(row['candidates'][0]['state'],1)
        self.assertEqual(doc['package']['offline'],[])
        self.assertEqual(doc['issues'],[])
        self.assertEqual(doc['strength'],25)

    def test_copy_warns_for_current_export_only(self):
        from types import SimpleNamespace
        import workbench
        doc,photo=self.offline()
        project_transfer.relink_copy(doc,self.api,Context(self.runs,'repair'),photo.parent,[0])
        doc['package']['unsupported']=['过期的提示']
        project_transfer.export_copy(doc,self.api,Context(self.runs,'export'))
        package=doc['package']
        self.assertNotIn('过期的提示',package['unsupported'])
        self.assertTrue(any('候选审阅' in item for item in package['unsupported']))
        host=SimpleNamespace(history=[''])
        with patch.object(workbench,'QMessageBox') as message:
            workbench.ProcessingWindow.copy_result(host,package)
            message.return_value.open.assert_called_once()
            details=message.return_value.setInformativeText.call_args.args[0]
            for note in package['unsupported']:
                self.assertIn(note,details)
            self.assertIn('1.4',host.status)

    def test_relink_rejects_duplicates_and_changed_file(self):
        doc,photo=self.offline()
        copies=photo.parent/'copies'
        copies.mkdir()
        shutil.copy2(photo,copies/photo.name)
        with self.assertRaisesRegex(ValueError,'无法唯一匹配'):
            project_transfer.relink_copy(doc,self.api,Context(self.runs,'ambiguous'),photo.parent,[0])
        (copies/photo.name).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'无法唯一匹配'):
            project_transfer.relink_copy(doc,self.api,Context(self.runs,'changed'),copies,[0])
        self.assertFalse(doc['photos'])
        self.assertTrue(doc['package']['offline'])

    def test_portable_resume_and_tamper(self):
        doc,photo=self.offline()
        project_transfer.relink_copy(doc,self.api,Context(self.runs,'repair'),photo.parent,[0])
        with ProjectLock(self.target) as guard:
            proc.save(doc,path=self.target,guard=guard)
        before=proc.restore(self.target)
        after=proc.restore(self.target)
        self.assertNotEqual(before['photos'][0]['thumb'],after['photos'][0]['thumb'])
        task=uuid4().hex
        old=self.work/task
        job=self.work/uuid4().hex
        old.mkdir(parents=True)
        job.mkdir()
        (self.runs/task/'ready').mkdir(parents=True)
        row=dict(id=task,kind='export',state='已取消',destination=str(self.root/'export'))
        proc.write_json(old/'request.json',dict(kind='export',doc=before,args=dict(allow_clip=False)))
        proc.write_json(old/'checkpoint.json',[dict(path='base.tif',sha256='ab'*32)])
        proc.write_json(job/'request.json',dict(kind='export',doc=after,args=dict(allow_clip=False,resume=task)))
        self.assertEqual(task_center.resumable(row,after)['resume'],task)
        proc.write_json(old/resume.RECEIPT,resume.fingerprint(before,self.runs,lambda:None))
        self.assertEqual(task_center.resumable(row,after)['resume'],task)
        self.assertIsNone(task_center.resumable(row,dict(after,bits=8)))
        with patch.object(worker,'job',job):
            self.assertEqual(worker.resume_files(task),{'base.tif':'ab'*32})
            for path in (Path(after['photos'][0]['thumb']),photo):
                raw=path.read_bytes()
                stamp=path.stat().st_mtime_ns
                path.write_bytes(raw[:-1]+bytes([raw[-1]^255]))
                os.utime(path,ns=(stamp,stamp))
                with self.assertRaisesRegex(ValueError,'已变化'):
                    worker.resume_files(task)
                path.write_bytes(raw)
                os.utime(path,ns=(stamp,stamp))


if __name__=='__main__':
    unittest.main()
