"""Check recovery generations and offline project safety through the desktop interfaces."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import processing
from project_package import ProjectLock
import project_recovery
import project_session


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.store=self.root/'processing'
        self.runs=self.store/'runs'
        self.folder=self.runs/'one'
        self.folder.mkdir(parents=True)
        self.home=self.store/'recovery'
        self.project=self.root/'source.mcproj'
        self.patches=patch.multiple(processing,STORE=self.store,PROJECTS=self.store/'projects')
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.patch_home=patch.object(project_session,'HOME',self.home)
        self.patch_home.start()
        self.addCleanup(self.patch_home.stop)
        self.source=self.root/'one.tif'
        self.source.write_bytes(b'original tiff content')
        self.preview=self.folder/'thumb.png'
        self.preview.write_bytes(b'common preview')
        self.doc=processing.fresh()
        self.doc['photos']=[self.photo(self.source,thumb=str(self.preview))]
        self.messages=[]
        self.host=SimpleNamespace(doc=self.doc,saved_doc=processing.fresh(),preferences={'recovery':True},
            closing=False,recovery_lock=None,recovery_origin=None,recovery_record=None,notice=self.messages.append,
            recovery_source=None,recovery_writer=project_session.RecoveryWriter(),recovery_path=self.home/
            ('df9cde6d9f6e4468b70e3cfb16156600.json'))
        self.addCleanup(self.retire)

    def retire(self):
        # The fixture removes its temporary directory immediately after retirement.
        # Run the optional sweep here instead of racing fixture teardown with a daemon.
        with patch.object(project_recovery,'collect_retired'):
            project_session.retire(self.host)

    def photo(self,path,role='meteor',**info):
        return dict(id=role+path.stem,role=role,path=str(path),stamp=processing.stamp(path),
            width=12,height=12,channels=3,bits=16,orientation=1,icc='',enabled=True,
            feather=12,expansion=0,separation=40,candidates=[],**info)

    def save(self,path=None):
        path=path or self.project
        with ProjectLock(path) as guard:
            processing.save(self.doc,path=path,guard=guard)

    def capture(self):
        project_session.snapshot(self.host)
        self.assertTrue(self.host.recovery_writer.result.result(timeout=5)[1])
        project_session.snapshot(self.host)
        self.assertIsNone(self.host.recovery_writer.result)

    def test_offline_roundtrip_and_exact_partial_relink(self):
        second=self.root/'two.tif'
        second.write_bytes(b'another tiff content')
        review=dict(id='m1',state=1,polygon=[[1,1],[5,1],[4,5]],manual=True)
        self.doc['photos'][0]['candidates'].append(review)
        self.doc['photos'].extend([self.photo(second),self.photo(self.source,'pano')])
        self.save()
        home=self.root/'relocated'
        home.mkdir()
        renamed=self.source.rename(home/'renamed.tif')
        second.rename(self.root/'missing.tif')
        (home/second.name).write_bytes(b'x'*len(b'another tiff content'))
        before=self.project.read_bytes()

        self.doc=processing.restore(self.project)
        rows=self.doc['photos']
        self.assertEqual(len(project_session.missing(self.doc)),3)
        self.assertEqual(rows[0]['candidates'],[review])
        self.assertTrue(all(p['enabled'] for p in rows))
        with self.assertRaisesRegex(ValueError,'重新关联'):
            processing.verify(rows[0])

        def approve(links,unmatched):
            self.assertEqual(len(links),1)
            self.assertEqual(len(unmatched),1)
            return True

        self.assertEqual(project_session.relocate(self.doc,home,rows,approve),1)
        self.assertEqual([row['path'] for row in self.doc['photos'] if not row.get('offline')],
                         [str(renamed),str(renamed)])
        self.assertEqual(self.doc['photos'][0]['candidates'],[review])
        self.assertEqual(self.doc['photos'][1]['path'],str(second))
        copy=self.root/'copy.mcproj'
        self.save(copy)
        reopened=processing.restore(copy)
        self.assertEqual(len(project_session.missing(reopened)),1)
        self.assertEqual(self.project.read_bytes(),before)

    def test_directory_relink_ambiguity_and_cancel_do_not_mutate(self):
        self.save()
        home=self.root/'relocated'
        home.mkdir()
        first=self.source.rename(home/'first.tif')
        duplicate=home/'same.tif'
        duplicate.write_bytes(first.read_bytes())
        loaded=processing.restore(self.project)
        frozen=deepcopy(loaded)
        with self.assertRaisesRegex(ValueError,'发现多份'):
            project_session.relocate(loaded,home,loaded['photos'])
        self.assertEqual(loaded,frozen)
        duplicate.unlink()
        self.assertEqual(project_session.relocate(loaded,home,loaded['photos'],lambda *_:False),0)
        self.assertEqual(loaded,frozen)
        self.assertTrue(project_session.relink_file(loaded,loaded['photos'][0],first))
        self.assertFalse(project_session.missing(loaded))

    def test_missing_external_base_keeps_reviews(self):
        base=self.photo(self.source,'base')
        self.doc['photos'].append(base)
        self.doc['base']=dict(base,origin='external')
        self.doc['photos'][0]['pairs']=[dict(source=[3,4],target=[2,5])]
        self.save()
        self.source.rename(self.root/'detached.tif')
        loaded=processing.restore(self.project)
        self.assertTrue(loaded['base']['offline'])
        self.assertTrue(loaded['photos'][0]['pairs'])
        self.assertTrue(project_session.relink_file(loaded,loaded['photos'][0],self.root/'detached.tif'))
        self.assertNotIn('offline',loaded['base'])
        self.assertTrue(loaded['photos'][0]['pairs'])

    def test_remove_single_purpose_keeps_other_role(self):
        other=self.photo(self.source,'pano',content_role='sky',role_confirmed_by='manual')
        self.doc['photos'].append(other)
        before=deepcopy(other)
        project_session.remove(self.doc,{self.doc['photos'][0]['id']})
        self.assertEqual(self.doc['photos'],[before])
        self.assertEqual(self.source.read_bytes(),b'original tiff content')

    def test_three_generations_and_restore_without_original_workdir(self):
        for revision in range(4):
            self.doc['width']=100+revision
            self.capture()
        path=self.host.recovery_path
        index=project_recovery.read_json(path)
        self.assertEqual(len(index['generations']),3)
        objects=self.home/'objects'
        self.assertEqual(len(list(objects.glob('*.record'))),3)
        self.assertEqual(len(list(objects.glob('*.blob'))),1)
        self.folder.rename(self.root/'uncached')
        restored=processing.restore(path,recovery=True)
        self.assertEqual(restored['width'],103)
        self.assertEqual(Path(restored['photos'][0]['thumb']).read_bytes(),b'common preview')
        self.assertEqual(restored['photos'][0]['sha256'],sha256(self.source.read_bytes()).hexdigest())
        (objects/index['generations'][0]).write_bytes(b'partial write')
        self.assertEqual(processing.restore(path,recovery=True)['width'],102)

    def test_fallback_uses_valid_generation_source_and_scope(self):
        self.host.task_scope='a'*32
        self.host.recovery_source={'path':'first.mcproj'}
        self.capture()
        self.host.task_scope='b'*32
        self.host.recovery_source={'path':'second.mcproj'}
        self.doc['width']=1234
        self.capture()
        path=self.host.recovery_path
        latest=project_recovery.read_json(path)['generations'][0]
        file=self.home/'objects'/latest
        record=project_recovery.read_json(file)
        record['document']['width']=4321
        project_recovery._write(file,record)
        selected={}
        doc=processing.restore(path,recovery=True,selected_record=selected)
        self.assertEqual(selected,dict(source={'path':'first.mcproj'},scope='a'*32))
        self.assertNotEqual(doc['width'],4321)

    def test_no_space_retains_recoverable_assets(self):
        self.capture()
        path=self.host.recovery_path
        blob,=list((self.home/'objects').glob('*.blob'))
        saved=path.read_bytes(),blob.read_bytes()
        with patch.object(project_recovery,'_copy',side_effect=OSError(28,'disk full')):
            with self.assertRaisesRegex(OSError,'保留原恢复副本'):
                processing.restore(path,recovery=True)
        self.assertEqual(saved,(path.read_bytes(),blob.read_bytes()))
        doc=processing.restore(path,recovery=True)
        self.assertEqual(Path(doc['photos'][0]['thumb']).read_bytes(),self.preview.read_bytes())

    def test_crash_between_publication_and_saved_callback(self):
        self.capture()
        path=self.host.recovery_path
        with ProjectLock(self.project) as guard:
            def intent(target,signature):
                project_recovery.saving(path,target,signature,self.host.recovery_record)
                self.assertEqual(project_recovery.metadata(path),(None,None))
            guard.before_publish=intent
            processing.save(self.doc,path=self.project,guard=guard)
        with self.assertRaisesRegex(ValueError,'完整保存'):
            project_recovery.metadata(path)
        self.project.rename(self.project.with_stem('moved'))
        self.assertEqual(project_recovery.metadata(path),(None,None))

    def test_same_timestamp_changed_original_is_offline(self):
        self.save()
        before=self.source.stat()
        self.source.write_bytes(b'x'*before.st_size)
        os.utime(self.source,ns=(before.st_atime_ns,before.st_mtime_ns))
        self.assertTrue(processing.restore(self.project)['photos'][0]['offline'])

    def test_corrupt_attachment_degrades_to_usable_document(self):
        self.capture()
        objects=self.home/'objects'
        blob,=list(objects.glob('*.blob'))
        blob.write_bytes(b'wrong preview!')
        restored=processing.restore(self.host.recovery_path,recovery=True)
        self.assertNotIn('thumb',restored['photos'][0])
        self.assertTrue(any('恢复附件缺失或损坏' in issue['reason'] for issue in restored['issues']))
        self.assertTrue(restored['photos'][0]['enabled'])

    def test_undo_to_saved_fences_inflight_write_and_redo_retries(self):
        self.host.saved_doc=deepcopy(self.doc)
        self.doc['photos'][0]['enabled']=False
        self.capture()
        original=project_recovery.capture
        entered=Event()
        permit=Event()
        self.doc['width']=500

        def delayed(*args):
            entered.set()
            if not permit.wait(5):
                raise RuntimeError('recovery test timed out')
            return original(*args)

        with patch.object(project_recovery,'capture',delayed):
            project_session.snapshot(self.host)
            self.assertTrue(entered.wait(5))
            edited=self.host.doc
            self.host.doc=deepcopy(self.host.saved_doc)
            try:
                project_session.snapshot(self.host)
                self.assertFalse(self.host.recovery_path.exists())
            finally:
                permit.set()
            self.assertFalse(self.host.recovery_writer.result.result(timeout=5)[1])
            project_session.snapshot(self.host)
        self.assertFalse(self.host.recovery_path.exists())
        self.host.doc=edited
        self.capture()
        restored=processing.restore(self.host.recovery_path,recovery=True)
        self.assertEqual(restored['width'],500)

    def test_source_conflict_modified_same_timestamp_moved_and_missing(self):
        self.save()
        expected=project_recovery.source_record(self.project)
        self.assertEqual(project_recovery.source_state(expected),'unchanged')
        original=self.project.read_bytes()
        before=self.project.stat()
        self.project.write_bytes(bytes([0])+original[1:])
        os.utime(self.project,ns=(before.st_atime_ns,before.st_mtime_ns))
        self.assertEqual(project_recovery.source_state(expected),'modified')
        self.project.write_bytes(original)
        os.utime(self.project,ns=(before.st_atime_ns,before.st_mtime_ns))
        moved=self.project.rename(self.root/'renamed.mcproj')
        self.assertEqual(project_recovery.source_state(expected),'moved')
        moved.unlink()
        self.assertEqual(project_recovery.source_state(expected),'missing')

    def test_review_flags_keep_signed_bytes_in_portable_project(self):
        base=self.photo(self.source,'base')
        self.doc['photos'].append(base)
        self.doc['base']=dict(base,origin='external')
        tiff=self.folder/'sky.tif'
        tiff.write_bytes(b'grayscale sky mask')
        flags=self.folder/'flags.tif'
        flags.write_bytes(b'grayscale review flags')
        matte=dict(path=str(tiff),stamp=processing.stamp(tiff),width=12,height=12,bits=8,channels=1)
        review=dict(matte,path=str(flags),stamp=processing.stamp(flags))
        self.doc['sky']=dict(matte,tiff=matte,review_flags=review,target=base['stamp'],
                             confirmed=True,coverage=.5,source='test',uncertain=None)
        self.save()
        self.folder.rename(self.root/'old-masks')
        opened=processing.restore(self.project)
        self.assertEqual(Path(opened['sky']['review_flags']['path']).read_bytes(),b'grayscale review flags')

    def test_legacy_snapshot_with_missing_thumbnail_still_opens(self):
        self.home.mkdir()
        snapshot=self.home/'previous.json'
        processing.write_json(snapshot,dict(format=project_recovery.LEGACY,document=self.doc,project=None))
        self.preview.unlink()
        loaded=processing.restore(snapshot,recovery=True)
        self.assertNotIn('thumb',loaded['photos'][0])
        self.assertTrue(loaded['photos'][0]['enabled'])


if __name__=='__main__':
    unittest.main()
