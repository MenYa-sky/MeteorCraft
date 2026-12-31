"""Safety checks using copies of managed files. Never clean the live cache."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import storage_service as tools
from processing import ENGINE,BASELINE,ROOT
from app_runtime import bind


class LocalTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bind(ENGINE,BASELINE)
        (ROOT/'.cache/finish82').mkdir(exist_ok=True,parents=True)

    def setUp(self):
        directory=TemporaryDirectory(dir=ROOT/'.cache/finish82',prefix='storage-')
        self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        context=patch.dict(os.environ,METEOR_CACHE_ROOT=str(self.root/'backend'),
                          METEOR_CONFIG_HOME=str(self.root/'config'))
        context.start()
        self.addCleanup(context.stop)
        work=patch.object(tools,'WORK',self.root)
        work.start()
        self.addCleanup(work.stop)
        from meteorcraft_ui.backend.settings import SettingsBackend
        self.service=SettingsBackend(ENGINE)
        self.service.storage.log_event('worker test')
        self.cache=self.service.storage.managed('cache')
        self.analysis=self.cache/'analysis'
        self.analysis.mkdir()
        self.item=self.analysis/('stars-'+'b'*64+'.npz')
        self.item.write_bytes(b'new')
        self.user=self.analysis/'preserve.tif'
        self.user.write_bytes(b'untouched')

    def test_changed_and_busy(self):
        plan=tools.execute(self.service,'plan','cache')
        self.assertEqual(len(plan['items']),1)
        self.item.write_bytes(b'changed')
        with self.assertRaises(ValueError):tools.execute(self.service,'apply','cache',plan)
        lease=self.service.storage.begin_task()
        try:
            with self.assertRaises(ValueError):tools.execute(self.service,'plan','logs')
        finally:self.service.storage.end_task(lease)
        self.assertTrue(self.item.exists())

    def test_cleanup_allowlist(self):
        os.link(self.user,self.analysis/('sky-'+'1'*64+'.npz'))
        for kind in ['logs','cache']:
            plan=tools.execute(self.service,'plan',kind)
            result=tools.execute(self.service,'apply',kind,plan)
            self.assertEqual(result['removed_count'],1)
            self.assertEqual(result['removed_bytes'],plan['bytes'])
            self.assertEqual(tools.execute(self.service,'plan',kind)['items'],[])
        self.assertEqual(self.user.read_bytes(),b'untouched')

    def test_export(self):
        from diagnostics_ui import save_log
        self.service.storage.log_event('test token=abcdef')
        job=self.root/('1'*32)
        job.mkdir()
        (job/'run.log').write_text('Traceback\nC:\\private\\path.tif',encoding='utf8')
        (job/'request.json').write_text('private request')
        text=tools.software_log(self.service)
        self.assertIn('Traceback',text)
        self.assertIn('worker test',text)
        for secret in ('abcdef','private request','private\\path.tif'):self.assertNotIn(secret,text)
        with self.assertRaises(ValueError):save_log(self.root/'bad.log',text)
        with patch('diagnostics_ui.ROOT',self.root/'isolated'), patch('diagnostics_ui.WORK',self.root/'backend'/'jobs'):
            with self.assertRaises(ValueError):save_log(self.user,text)
            dest=save_log(self.root/'new',text)
            with self.assertRaises(FileExistsError):save_log(dest,text)

    def test_display_language_preserves_data(self):
        from localization import tr,set_language
        set_language('en')
        try:
            self.assertEqual(tr('底图照片'),'Base photos')
            self.assertEqual(tr('素材.tif   ·   底图照片'),'素材.tif   ·   Base photos')
            self.assertEqual(tr(r'D:\工程\星空.tif'),r'D:\工程\星空.tif')
        finally:set_language('zh')
