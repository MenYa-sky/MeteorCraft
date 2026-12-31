"""Header-only intake, per-image classification and late result safety."""
import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from background_classification import merge_result
from material_classification import confirm
from intake import Intake
from processing import fresh, classification_block, validate


class IntakeTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=os.environ['TEMP'])
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'stars.tif'
        tifffile.imwrite(self.path,np.arange(12*12*3,dtype=np.uint16).reshape(12,12,3),photometric="rgb")

    def intake(self, role='pano', doc=None, paths=None):
        job=Intake(doc or fresh(),role=role,paths=paths or [self.path])
        result=job.future.result(5)
        self.assertIs(job.finish(),result)
        return job,result

    def test_headers_without_decode_and_review(self):
        with patch('tiff_reader.TiffRaster.read',side_effect=AssertionError("decoded")):
            job,doc=self.intake('meteor')
        photo=doc['photos'][0]
        self.assertNotIn('thumb',photo)
        self.assertNotIn('classification_suggestion',photo)
        self.assertTrue(classification_block(photo))
        self.assertEqual(job.incoming,[photo['id']])
        validate(doc)
        photo['thumb']=str(self.path)
        with self.assertRaises(ValueError):validate(doc)

    def test_duplicate_preserves_manual_role_and_id(self):
        first,doc=self.intake()
        confirm(doc,doc['photos'][0],'mixed')
        again,copy_doc=self.intake(doc=doc,paths=[self.path,self.path])
        self.assertEqual(copy_doc,doc)
        self.assertFalse(again.incoming)
        tifffile.imwrite(self.path,np.zeros((10,12,3),np.uint8),photometric="rgb")
        newer,new_doc=self.intake(doc=doc)
        self.assertEqual(first.incoming,newer.incoming)
        self.assertEqual(new_doc['photos'][0]['content_role'],'unclassified')

    def test_bad_ifd_grayscale_and_partial_batch(self):
        multi=self.path.with_name('multiple.tif')
        grey=self.path.with_name('gray.tif')
        broken=self.path.with_name('truncated.tif')
        broken.write_bytes(self.path.read_bytes()[:-12])
        tifffile.imwrite(multi,np.zeros((2,8,8,3),np.uint8),photometric="rgb")
        tifffile.imwrite(grey,np.zeros((8,8),np.uint16))
        _,doc=self.intake(paths=[multi,grey,broken,self.path])
        self.assertEqual(len(doc['issues']),3)
        self.assertEqual(len(doc['photos']),1)
        job,ha=self.intake("ha",paths=[grey])
        self.assertEqual(ha['photos'][0]['channels'],1)
        self.assertFalse(job.incoming)

    def test_cancel_before_publish(self):
        doc=fresh()
        job=Intake(doc,paths=[self.path],role='pano')
        job.future.result(5)
        job.cancel()
        with self.assertRaises(InterruptedError):job.finish()
        self.assertEqual(doc,fresh())

    def test_field_patch_preserves_edits_and_rejects_stale_inputs(self):
        _,doc=self.intake('meteor')
        photo=doc['photos'][0]
        source=copy.deepcopy(photo)
        data=dict(id=photo['id'],stamp=photo['stamp'],fields=dict(content_role='sky',
            role_confirmed_by='automatic_intake',enabled=False,separation=1))
        for override in [dict(enabled=False),dict(role='ha'),dict(id='other'),dict(role_confirmed_by='user'),
                         dict(content_role='ground'),dict(stamp=['stale']),dict(classification_suggestion={'error':'failed'})]:
            row=dict(photo,**override)
            self.assertFalse(merge_result(row,source,data,doc))
        photo['separation']=33
        self.assertTrue(merge_result(photo,source,data,doc))
        self.assertEqual(photo['separation'],33)
        self.assertTrue(photo['enabled'])
        self.assertFalse(classification_block(photo))
        self.assertFalse(merge_result(photo,source,data,doc))
        self.path.write_bytes(b'changed')
        self.assertFalse(merge_result(dict(source),source,data,doc))


if __name__=='__main__':
    unittest.main()
