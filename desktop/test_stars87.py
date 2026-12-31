"""Small deterministic guards for auxiliary detail, coverage, budget and legacy TIFFs."""
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import tifffile

import panorama_detail as detail


class DetailTests(TestCase):
    def setUp(self):
        self.raw=np.full((80,48,4),65535,np.uint16)
        self.raw[...,:3]=5242
        self.small=np.zeros((20,12,4),np.uint16)
        self.small[6:13,:,3]=65535
        self.small[6,1,3]=3720

    def test_inside_only(self):
        alpha=self.small[...,3].copy()
        tag=detail.attachment(self.raw,self.small)
        np.testing.assert_array_equal(alpha,self.small[...,3])
        self.assertTrue((self.small[alpha==65535,:3]==5242).all())
        self.assertFalse(self.small[alpha<65535,:3].any())
        with BytesIO() as io:
            tifffile.imwrite(io,self.small,photometric='rgb',extratags=[tag])
            io.seek(0)
            with tifffile.TiffFile(io) as tif:
                y,layer=detail.detail(tif.pages[0])
        self.assertEqual(y,16)
        np.testing.assert_array_equal(layer,self.raw[16:60])

    def test_unknown_and_invalid_headers(self):
        page=SimpleNamespace(tags={},imagewidth=12,imagelength=20)
        self.assertIsNone(detail.detail(page))
        for dims in [(48,80,80,1),(48,80,0,2),(49,80,0,1),(48,80,0,0)]:
            value=detail.HEADER.pack(detail.MAGIC,*dims)+bytes(48*8)
            page.tags[detail.TAG]=SimpleNamespace(dtype=7,count=len(value),value=value)
            self.assertIsNone(detail.detail(page))
        page.tags[detail.TAG]=SimpleNamespace(dtype=7,count=detail.LIMIT+100)
        self.assertIsNone(detail.detail(page))

    def test_budget_falls_back_without_mutation(self):
        before=self.small.copy()
        with patch.object(detail,'LIMIT',128):
            self.assertIsNone(detail.attachment(self.raw,self.small))
        np.testing.assert_array_equal(before,self.small)
        self.assertIsNone(detail.resolve(before,None,{},False))

    def test_cpu_stripes_preserve_coverage(self):
        mask=np.tile(self.small,(10,1,1))
        expected=mask[...,3].copy()
        y,x=np.indices(mask.shape[:2],dtype=np.float32)
        detail.integrate_cpu(mask,(0,np.tile(self.raw,(10,1,1))),x,y,False)
        np.testing.assert_array_equal(mask[...,3],expected)
        self.assertTrue((mask[expected==65535,:3]==5242).all())
        self.assertFalse(mask[expected<65535,:3].any())
