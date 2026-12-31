"""Windows Lab checks for profile selection, dark tones and refusal paths."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile
from PyQt6.QtGui import QColorSpace as S, QImage
from meteor_align import panorama_encoding as enc
from app_runtime import engine_path
import color_management


def profile(name):
    return bytes(S(name).iccProfile())


class ICC86(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        color_management.install(engine_path())
        cls.pro=(Path(os.environ['SystemRoot'])/'System32/spool/drivers/color/ProPhoto.icm').read_bytes()
        cls.p3=profile(S.NamedColorSpace.DisplayP3)
        cls.qtpro=profile(S.NamedColorSpace.ProPhotoRgb)

    def test_curves(self):
        for data,code in [(self.pro,4),(self.p3,3),(self.qtpro,5),
                          (profile(S.NamedColorSpace.SRgb),2),
                          (profile(S.NamedColorSpace.SRgbLinear),0)]:
            self.assertEqual(color_management.encoding(S.fromIccProfile(data),data),code)
        other=S(S.Primaries.DciP3D65,S.TransferFunction.Gamma,2.6)
        self.assertIsNone(color_management.wide(bytes(other.iccProfile())))
        self.assertFalse(color_management._prophoto_curve(self.qtpro[:-1]))

    def test_invalid_and_mixed(self):
        from meteor_align.sky_engine.output22 import profile as validate
        from meteor_align.stitch_meteor_layer import meteor_profile
        with TemporaryDirectory() as tmp:
            paths=[]
            false_srgb=S(S.Primaries.SRgb,S.TransferFunction.Gamma,2.6)
            false_srgb.setDescription('sRGB IEC61966-2.1')
            for i,data in enumerate((self.pro,self.p3,None,self.pro[:94],bytes(false_srgb.iccProfile()))):
                path=Path(tmp)/f'profile{i}.tif'
                tifffile.imwrite(path,np.zeros((6,8,3),np.uint16),photometric='rgb',iccprofile=data)
                paths.append(path)
            self.assertEqual(validate(paths[:1]),self.pro)
            self.assertEqual(validate(paths[1:2]),self.p3)
            for invalid in (paths[:2],paths[2:3],paths[3:4],paths[4:]):
                with self.assertRaises(ValueError):
                    validate(invalid)
            with tifffile.TiffFile(paths[0]) as tif,self.assertRaises(ValueError):
                meteor_profile(tif.pages[0],False)

    def test_lcms_shadows(self):
        from meteor_align import display_color
        ramp=np.uint16([131,512,655,2047,2048,32768])
        rgba=np.repeat(ramp[None,:,None],4,axis=2)
        for icc,toe in [(self.pro,False),(self.qtpro,True)]:
            target,_=enc._target_encoding(dict(format='tiff',color='srgb'),icc,'ProPhoto RGB')
            rgb=enc._convert_rgb(rgba[...,:3],icc,target)
            linear=ramp.astype(float)/65535
            if toe:
                linear=np.where(linear<1/32,linear/16,linear**1.8)
            else:
                linear=linear**(461/256)
            output=65535*np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
            np.testing.assert_allclose(rgb[0,:,1],output,atol=5)
            thumb=display_color.display_pixels(rgba,False,icc)
            np.testing.assert_array_equal(thumb[...,:3],enc._TO_UINT8[rgb])
            np.testing.assert_array_equal(thumb[...,3],enc._TO_UINT8[rgba[...,3]])
            self.assertEqual(enc._target_encoding(dict(format='tiff',color='source'),icc,'')[0],icc)

    def test_shader(self):
        from tiles import rgba16
        import panorama_source
        from device import Device
        raw=(b'p f2 w160 h80 v360\ni f0\n'+panorama_source.stitch._COMPOSITION_INFO+
             b'{"bounds":[[0,0],[159,79]],"layers":[[160,80]],"wrap":true}\n')
        values=[[i,i,i,65535] for i in (131,512,655,2047,2048,32768)]
        values.extend([[65535,0,0,32768],[0,65535,0,65535],[0,0,65535,0],[11200,15500,18000,46982]])
        rgba=np.ascontiguousarray(np.repeat(np.array([values]*80,np.uint16),16,axis=1))
        image=QImage(rgba.data,160,80,160*8,QImage.Format.Format_RGBA64)
        spec=panorama_source.make_spec(raw,dict(projection='equirectangular',native=[160,80]),
                             panorama_source.framing.outline(rgba[...,3]),panorama_source.DEFAULT.copy())
        rect=(0,0,160,80)
        for warp in (False,True):
            gpu=Device(None,warp=warp)
            try:
                for data,code in ((self.pro,4),(self.qtpro,5),(self.p3,3)):
                    gpu.begin(160,80)
                    gpu.panorama(code,image,rect,rect,spec,True,overview_grid=True,encoding=code)
                    drag=gpu.read(linear=True).astype(float)
                    gpu.begin(160,80)
                    gpu.layer(('qt',code),rgba16(rgba,S.fromIccProfile(data)),rect,rect)
                    after=gpu.read(linear=True).astype(float)
                    self.assertLess(np.abs(drag-after).max(),.002)
                    if code in (4,5):
                        self.assertAlmostEqual(drag[40,40,1]*65535,16 if code==4 else 41,delta=1.)
            finally:
                gpu.close()

    def test_memory_fallback(self):
        from unittest.mock import patch
        import panorama_overview
        with patch.object(panorama_overview,'_rebuild',side_effect=MemoryError):
            self.assertEqual(panorama_overview.rebuild(b'd',b'p',[],lambda:False,str),(b'd',b'p'))
            with self.assertRaises(InterruptedError):
                panorama_overview.rebuild(b'd',b'p',[],lambda:True,str)
        with patch.object(panorama_overview,'_rebuild',side_effect=ValueError):
            with self.assertRaises(ValueError):
                panorama_overview.rebuild(b'd',b'p',[],lambda:False,str)

    def test_proxy_custom(self):
        from pano_preview import _preview_pixels
        ramp=np.full((2,3,4),32768,np.uint16)
        ramp[...,3]=65535
        y,x=np.mgrid[:2,:3].astype(np.float32)
        icc=profile(S.NamedColorSpace.SRgbLinear)
        result=_preview_pixels(ramp.astype(np.float32),x,y,False,icc)
        self.assertTrue(np.all(np.abs(result[...,:3].astype(int)-188)<=1))
        self.assertTrue(np.all(result[...,3]==255))
