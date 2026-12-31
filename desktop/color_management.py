"""Color-managed profiles for isolated Lab panorama jobs. Keep the pinned engine read-only."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import struct
import subprocess


def _prophoto_curve(data):
    # Qt may equate a pure gamma profile with its own ProPhoto RGB space
    # even though the latter has a linear toe. Check all three actual TRCs.
    if len(data)<132 or int.from_bytes(data[:4],'big')!=len(data):
        return False
    count=int.from_bytes(data[128:132],'big')
    if 132+12*count>len(data):
        return False
    expected=struct.pack('>4sIHH5i', b'para',0,3,0,round(1.8*65536),65536,0,4096,2048)
    found=set()
    for i in range(count):
        key,start,length=struct.unpack_from('>4sII',data,132+12*i)
        if key in (b'rTRC',b'gTRC',b'bTRC'):
            if key in found or data[start:start+length]!=expected:
                return False
            found.add(key)
    return len(found)==3


def encoding(space, data):
    """Codes shared with PanoramaShader.inc. Unmatched profiles stay on Qt."""
    from PyQt6.QtGui import QColorSpace as S
    if not space.isValid() or space.transformModel()!=S.TransformModel.ThreeComponentMatrix:
        return 0
    primaries, curve = space.primaries(), space.transferFunction()
    if primaries==S.Primaries.SRgb and curve==S.TransferFunction.SRgb:
        return 2
    if (primaries==S.Primaries.AdobeRgb and curve==S.TransferFunction.Gamma
            and abs(space.gamma()-563/256)<1e-5):
        return 1
    if primaries==S.Primaries.DciP3D65 and curve==S.TransferFunction.SRgb:
        return 3
    if primaries==S.Primaries.ProPhotoRgb:
        if curve==S.TransferFunction.Gamma and abs(space.gamma()-461/256)<1e-5:
            return 4
        if curve==S.TransferFunction.Custom and _prophoto_curve(data):
            return 5
    return 0


@lru_cache(maxsize=16)
def wide(data):
    from PIL import ImageCms
    from PyQt6.QtGui import QColorSpace
    if (not isinstance(data,bytes) or len(data)<132 or data[36:40]!=b'acsp'
            or int.from_bytes(data[:4],'big')!=len(data)):
        return None
    profile=ImageCms.ImageCmsProfile(BytesIO(data))
    if profile.profile.xcolor_space.strip()!='RGB' or not profile.profile.is_matrix_shaper:
        return None
    code=encoding(QColorSpace.fromIccProfile(data),data)
    if code not in (3,4,5):
        return None
    srgb=ImageCms.createProfile('sRGB')
    ImageCms.buildTransform(profile,srgb,'RGB','RGB')
    ImageCms.buildTransform(srgb,profile,'RGB','RGB')
    return 'Display P3' if code==3 else 'ProPhoto RGB'


class _SolverProcess:
    """Only the native solver needs the same profile adapter in its child."""
    def __init__(self, engine):
        self.solver=engine/'meteor_align'/'sky_engine'/'solve29.py'

    def __getattr__(self,name):
        return getattr(subprocess,name)

    def Popen(self, args, **kwargs):
        if Path(args[-1])==self.solver:
            args=[*args[:-1],str(Path(__file__).with_name('icc_solver.py'))]
        return subprocess.Popen(args,**kwargs)


def install(engine, *, solver=False):
    from PIL import ImageCms
    import numpy as np
    from meteor_align import display_color, panorama_encoding as encoder
    if getattr(encoder,'_lab_icc86',False):
        return
    original_profile=encoder._profile
    original_target=encoder._target_encoding
    original_display=display_color.display_pixels
    original_convert=encoder._convert_rgb
    srgb=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()

    def convert(pixels,source,target):
        if not (wide(source) or wide(target)):
            return original_convert(pixels,source,target)
        # The default optimized CLUT linearly interpolates an entire dark
        # interval of the Windows gamma TRC. Evaluate the actual matrix/TRCs.
        cms=encoder.require_codec('CMS')
        return cms.cms_transform(np.ascontiguousarray(pixels,dtype=np.uint16),source,target,
            colorspace='RGB',outcolorspace='RGB',outdtype='uint16',
            intent=cms.CMS.INTENT.RELATIVE_COLORIMETRIC,flags=cms.CMS.FLAGS.NOOPTIMIZE)

    def profile(page):
        data=page.tags.valueof(34675)
        if data:
            try:
                name=wide(data)
            except (TypeError,OSError,ValueError,ImageCms.PyCMSError) as exc:
                raise ValueError('无法验证全景 ICC 转换') from exc
            if name:
                return data,name
        accepted,name=original_profile(page)
        # Do not trust a standard name when the actual transfer curve or
        # primaries would select a different display and export path.
        from PyQt6.QtGui import QColorSpace
        if encoding(QColorSpace.fromIccProfile(accepted),accepted)!=(1 if name=='Adobe RGB (1998)' else 2):
            raise ValueError('ICC 名称与实际色度或传递曲线不符，请先统一素材配置')
        return accepted,name

    def target(values, source, name):
        if not source or not wide(source):
            return original_target(values,source,name)
        keep=values['color']=='source'
        matte=None
        if values['format']=='jpeg':
            matte=np.array(list(bytes.fromhex(values['background'][1:])),np.uint16).reshape(1,1,3)*257
            if keep:
                matte=encoder._convert_rgb(matte,srgb,source)
            matte=matte.astype(np.uint32)
        return source if keep else srgb, matte

    def display(pixels,linear,profile=None):
        if profile and wide(profile):
            out=np.empty(pixels.shape,np.uint8)
            rgb=encoder._convert_rgb(pixels[...,:3],profile,srgb)
            out[...,:3]=encoder._TO_UINT8[rgb]
            out[...,3:]=encoder._TO_UINT8[pixels[...,3:]]
            return out
        return original_display(pixels,linear,profile)

    encoder._profile=profile
    encoder._convert_rgb=convert
    encoder._target_encoding=target
    display_color.display_pixels=display
    if not solver:
        from meteor_align import native29, stitch_meteor_layer
        # The legacy meteor compositor chooses its transfer with a boolean.
        # Keep its own gate until it supports wide-gamut panorama layers.
        stitch_meteor_layer._profile=original_profile
        native29.subprocess=_SolverProcess(engine)
    encoder._lab_icc86=True
