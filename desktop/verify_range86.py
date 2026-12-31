"""Measure legitimate sRGB gamut limits separately from encoding precision."""
from verify_icc_pixels86 import (SUITE, ROOT, np, cms, json, Path, read, cv2, enc,
                                 color_management, TiffSource, Device, SRGB, view)


def entry(folder, pattern):
    file,=(SUITE/folder).glob(pattern+'-*.json')
    row=json.loads(file.read_bytes())
    if folder=='final':
        file=next(p for p in (SUITE/'precision'/file.name,SUITE/'records'/file.name) if p.is_file())
        data=json.loads(file.read_bytes())
        assert data['sha256']==row['sha256']
        row=data
    return read(Path(row['file']),row['sha256'])


def examine(key):
    source,icc=entry('final',key+'-tight-source')
    actual,srgb=entry('final',key+'-tight-srgb')
    previous,_=entry('records',key+'-tight-srgb')
    assert source.shape==actual.shape and np.array_equal(source[...,3],actual[...,3])
    count=outside=changed=peak=rounded=worst=0
    for y in range(0,len(source),128):
        raw=source[y:y+128]
        rgb=actual[y:y+128,:,:3]
        f=cms.cms_transform(np.ascontiguousarray(raw[...,:3]),icc,srgb,
           colorspace='RGB',outcolorspace='RGB',outdtype='float32',
           intent=cms.CMS.INTENT.RELATIVE_COLORIMETRIC,flags=cms.CMS.FLAGS.NOOPTIMIZE)
        valid=raw[...,3]>0
        count+=np.count_nonzero(valid)
        outside+=np.count_nonzero(valid & np.any((f<-.5/65535)|(f>1+.5/65535),axis=2))
        delta=cv2.absdiff(rgb,previous[y:y+128,:,:3])
        changed+=np.count_nonzero(valid & np.any(delta!=0,axis=2))
        peak=max(peak,int(delta.max()))
        errors=cv2.absdiff(rgb,np.rint(f.clip(0,1)*65535).astype(np.uint16))
        worst=max(worst,int(errors.max()))
        rounded+=np.count_nonzero(errors>1)
    result=dict(valid=count,outside=outside,changed=changed,max_change=peak,
                float_peak=worst,float_over_one=rounded)
    print(key,result,flush=True)
    (SUITE/('range-'+key+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    assert worst<=1


def local_contrast():
    """Locate high-contrast outliers independently of the smoothed metrics."""
    color_management.install(ROOT)
    out={}
    for key in ('srgb','prophoto','p3'):
        home=Path(json.loads((SUITE/('refined-'+key+'.json')).read_bytes()))
        src=TiffSource(home/'tight/overview.tif')
        f,=(SUITE/'final').glob(key+'-tight-srgb-*.json')
        row=json.loads((SUITE/('records' if key=='srgb' else 'precision')/f.name).read_bytes())
        pixels,target=read(Path(row['file']),row['sha256'])
        w,h=src.width,src.height
        reduced=cv2.resize(pixels,(w,h),interpolation=cv2.INTER_AREA)
        del pixels
        dev=Device(None)
        dev.begin(w,h)
        dev.layer(src.uid,src.overview,(0,0,w,h),(0,0,w,h))
        after=dev.read(linear=True).astype(np.float32)
        dev.close()
        mask=cv2.erode(((after[...,3]>.999)&(reduced[...,3]>65520)).astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        full=enc._convert_rgb(reduced[...,:3],target,SRGB).astype(np.float32)/65535
        a,b=map(lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2Lab),(view(after),full))
        delta=np.linalg.norm(a-b,axis=2)*mask
        y,x=np.unravel_index(delta.argmax(),delta.shape)
        l=b[...,0]
        contrast=cv2.dilate(l,np.ones((5,5),np.uint8))-cv2.erode(l,np.ones((5,5),np.uint8))
        high=delta>10
        out[key]=dict(x=int(x),y=int(y),w=w,h=h,peak=float(delta[y,x]),contrast=float(contrast[y,x]),
           lightness=[float(z[y,x,0]) for z in (a,b)],over10=int(high.sum()),tested=int(mask.sum()),
           local_contrast_over10=float(np.mean(contrast[high]>10)))
        print(key,out[key])
    (SUITE/'peaks.json').write_text(json.dumps(out,indent=2),encoding='utf8')


if __name__=='__main__':
    local_contrast()
    for name in ('prophoto','p3'):
        examine(name)
