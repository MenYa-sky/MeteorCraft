"""Time synchronized D3D11 work under identical geometry, not a desktop frame-rate claim."""
from verify_stars87 import R,Device,TiffSource,framing,np,perf_counter,json


def measure(key):
    src=TiffSource(R/key/'overview.tif')
    spec=framing.unpack((R/key/'checked/tight/geometry.mcs').read_bytes())[1]
    image=src.framing_overview
    detail=image.detail
    records={}
    for enabled in (False,True):
        device=Device(None)
        try:
            assert not device.warp
            image.detail=detail if enabled else None
            label='detail' if enabled else 'classic'
            timings=[]
            start=device.uploads
            # Keep target dimensions fixed. Force completion by reading every
            # offscreen image back, including the final fitted presentation.
            for i in range(85):
                angle=np.deg2rad((i%35)*.07)
                rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
                target=dict(spec['target'],axes=rot@spec['target']['axes'])
                first=perf_counter()
                device.begin(1254,731)
                device.panorama(label,image,(28,-83.25,1198,948),(0,0,1254,731),dict(spec,target=target),
                                False,overview_grid=True,encoding=src.framing_encoding)
                device.read(linear=True)
                timings.append((perf_counter()-first)*1000)
            assert device.uploads-start==1+int(enabled)
            assert np.percentile(timings[5:],95)<16.67, 'steady offscreen time exceeded 16.67 ms'
            records[label]=dict(first=timings[0],p50=float(np.median(timings[5:])),
              p95=float(np.percentile(timings[5:],95)),peak=max(timings[5:]),uploads=device.uploads-start,
              resident=device.resident,steady_count=len(timings)-5)
        finally:
            device.close()
    print(key,records,flush=True)
    (R/key/'speed.json').write_text(json.dumps(records,indent=2),encoding='utf8')


if __name__=='__main__':
    for key in ('srgb','prophoto','p3','adobe'):
        measure(key)
