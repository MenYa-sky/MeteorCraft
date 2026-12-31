"""Use the pinned native tile renderer with a memory canvas in a single job process."""
from contextlib import contextmanager
import numpy as np
import tifffile


def render(state, size, work, result, meter, ctx, estimates):
    from meteor_align import desktop_framing as framing, desktop_stitch as stitch, native29
    from meteor_align.render_resources import available_memory
    from meteor_align.sky_engine import render10
    raw, spec = framing.unpack(state.data)
    if not native29.native(raw):
        return False
    dims = framing.raw_size(spec,size) if spec else size
    required = 8*dims[0]*dims[1]
    if required > min(2_000_000_000,(available_memory() or 0)//6):
        return False
    head = native29.head(raw)
    spill = sum(stitch._decoded_source_bytes(tuple(s)) for s in head["sources"])
    ctx.space(32_000_000+spill,output_bytes=max(estimates[1],8*size[0]*size[1]+65536))
    if result.exists() or result.is_symlink() or any(work.iterdir()):
        raise ValueError("原片重算需要独立工作目录")
    stitch._input_details(state.paths)
    frame = {}

    @contextmanager
    def publish(final,folder,fixed,h,w,cancel,validate,icc):
        if not fixed or (w,h)!=tuple(dims) or not icc:
            raise ValueError("原片重算网格或 ICC 不符")
        ctx.check()
        pixels = np.empty((h,w,4),np.uint16)
        crop = []
        yield pixels,crop
        if crop != [0,0,w,h]:
            raise ValueError("原片重算范围不符")
        validate()
        ctx.check()
        frame.update(pixels=pixels,icc=icc)

    @contextmanager
    def stripe(pixels,top,bottom,mode="r+"):
        if isinstance(pixels,np.memmap):
            with original[1](pixels,top,bottom,mode) as view:
                yield view
        else:
            yield pixels[top:bottom]

    # A worker runs exactly one computation. All tile threads join before
    # render_file returns, even on cancellation. Never patch the desktop process.
    original = render10.publish,render10.stripe
    try:
        render10.publish,render10.stripe = publish,stripe
        native29.render_file(raw,state.paths,dims,work,meter,ctx.cancelled)
    finally:
        render10.publish,render10.stripe = original

    pixels = frame["pixels"]
    w,h = size
    output = tifffile.memmap(result,shape=(h,w,4),dtype=np.uint16,photometric="rgb",
                             extrasamples="unassalpha",iccprofile=frame["icc"],metadata=None,
                             resolution=(300,300),bigtiff=w*h*8>=3_500_000_000)
    try:
        if spec:
            from export_fast import sample_frame
            pixels.flags.writeable = False
            sample_frame(pixels, output, spec, stitch._composition_parts(raw)[-1],
                         ctx.cancelled, lambda y: ctx.progress(f"写入构图 {y}/{h}"))
        else:
            for y in range(0,h,512):
                ctx.check()
                ctx.progress(f"写入构图 {y}/{h}")
                b = min(y+512,h)
                output[y:b]=pixels[y:b]
        output.flush()
    finally:
        output._mmap.close()
    ctx.check()
    return True


def render_tiff(state,size,opts,work,result,meter,ctx):
    from meteor_align import desktop_stitch as stitch
    native=tuple(state.pano["native"])
    estimates=stitch.export_requirements(state.data,native,opts)
    try:
        if hasattr(ctx,"render_space"):ctx.render_space(estimates)
        else:ctx.space(sum(estimates))
    except ValueError:
        if render(state,size,work,result,meter,ctx,estimates):
            return
        raise
    from meteor_align import desktop_framing
    from export_fast import accelerate
    if desktop_framing.unpack(state.data)[1]:
        with accelerate(state.data, size, opts.get("bits", 16), {}):
            stitch.render_export(state.paths,state.data,native,opts,work,result,meter,ctx.cancelled)
    else:
        stitch.render_export(state.paths,state.data,native,opts,work,result,meter,ctx.cancelled)
