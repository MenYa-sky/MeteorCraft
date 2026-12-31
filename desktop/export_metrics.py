"""Opt-in phase timings for the isolated desktop export acceptance runner."""
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def phases(data):
    from meteor_align import desktop_stitch as stitch, native29, panorama_encoding as encoder, desktop_framing as framing
    from meteor_align.sky_engine import render10
    original = render10.publish
    encode = stitch.encode_panorama
    render = native29.render_file
    write = encoder._write_pixels
    frame = framing.write_framed_tiff

    @contextmanager
    def publish(*args, **kwargs):
        with original(*args, **kwargs) as stage:
            start = perf_counter()
            yield stage
            end = perf_counter()
        data['fusion_s'] = end - start
        data['stage_close_s'] = perf_counter() - end

    def timer(key, fn):
        def timed(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            data[key] = perf_counter() - start
            return result
        return timed

    render10.publish = publish
    native29.render_file = timer('native_s', render)
    stitch.encode_panorama = timer('encode_s', encode)
    encoder._write_pixels = timer('write_pixels_s', write)
    framing.write_framed_tiff = timer('frame_s', frame)
    try:
        yield
    finally:
        render10.publish = original
        native29.render_file = render
        stitch.encode_panorama = encode
        encoder._write_pixels = write
        framing.write_framed_tiff = frame
        from meteor_align.render_resources import process_memory
        data.update(process_memory())
