"""Validated panorama canvas coordinates."""
from .i18n import tr
import numpy as np
from .relative_panorama import canvas_frame_name, coordinate_frame


def canvas_from_payload(payload,_depth=0):
    if _depth>3:raise ValueError(tr('画布嵌套过深'))
    projection=payload.get('projection')
    frame = payload.get('frame')
    if (not canvas_frame_name(frame)
            or payload.get('pixel_convention')!='0-based_pixel_center'):
        raise ValueError(tr('内部底图需要已标识的球面像素中心画布'))
    if projection in ('framed_local_v1','scaled_native_v1'):
        from .local_framing import FramedCanvas
        from .scaled_canvas import ScaledCanvas
        base=canvas_from_payload(payload['base'],_depth+1)
        if coordinate_frame(base) != frame:
            raise ValueError(tr('嵌套画布坐标系不一致'))
        canvas=FramedCanvas(base,payload['framing']) if projection=='framed_local_v1' else ScaledCanvas(base,payload['size'],pixel_cells=payload.get('pixel_cells',False))
        if canvas.size!=payload['size']:raise ValueError(tr('构图画布尺寸与参数不一致'))
        canvas.image_width_px,canvas.image_height_px=canvas.size
        return canvas
    from .projection_family import LOCAL,canvas_class
    if projection not in LOCAL:raise ValueError(tr('不支持的内部底图投影'))
    center=np.asarray(payload['center_deg'],float)
    origin=np.asarray(payload['origin_plane'],float)
    size=np.asarray(payload['size'])
    scale=float(payload['units_per_pixel']);angle=float(payload.get('rotation_deg',0))
    if (center.shape!=(2,) or origin.shape!=(2,) or size.shape!=(2,)
            or not np.isfinite(np.r_[center,origin,size,scale,angle]).all()
            or abs(center[1])>90 or scale<=0 or np.any(size<2) or np.any(size!=size.astype(int))):
        raise ValueError(tr('全景画布参数无效'))
    if not isinstance(payload.get('mirror_x',False),bool):raise ValueError(tr('画布方向参数无效'))
    cls=canvas_class(projection)
    canvas=cls(center.tolist(),origin,scale,size.astype(int).tolist(),angle,payload.get('mirror_x',False))
    canvas.coordinate_frame = frame
    canvas.image_width_px,canvas.image_height_px=canvas.size
    return canvas
