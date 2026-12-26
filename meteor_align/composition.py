"""Composition changes only the output camera, never source calibration."""
from .i18n import tr
import numpy as np
import cv2
from .panorama_target import canvas_from_payload
from .panorama import StereoCanvas


DEFAULTS=dict(rotation_deg=0.,zoom=1.,horizontal=0.,vertical=0.)


def composition_canvas(project,width):
    values={**DEFAULTS,**project.get('panorama',{}).get('composition',{})}
    if not all(np.isfinite(float(v)) for v in values.values()):raise ValueError(tr('构图参数必须是有限数值'))
    if not .5<=values['zoom']<=2 or abs(values['horizontal'])>30 or abs(values['vertical'])>30 or abs(values['rotation_deg'])>180:
        raise ValueError(tr('构图参数超出支持范围'))
    base=canvas_from_payload(project['scene']['canvas'])
    center=base.center
    if values['horizontal'] or values['vertical']:
        # Select a new direction relative to the original projection center.
        pixel=-base.origin/base.scale+np.array([values['horizontal'],values['vertical']])/100*(np.array(base.size)-1)
        center=base.pixel_to_sky_points(pixel[None,:])[0].tolist()
    extent=float(project['scene']['render_options']['extent'])/values['zoom']
    return StereoCanvas(center,[-extent,-extent],2*extent/(width-1),[width,width],values['rotation_deg'])


def preview_composition(image,original_payload,target):
    source=canvas_from_payload(original_payload)
    w,h=target.size;yy,xx=np.mgrid[:h,:w]
    coordinates=source.sky_to_pixel_points(target.pixel_to_sky_points(np.column_stack((xx.ravel(),yy.ravel()))))
    coordinates=(coordinates+.5)*[image.shape[1]/source.size[0],image.shape[0]/source.size[1]]-.5
    coordinates[~np.isfinite(coordinates).all(axis=1)]=-1000
    coordinates=coordinates.astype('float32').reshape(h,w,2)
    return cv2.remap(image,coordinates[:,:,0],coordinates[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
