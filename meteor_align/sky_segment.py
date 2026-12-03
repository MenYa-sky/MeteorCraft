"""可选本地 skyseg ONNX，固定权重校验；不用逐图 min-max 拉伸输出。"""
from pathlib import Path
import hashlib, logging, threading
import sys
import cv2
import numpy as np
from .image_input import read_image

MODEL=Path(__file__).resolve().parents[1]/'resources/models/skyseg.onnx'
SHA256='ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39'
_net=None
_gpu_session = None
_gpu_failed = False
_lock=threading.Lock()


def segment_probability(path):
    from .analysis_cache import get,put
    from .project import signature
    if not MODEL.exists():return None
    from .storage import config
    use_gpu = config()["gpu_sky"]
    key=(signature(path),SHA256,MODEL.stat().st_mtime_ns,use_gpu,'alpha-v2')
    cached=get('sky',path,key)
    if cached is not None:return cached
    value=_segment_probability(path,use_gpu)
    if signature(path)!=key[0]:raise ValueError('图像计算期间改变')
    put('sky',path,key,value);return value


def _model_bytes():
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("天空模型校验不符")
    return data


def _valid_mask(mask):
    return (mask.shape == (320, 320) and np.isfinite(mask).all()
            and mask.min() >= -.001 and mask.max() <= 1.001)


def _infer(blob, use_gpu):
    global _net, _gpu_session, _gpu_failed
    if use_gpu and not _gpu_failed:
        if _gpu_session is None:
            data = _model_bytes()
        provider = "CoreMLExecutionProvider" if sys.platform == "darwin" else "DmlExecutionProvider"
        try:
            if _gpu_session is None:
                import onnxruntime as ort
                if provider not in ort.get_available_providers():
                    raise RuntimeError(f"{provider} 设备不可用")
                options = ort.SessionOptions()
                options.enable_mem_pattern = False
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                _gpu_session = ort.InferenceSession(data, options, providers=[provider, "CPUExecutionProvider"])
                if provider not in _gpu_session.get_providers():
                    raise RuntimeError(f"{provider} 初始化失败")
            mask = _gpu_session.run(["1959"], {"input.1": blob})[0].squeeze()
            if not _valid_mask(mask):
                raise ValueError("GPU 天空概率图无效")
            return mask
        except Exception as error:
            logging.getLogger(__name__).warning("%s 不可用，改用 CPU：%s", provider, error)
            _gpu_session = None
            _gpu_failed = True
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(np.frombuffer(_model_bytes(), dtype=np.uint8))
    _net.setInput(blob)
    return _net.forward('1959').squeeze()


def _segment_probability(path, use_gpu=False):
    if not MODEL.exists():return None
    image = read_image(path)
    rgb = image[..., :3]
    if image.shape[2] == 4:
        rgb = np.where(image[..., 3:] > 0, rgb, 0)
    rgb = cv2.resize(rgb, (320, 320)).astype(np.float32) / 65535
    blob=((rgb-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype('float32')
    with _lock:
        mask = _infer(blob, use_gpu)
    if not _valid_mask(mask):
        raise ValueError("天空模型输出无效")
    return mask.copy()


def segment_summary(path):
    mask=segment_probability(path)
    if mask is None:return None
    sky=float((mask>.8).mean());ground=float((mask<.2).mean())
    return dict(sky_fraction=sky,ground_fraction=ground,uncertain_fraction=1-sky-ground,model_sha256=SHA256)


def combine_evidence(result,segmentation):
    result=dict(result);result['segmentation']=segmentation;result['method']='skyseg-and-stars-v3'
    s,g,u=[segmentation[k] for k in ('sky_fraction','ground_fraction','uncertain_fraction')]
    stars=result['star_candidates'];cells=result['occupied_cells']
    role='unclassified';reason='模型与星点证据不足或冲突，暗地面可能被模型误识别为天空'
    if u<.01 and s>.97 and g<.03 and stars>=80 and cells>=18:
        role='sky';reason='天空占绝大部分且星点广泛分布；少量地景不改变天空组归属，相关像素仍需排除'
        result['sky_edge_exclusion_suggested']=g>.005
    elif u<.15 and s>.005 and g>.005 and stars>=3:
        role='mixed';reason='分割模型同时发现天空与非天空区域，并有点状亮源支持；请检查地平线'
    elif u<.05 and s>.995 and stars>=80 and cells>=18:
        role='sky';reason='分割模型与广泛分布的星点共同支持星空；小块地景仍需预览核实'
    result.update(suggested_role=role,confidence='中' if role!='unclassified' else '低',reason=reason,scope='combined model and star evidence; suggestions only; night ground errors retained for review')
    return result
