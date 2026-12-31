"""Windows application bootstrap. Shared by source runs and the native launcher."""
import argparse
import os
from pathlib import Path
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'desktop'))


def self_test(project, warp):
    import json
    import time
    from app_runtime import LOGS, STORE, bind, prepare_profile
    prepare_profile()
    os.environ.update(QT_QPA_PLATFORM='offscreen', METEOR_CONFIG_HOME=str(STORE/'settings'),
                      METEOR_CACHE_ROOT=str(STORE/'cache/backend'), METEOR_PROJECT_DATA=str(STORE/'runs'))
    from main import application, Window, qVersion, QMessageBox
    from PyQt6.QtCore import PYQT_VERSION_STR
    from processing import BASELINE, ENGINE, write_json
    from resources import FILES, checked
    import numpy as np
    app=application()
    def fail(*args, **kwargs):
        raise RuntimeError(str(args[-1]))
    QMessageBox.warning=QMessageBox.critical=fail
    errors=[]
    sys.excepthook=lambda *error: errors.append(''.join(traceback.format_exception(*error)))
    window=Window(warp)
    window.show()
    app.processEvents()
    try:
        if window.page or window.doc['photos'] or not window.canvas.gpu or not window.canvas.gpu.frames:
            raise RuntimeError('初始画布不可用')
        if project:
            if not window.open_slot(project):
                raise RuntimeError('工程打开失败')
            deadline=time.monotonic()+120
            while window.task and time.monotonic()<deadline:
                app.processEvents()
                time.sleep(.02)
            if window.task or window.last_error or not (window.last_save or window.doc.get('package')):
                raise RuntimeError(window.last_error or '工程未完成加载')
        bind(ENGINE,BASELINE)
        for name in FILES:
            checked(name)
        from meteor_align import sky_segment
        import imagecodecs
        import onnxruntime as ort
        mask=sky_segment._infer(np.zeros((1,3,320,320),np.float32),True)
        if not sky_segment._valid_mask(mask) or not imagecodecs.cms_profile('srgb'):
            raise RuntimeError('模型或 ICC 自检失败')
        if errors:raise RuntimeError(errors[0])
        report=dict(python=sys.version.split()[0],qt=qVersion(),pyqt=PYQT_VERSION_STR,
                    version='1.4.0',warp=window.canvas.gpu.warp,frames=window.canvas.gpu.frames,
                    ort=ort.__version__,directml=sky_segment._gpu_session is not None,
                    project=bool(project),photos=len(window.doc['photos']),page=window.page)
        write_json(STORE/'diagnostics'/'self-test.json',report,durable=True)
        return 0
    finally:
        # The probe never saves a migrated copy.
        window.confirm_leave=lambda:True
        window.close()
        app.processEvents()


def main():
    parser=argparse.ArgumentParser(prog='MeteorCraft')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--warp',action='store_true')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--project',type=Path)
    group.add_argument('file',nargs='?',type=Path)
    args=parser.parse_args()
    project=args.project or args.file
    if project:
        if project.suffix.lower()!='.mcproj' or not project.is_file():
            parser.error('请选择已有 .mcproj 工程')
        project=project.absolute()
    try:
        if args.self_test:
            return self_test(project,args.warp)
        sys.argv=[sys.argv[0]]+(['--warp'] if args.warp else [])+(['--project',str(project)] if project else [])
        runpy.run_path(str(ROOT/'desktop/main.py'),run_name='__main__')
    except Exception:
        from app_runtime import LOGS
        LOGS.mkdir(parents=True,exist_ok=True)
        with (LOGS/'startup.log').open('a',encoding='utf8') as output:
            traceback.print_exc(file=output)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
