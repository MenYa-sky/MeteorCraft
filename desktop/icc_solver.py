"""Launch the pinned native solver with the same verified ICC support as its parent."""
from pathlib import Path
import runpy
import sys

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from app_runtime import engine_path
    import color_management
    engine=engine_path()
    sys.path[:0]=[str(engine/'src'),str(engine)]
    color_management.install(engine,solver=True)
    runpy.run_path(str(engine/'meteor_align'/'sky_engine'/'solve29.py'),run_name='__main__')
