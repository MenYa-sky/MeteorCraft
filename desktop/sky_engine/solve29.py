"""Development checkout only. Supply the pinned model to the isolated 1.3.1 solver."""
from pathlib import Path
import runpy
import sys

desktop = Path(__file__).resolve().parents[1]
engine = desktop.parent
sys.path[:0] = [str(desktop), str(engine), str(engine/'src')]
from resources import activate

import color_management
color_management.install(engine,solver=True)
activate(stars=False)
runpy.run_path(str(engine/'meteor_align/sky_engine/solve29.py'), run_name='__main__')
