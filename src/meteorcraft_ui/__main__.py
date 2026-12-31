from pathlib import Path
import runpy
root=Path(__file__).resolve().parents[2]
if root.name=="engine" and root.parent.name=="runtime":
    root=root.parents[1]
runpy.run_path(str(root/"launch.py"),run_name="__main__")
