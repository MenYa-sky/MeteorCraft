"""Reproduce the four combined framing tests using the standalone application."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_frame84 import ROOT, run

SUITE = ROOT/'artifacts'/'combo85'
CASES = dict(keep=dict(yaw=4, rotation=7,pitch=3,roll=-4,zoom=.95,left=2,right=1,top=3,bottom=4),
     reverse=dict(yaw=-12,rotation=-9,pitch=-5,roll=6,zoom=.97,left=3,right=2,top=4,bottom=2),
     tight=dict(yaw=6, rotation=12,pitch=5,roll=-6,zoom=1.18,left=7,right=5,top=6,bottom=9),
     edge=dict(yaw=4, rotation=1.2,pitch=3,roll=-4,zoom=.99,left=.5,right=.5,top=1,bottom=1))

if __name__ == '__main__':
    source, destination, case = sys.argv[1:]
    run(Path(source).resolve(strict=True),Path(destination).absolute(),'fast',case,
        suite=SUITE,cases=CASES)
