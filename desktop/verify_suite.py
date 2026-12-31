import os, sys, unittest, ctypes, tempfile
from pathlib import Path

d=Path(__file__).resolve().parent
root=d.parent
if len(sys.argv)!=2 or not Path(sys.argv[1]).is_file():
    raise SystemExit('Usage: verify_suite.py <real meteor result.json>')
ctypes.WinDLL('msvcp140.dll',winmode=0x0200|0x0800)
tempdir=root/'.cache'/'integration'
tempdir.mkdir(exist_ok=True,parents=True)
tempfile.tempdir=str(tempdir)
os.environ.update(REAL_METEOR_DOC=str(Path(sys.argv[1]).resolve()),METEOR_PROJECT_DATA=str(tempdir/'data'),PROJECT8_TEST_ROOT=str(tempdir),PROJECT82_TEST_ROOT=str(tempdir),METEORCRAFT_TEST_CACHE_ROOT=str(tempdir),PROJECT8_ENGINE=str(root),QT_QPA_PLATFORM="offscreen",OPENCV_OPENCL_RUNTIME="disabled",METEOR_CACHE_ROOT=str(tempdir/'algo'),METEOR_CONFIG_HOME=str(tempdir/'settings'))
sys.path[:0]=[str(d),str(root),str(root/'src')]
mods=[
    'test_stage89',
    'test_solve82',
    'test_stars87',
    'test_delivery86',
    'test_recovery86',
    'test_hd86',
    'test_repair86',
    'test_color89',
    'test_fast83',
    'test_icc86',
    'test_local_stars',
    'test_meteor89',
    'test_project89',
    'test_qa90',
    'test_qa91',
    'test_qa92',
    'test_qa93',
    'test_qa94',
    'test_qa96',
    'test_qa97',
    'test_theme82',
    'test_project8',
    'test_project82',
]
mods.append('test_maintenance82')
suite=unittest.defaultTestLoader.loadTestsFromNames(mods)
with (tempdir/'tests.log').open('w',encoding='utf8') as log:
 r=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
print(r,[(str(t),e[-245:]) for t,e in r.errors+r.failures][:6],r.skipped);sys.exit(not r.wasSuccessful() or bool(r.skipped))
