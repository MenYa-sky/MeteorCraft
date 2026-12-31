"""Compare the fixed 4 degree wide scene and Gemini mattes with the pinned engine.

Accepts the Lab JSON outputs for the original full render, the framed full
delivery and the reviewed meteor scene. Run in a separate background process.
"""
import argparse
import json
from pathlib import Path
import os
from processing import ENGINE,BASELINE,ROOT
from app_runtime import bind
from resources import activate

parser=argparse.ArgumentParser()
parser.add_argument("original",type=Path)
parser.add_argument("framed",type=Path)
parser.add_argument("gemini",type=Path)
args=parser.parse_args()
cache=ROOT/".cache"/"stage82"
os.environ.update(METEOR_CACHE_ROOT=str(cache/"backend"),METEOR_CONFIG_HOME=str(cache/"config"))
bind(ENGINE,BASELINE)
activate(stars=False)

from meteor_align import auto_target_sky,target_sky
import tifffile as tf,numpy as np
doc=json.loads(args.gemini.read_bytes())
b=doc['base']
r=dict(flavor='external',image=b['path'],image_signature=b['stamp'],size=[b['width'],b['height']])
m=auto_target_sky.meteor_mask(r,lambda:False)
proj=dict(meteorcraft_ui=dict(selected_reference=r,target_sky_mask=m))
t=target_sky.load_mask(proj)
sky=target_sky.load_meteor_mask(proj)
print(t.shape,sky.shape)
for key,a in [('terrain',t),('tiff',sky)]:
 saved=tf.imread(doc['sky'][key]['path'])
 print(key,'different',np.count_nonzero(saved!=a),'max',abs(saved.astype('i')-a).max())
 assert np.array_equal(saved,a)
print('cloud-affected pixels',np.count_nonzero(t!=sky))
from meteor_align import desktop_framing as f,native29
prev=json.loads(args.original.read_bytes())
doc=json.loads(args.framed.read_bytes())
raw,spec=f.unpack(Path(doc['pano']['geometry']).read_bytes())
assert spec['values']['yaw']==4 and not spec['values']['pitch'] and not spec['values']['roll']
assert raw==Path(prev['pano']['geometry']).read_bytes()
assert f.raw_size(spec,tuple(doc['pano']['native']))==(prev['base']['width'],prev['base']['height'])
data=tf.imread(prev['base']['path'])
out=tf.imread(Path(doc['export']['directory'])/'base.tif')
h,w=out.shape[:2]
step,off=native29.grid(raw,(data.shape[1],data.shape[0]))
target=f.resize_chart(spec['target'],(w,h))
base=spec['base']
bad=0;mx=0;left=w;right=0;ae=0;err=0
for y in range(0,h,256):
 for x in range(0,w,512):
  b,r=min(y+256,h),min(x+512,w)
  pos=np.mgrid[y:b,x:r][::-1].transpose(1,2,0)
  rawpts=((pos-target['center'])/target['scale']-[np.deg2rad(4),0])*base['scale']+base['center']
  sx,sy=np.moveaxis(((rawpts-off)/step).astype('f'),-1,0)
  ref=f.sample_windows(lambda box:data[box[1]:box[3],box[0]:box[2]],(data.shape[1],data.shape[0]),sx,sy,lambda:False,False)
  im=out[y:b,x:r]; diff=np.abs(im.astype('i')-ref)
  bad+=int(np.count_nonzero(diff));mx=max(mx,int(diff.max()));err+=float(diff.sum());ae+=int(np.count_nonzero((im[...,3]>0)!=(ref[...,3]>0)))
  xx=np.where(im[...,3])[1]
  if len(xx):left=min(left,x+int(xx.min()));right=max(right,x+int(xx.max()))
print('native',out.shape,'different samples',bad,'max',mx,'mean',err/out.size,'alpha coverage mismatches',ae,'x',left,right)

assert ae==0 and mx<=1
