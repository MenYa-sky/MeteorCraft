import os,sys,re,time,json
from pathlib import Path
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='1'

import cv2,numpy as np
from . import mapview; from . import ray_projection
mapview._camera_map=ray_projection.native_map
from PIL import Image

cv2.setNumThreads(3)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def fit(a,b):
 u,_,vt=np.linalg.svd(b.T@a)
 return u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
def rotation(x,y):
 a,b=np.deg2rad([x,y]);c,s=np.cos(a),np.sin(a);C,S=np.cos(b),np.sin(b)
 return np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.array([[1,0,0],[0,C,S],[0,-S,C]])
def rays(x,y,mode,W,H,fov):
 x=x-(W-1)/2;y=y-(H-1)/2
 if mode=='stereo':
  g=2*np.tan(np.deg2rad(fov)/4)/W;x=x*g;y=y*g;l=x*x+y*y
  return np.stack([2*x,2*y,1-l],-1)/(1+l)[...,None]
 x=x*np.deg2rad(fov)/W;y=y*np.deg2rad(fov)/W
 if mode=='merc':y=np.arctan(np.sinh(y))
 return np.stack([np.sin(x)*np.cos(y),np.sin(y),np.cos(x)*np.cos(y)],-1)
def project(r,mode,W,H,fov):
 if mode=='stereo':
  scale=W/2/np.tan(np.deg2rad(fov)/4)
  return r[...,:2]*scale/np.maximum(1+r[...,2:],1e-9)+[(W-1)*.5,(H-1)*.5]
 lon=np.arctan2(r[...,0],r[...,2]);lat=np.arcsin(r[...,1].clip(-1,1))
 if mode=='merc':lat=np.arcsinh(np.tan(lat))
 return np.stack([lon,lat],-1)*W/np.deg2rad(fov)+[(W-1)*.5,(H-1)*.5]
