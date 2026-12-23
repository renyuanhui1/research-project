"""Tileable two metre surface textures for the new building meshes."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

out=Path(sys.argv[1])/"Surfaces"
out.mkdir(exist_ok=True)
rng=np.random.default_rng(179)
n=1024
y,x=np.indices((n,n))/n
def noise(w,h):
    grid=rng.normal(size=(h,w))
    a,b=x*w,y*h
    i,j=a.astype(int),b.astype(int)
    a,b=a-i,b-j
    return sum(grid[(j+v)%h,(i+u)%w]*(a if u else 1-a)*(b if v else 1-b)
               for u in range(2) for v in range(2))

grain=noise(n,n)
mottle=noise(5,5)+noise(32,32)*.7+noise(130,130)*.55
def save(name,color,height):
    rgb=np.clip(color,0,255).astype(np.uint8)
    Image.fromarray(np.repeat(rgb[...,None],3,axis=2)).save(out/(name+"_D.png"))
    dx,dy=[(np.roll(height,1,a)-np.roll(height,-1,a))*.256 for a in (1,0)]
    vec=np.stack([dx,dy,np.ones_like(dx)],axis=2)
    vec/=np.linalg.norm(vec,axis=2,keepdims=True)
    Image.fromarray(np.uint8((vec+1)*127.5)).save(out/(name+"_N.png"))

row=np.floor(y*26)
col=x*9+.5*(row%2)
seam=np.minimum(np.abs(col-np.round(col))*220,np.abs(y*26-np.round(y*26))*77)
block=rng.normal(size=(26,9))[row.astype(int),col.astype(int)%9]
body=np.clip((seam-3+.45*grain)/3,0,1)
save("Brick",183+body*(40+14*block)+7*mottle+10*grain,body*(4+block)+.4*mottle+.24*grain)
save("Concrete",217+10*mottle+13*grain-26*(grain<-1.8),.45*mottle+.34*grain)
for key,k in [("Clad",13),("Roof",6)]:
    v=x*k
    ridge=np.clip((.17-np.abs(v-np.round(v)))*13,0,1)
    fastener=((np.abs(y*3-np.round(y*3))<.01)&(np.abs(v-np.round(v))<.036))
    save(key,222+6*mottle+5*grain+10*noise(116,3)-ridge*24-75*fastener,
         13*ridge+fastener*3+.088*grain+.3*mottle)

