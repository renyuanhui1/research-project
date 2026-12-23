"""Construct draped work surfaces, markings, roof fixtures and localized patina maps."""
from pathlib import Path
import math, random, json, sys
from math import radians, sin, cos, pi
import shapely as sh
from shapely.geometry import Point, LineString, box
import numpy as np
import cv2
from PIL import Image

out=Path(sys.argv[1])
coast="--coast" in sys.argv
src=Path("/mnt/d/Program Files/Epic Games/Project_5.2/project_520/SourceArt/Texel2km")
rows=json.loads((out/"catalog.json").read_text())
rng=random.Random(39)
R=rng.uniform
noise=np.random.default_rng(32)
N=1024
y,x=np.indices((N,N),dtype=np.float32)/N*2-1
def fbm():
    return sum(cv2.resize(noise.standard_normal((k,k),dtype=np.float32),(N,N),interpolation=cv2.INTER_CUBIC)*w
               for k,w in [(7,.47),(19,.32),(45,.21),(100,.16),(300,.13),(1024,.13)])
for key in ["Ash","Wear","Rubber"]:
    p,q=fbm(),fbm()
    r=np.sqrt(x*x+y*y)
    if key=="Rubber":
        alpha=np.exp(-np.square((abs(y+.33*x*x)-.21)*13))*np.maximum(0,1-x*x)*.49
        color=27+11*p
    else:
        edge=r+.12*p+.08*q
        alpha=np.clip((.82-edge)*2,0,1)*np.clip(.84+q*.26,0,1)
        color=19+np.abs(q)*24+p*11+28*r
        if key=="Wear":
            alpha*=.65
            color+=20
    rgba=np.stack((color*1.03,color,color*.94,alpha*255),axis=2)
    Image.fromarray(np.clip(rgba,0,255).astype('uint8')).save(out/(key+".png"))

# Airfield frame is aligned with the surveyed strip.
def frame(x,y,angle):
    c,s=cos(radians(angle)),sin(radians(angle))
    return lambda a,b:(x+a*c-b*s,y+b*c+a*s)
def transform(p,f):
    return sh.transform(p,lambda xy:np.column_stack(f(*xy.T)))
def rect(f,l,w):
    return transform(box(-l/2,-w/2,l/2,w/2),f)

for prefix,site in [("TXA","TexelAirfield2km"),("TXH","Oudeschild2km")]:
    grid=json.loads((src/site/"terrain.json").read_text())["heights"]
    def elev(x,y):
        i,j=(x+1000)/4,(1000-y)/4
        a,b=int(i),int(j)
        return sum(grid[b+v][a+u]*(i-a if u else 1-i+a)*(j-b if v else 1-j+b)
                   for u in range(2) for v in range(2))
    parts=[]
    def add(pts,col,slot):
        parts.append([slot,col,pts])
    def pave(pts,col,slot="Yard",offset=.051):
        vs=[(a,b,elev(a,b)+offset) for a,b in pts]
        if min(p[2] for p in vs)>-.52 and max(p[2] for p in vs)-min(p[2] for p in vs)<.95:
            add(vs,col,slot)
    def line(f,start,end,w,col):
        a,b=start
        u,v=end
        length=math.hypot(a-u,b-v)
        count=math.ceil(length/1.6)
        dx,dy=(a-u)*w/length/2,(b-v)*w/length/2
        for j in range(count):
            pave([f(a+(u-a)*t+dy*s,b+(v-b)*t-dx*s) for t,s in [(j/count,-1),(j/count,1),((j+1)/count,1),((j+1)/count,-1)]],col,"Stripe",.084)
    ochre=(.81,.47,.061)
    chalk=(.71,.69,.61)
    dark=(.035,.033,.03)
    area=[]
    field=frame(-273,-96,-54)
    if prefix=="TXA":
        if coast:
            # Rear access road follows the hangar row and covers photographed objects.
            area.append(transform(box(-339,-224,286,-181),field))
            area.append(transform(box(-213,-276,190,-215),field))
            for u in range(-204,182,18):
                line(field,(u,-264),(u,-250),.14,chalk)
            for u in range(-331,280,10):
                line(field,(u,-211),(u+5,-211),.17,chalk)
        area.append(transform(box(-390,-99,345,-81),field))
        for u,v in [(-325,-90),(89,-90),(290,-90),(-207,83),(186,83)]:
            area.append(LineString([field(u,0),field(u,v)]).buffer(7))
            line(field,(u,v),(u,16 if v>0 else -16),.18,ochre)
        line(field,(-383,-90),(340,-90),.18,ochre)
    else:
        if coast:
            for _,key,px,py,pz,yaw,scale,kind in json.loads((out/"layout.json").read_text()):
                if key.startswith("shipping-container") and px>67 and py>200:
                    area.append(rect(frame(px,py,yaw),17 if "40ft" in key else 11,9))
        for pts,w in [([(-11,104),(-39,183),(-52,233),(-124,399),(-139,425)],7.4),
                      ([(20,77),(68,71),(155,78),(193,93)],10.8)]:
            area.append(LineString(pts).buffer(w))
    for r in rows:
        if not r["target_id"].startswith(prefix):continue
        cat=r["category"]
        if cat in ("runway","vessel"):continue
        x,y,z=r["xyz"]
        f=frame(x,y,r["yaw"])
        g=int(r["severity"][1])
        side=-1 if (r["index"]//2)%2 else 1
        # Offset individual splinters away from the deformed panel, not a uniform ring.
        if g and cat in ("vehicle","crane","aircraft","hangar","building"):
            arm={"crane":(4,2),"vehicle":(2.45,1.2),"aircraft":(-.8,side*4.6),
                 "hangar":(0,side*(r["width"]/2+.5)),"building":(0,side*(r["width"]/2+.5))}[cat]
            scale=.43 if cat=="vehicle" else 1
            for k in range(8 if g==1 else 39):
                cx,cy=f(arm[0]+R(-2,3)*scale,arm[1]+R(-2,2)*scale)
                angle=R(-180,180)
                local=frame(cx,cy,angle)
                w=R(.035,.31)*scale
                l=R(.06,.67)*scale
                if k%6==0:l*=1.75
                h=elev(cx,cy)+.067
                col=rng.choice([dark,(.14,.135,.12),(.35,.33,.31),(.081,.095,.1)])
                p=[(*local(u,v),h+z) for u,v,z in [(-l,-w,0),(.8*l,-w*.57,.015),(l,w,.08*scale),(-l*.33,w,0),(0,0,w*.76)]]
                for m in range(4):add([p[m-1 if m else 3],p[m],p[4]],col,"Metal")
        if cat in ("aircraft","hangar","tower"):
            u,v=frame(0,0,54)(x+273,y+96)
            area.append(LineString([(x,y),field(u,-90 if v<0 else 83)]).buffer(15 if cat=="aircraft" else 20,cap_style="square"))
        if cat=="aircraft":
            if coast and r["index"]==1:
                area.append(rect(f,48,46))
                line(f,(-22,0),(21,0),.22,ochre)
                line(f,(-14,-3),(-14,3),.25,ochre)
                for s in (-1,1):
                    line(f,(-19,s*20),(19,s*20),.17,chalk)
                    line(f,(-19,s*20),(-19,s*15),.17,chalk)
                    for t in range(-16,17,2):
                        line(f,(t,s*21),(t+.9,s*22),.19,ochre)
                continue
            line(f,(4,0),(12,0),.18,ochre)
            line(f,(5,-2),(5,2),.18,ochre)
            for s in (-1,1):
                line(f,(-9,10*s),(-5,10*s),.16,chalk)
                line(f,(-9,10*s),(-9,7*s),.16,chalk)
                line(f,(6,10*s),(9,10*s),.16,chalk)
        if cat in ("crane","vehicle"):
            l,w=(17,5.8) if cat=="crane" else (8,4)
            area.append(rect(f,l+6,w+4).buffer(1))
            for s in (-1,1):
                line(f,(-l*.5,s*w*.5),(l*.5,s*w*.5),.12,chalk)
                line(f,(s*l*.5,-w*.5),(s*l*.5,w*.5),.12,ochre)
            if cat=="crane":
                for j in range(-7,8):line(f,(j,3.12),(j+.74,3.86),.15,ochre)
        if cat not in ("building","hangar"):continue
        a,b=r["length"]/2,r["width"]/2
        area.append(rect(f,a*2+6,b*2+6))
        if cat=="building":area.append(rect(frame(*f(a,0),r["yaw"]),14,b*1.8))
        h=(6.8 if cat=="hangar" else 5.18)+.38*(r["index"]%4)
        i=r["index"]
        style=(i+i//(3 if cat=="hangar" else 4))%3
        def top(t):
            t=t/b
            return z+h+[2.55*(1-abs(t)),.4+2.53*(1-t*t),1.28+.91*t][style]
        def panel(u,v,l,w,col,d):
            add([(*f(u+l*k,v+w*j),top(v+w*j)+d) for k,j in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]],col,"Metal")
        for s in [-1,1]:
            for j in range(1,round(a)):
                u=-a+j*2
                if r["severity"]=="D2" and abs(u)<a*.86:continue
                if r["severity"]=="D1" and abs(u)<a*.66 and s==(-1 if i%2 else 1):continue
                if i%3==0 and j%3:continue
                v=b*.51*s
                if style==1:v=b*.5625*s
                w=min(1.18,b*.108)
                panel(u,v,1.9,w,(.32,.32,.3),.095)
                for k in (-1,1):
                    panel(u+k*.45,v,.867,w*.85,(.05,.107,.138) if i%3 else (.22,.34,.34),.115)
        if r["severity"]!="D2":
            for s in (-1,1):panel(0,s*.115,a*2,.23,(.18,.185,.17),.084)
    # Clip the paving to its smooth outline, not to a raster of square tiles.
    footprint=sh.union_all(area).buffer(7).buffer(-9).buffer(2).simplify(.12)
    if prefix=="TXA":footprint=footprint.difference(transform(box(-425,-14,425,14),field))
    origin=field if prefix=="TXA" else frame(65,75,-3)
    inverse=frame(0,0,54 if prefix=="TXA" else 3)
    a,b=origin(0,0)
    local=transform(footprint,lambda x,y:inverse(x-a,y-b))
    sh.prepare(local)
    x0,y0,x1,y1=local.bounds
    for i in range(math.floor(x0/4),math.ceil(x1/4)):
        for j in range(math.floor(y0/4),math.ceil(y1/4)):
            cell=box(i*4,j*4,i*4+4,j*4+4)
            if not local.intersects(cell):continue
            k=R(.55,.63)+.04*sin(i*.37+j*.73)
            col=(k,k,k*.98)
            polys=[cell] if local.contains(cell) else sh.get_parts(sh.constrained_delaunay_triangles(local.intersection(cell)))
            for p in polys:
                if p.area>.003:pave([origin(u,v) for u,v in list(p.exterior.coords)[:-1]],col)
    (out/(prefix+".json")).write_text(json.dumps(parts))
    print(prefix,len(parts))
