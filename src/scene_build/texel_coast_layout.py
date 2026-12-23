"""Derive treelines from the orthophoto; lay out working areas in the local map frame."""
from pathlib import Path
from math import sin,cos,radians
from collections import Counter
import random,json,sys
import cv2
import numpy as np
import shapely as sh
from shapely.geometry import box,Point
from shapely.affinity import rotate,translate

out=Path(sys.argv[1])
art=Path("/mnt/d/Program Files/Epic Games/Project_5.2/project_520/SourceArt/Texel2km")
rows=json.loads((out/"catalog.json").read_text())
sizes=json.loads((out/"props.json").read_text())
old=out.parent/"texel-studio-v5-20261215"
services=json.loads(Path("/mnt/d/模型文件/TexelCivilV4/context.json").read_text())
plan=[]
rng=random.Random(43)
R=rng.uniform

def local(x,y,yaw,u,v):
    a=radians(yaw)
    return x+u*cos(a)-v*sin(a),y+u*sin(a)+v*cos(a)

def rect(x,y,l,w,yaw):
    return translate(rotate(box(-l/2,-w/2,l/2,w/2),yaw),x,y)

for scene in ["TexelAirfield2km","Oudeschild2km"]:
    airport=scene.startswith("Texel")
    src=art/scene
    grid=json.loads((src/"terrain.json").read_text())["heights"]
    def ground(x,y):
        i,j=(x+1000)/4,(1000-y)/4
        a,b=int(i),int(j)
        return sum(grid[b+v][a+u]*(i-a if u else 1-i+a)*(j-b if v else 1-j+b)
                   for v in range(2) for u in range(2))

    occupied=[]
    entries=[r for r in rows if r["scene"]==scene+"Civil"]
    for r in entries:
        x,y,_=r["xyz"]
        l,w=r["length"],r["width"]
        if r["category"]=="aircraft":
            l,w=(40,37) if r["index"]==1 else (22,20)
        if r["category"] in ("hangar","building"):
            occupied.append(rect(*local(x,y,r["yaw"],l/2+4,0),10,w*.9,r["yaw"]))
        occupied.append(rect(x,y,l+3,w+3,r["yaw"]))
    for r in services:
        if r["scene"]==scene+"Civil" and r["category"]=="Service":
            occupied.append(rect(*r["xyz"][:2],9,4,r["yaw"]))
    # Surveyed building outlines rather than point centres.
    info=json.loads((src/"plan.json").read_text())
    for page in info["pages"]:
        doc=json.loads((src/page).read_text())
        tr=doc["metadata"]["transform"]
        for feat in doc["features"]:
            v=np.array(feat["vertices"])[:,:2]*tr["scale"][:2]+(np.array(tr["translate"][:2])-info["origin"][:2])
            v[:,1]*=-1
            occupied.append(sh.MultiPoint(v).convex_hull.buffer(.4))
    fixed=sh.STRtree(occupied)
    placements=[]
    def add(key,x,y,yaw,scale=1,kind="Yard",stack=False):
        l,w,h=sizes[key]
        shape=rect(x,y,l*scale+.45,w*scale+.45,yaw)
        if len(fixed.query(shape,predicate="intersects")) or any(shape.intersects(p) for p in placements):return
        heights=[ground(a,b) for a,b in list(shape.exterior.coords)[:-1]]
        if min(heights)<-.45 or max(heights)-min(heights)>(1.5 if kind=="Green" else .38):return
        z=ground(x,y)-(.16 if kind=="Green" else .016)
        placements.append(shape)
        for j in range(2 if stack else 1):
            plan.append([scene,key,x,y,z+j*h*scale,yaw,scale,kind])
    def yard(x,y,a,n,lanes):
        for j in range(lanes):
            i=0
            while i<n:
                long=i+1<n and rng.random()<.52
                at=local(x,y,a,(i+.5*long)*6.5,j*3.3)
                if rng.random()>.12:
                    add("shipping-container-40ft" if long else "shipping-container-20ft",*at,a+rng.choice([0,180]),stack=rng.random()<.29)
                i+=2 if long else 1
    if airport:
        for r in entries:
            if r["category"]!="hangar":continue
            x,y,_=r["xyz"]
            a=r["yaw"]
            sign=1 if r["index"]%2 else -1
            for b in [-1,1]:
                add("street-lamp",*local(x,y,a,9,b*(r["width"]/2+2.1)),a+180,.85,"Lighting")
            for u in (1,4,7):
                add("black-steel-street-bollard",*local(x,y,a,14,sign*(r["width"]/2+u*.58)),a,1,"Lighting")
            add("baggage-tractor" if r["index"]%3 else "pushback-tug",*local(x,y,a,1,sign*17.2),a+rng.choice([0,180]))
        for x,y,a in [(-542,152,112),(-419,-58,36),(-304,-240,39),(-141,-409,46)]:
            add("baggage-tractor",x,y,a)
    else:
        for args in [(117,352,-68,6,4),(158,312,21,6,4),(177,275,21,5,4),
                     (-8,97,110,8,2),(-58,233,110,8,2),(32,62,0,8,2),(96,60,2,9,2),
                     (-79,303,110,8,2),(-122,411,110,4,2),(-26,-136,-17,7,2)]:
            yard(*args)
        for r in entries:
            if r["category"]=="building":
                x,y,_=r["xyz"]
                a=r["yaw"]
                for side in (-1,1):
                    add("shipping-container-20ft",*local(x,y,a,-6,side*(r["width"]/2+2.2)),a)
                    add("street-lamp",*local(x,y,a,8,side*(r["width"]/2+2.6)),a,.88,"Lighting")
        for x,y,a,n in [(-20,101,110,13),(21,64,3,7),(75,-125,160,6)]:
            for i in range(n):add("street-lamp",*local(x,y,a,29*i,0),a+90,1,"Lighting")
    # Dark, green and locally varied pixels identify hedgerows; skip fields and water.
    image=np.vstack([np.hstack([cv2.resize(cv2.imread(str(src/f"T_{scene}_{i}_{j}.jpg")),(750,750),
                   interpolation=cv2.INTER_AREA) for i in range(4)]) for j in reversed(range(4))])
    b,g,r=cv2.split(image.astype(np.float32))
    edges=cv2.GaussianBlur(abs(g-cv2.GaussianBlur(g,(0,0),3)),(0,0),3)
    mask=(g>32)&(g<83)&(g>r*1.055)&(g>b*1.14)&(edges>6)
    yy,xx=np.where(mask)
    candidates=rng.sample(range(len(xx)),min(len(xx),5200))
    canopy=[]
    for index in candidates:
        x,y=xx[index]/1.5-1000,yy[index]/1.5-1000
        if abs(x)>945 or abs(y)>945 or ground(x,y)<-.25:continue
        if any((x-i)**2+(y-j)**2<29 for i,j in canopy):continue
        key=rng.choice(["plane-tree","apple-tree","apple-tree","hazel-shrub","juniper-shrub"])
        scale=R(.33,.63) if key=="plane-tree" else R(.76,1.35)
        before=len(plan)
        add(key,x,y,R(-180,180),scale,"Green")
        if len(plan)>before:canopy.append((x,y))
        if len(canopy)>=(320 if airport else 550):break
    print(scene,Counter(r[1] for r in plan if r[0]==scene))
(out/"layout.json").write_text(json.dumps(plan))
