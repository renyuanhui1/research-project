"""Synthetic civil storm study on the Texel terrain. Inputs are numeric GIS data only."""
import json, math, sys, random
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import map_coordinates
from shapely import box, affinity, Polygon, union_all, STRtree

src,out = map(Path,sys.argv[1:])
layout = Path(__file__).resolve().parents[2]/"runs/scenes/20261214-texel-wind90"
prior = out.parent/"texel-wind-20261214"
result = []
for name in ("TexelAirfield2km","Oudeschild2km"):
    airport = name.startswith("Texel")
    prefix = "TXA" if airport else "TXH"
    terrain = json.loads((src/name/"terrain.json").read_text())
    ground = np.array(terrain["heights"])
    wet = union_all([Polygon([(x,-y) for x,y in t]) for t in terrain["water"]])
    built = json.loads((prior/(name+"-buildings.json")).read_text())
    geo = [box(x-u,y-v,x+u,y+v) for x,y,z,u,v,w in built.values()]
    tree = STRtree(geo)
    placed = []
    counts = Counter()

    def height(x,y):
        return float(map_coordinates(ground,[[(1000-y)/4],[(1000+x)/4]],order=1)[0])

    def put(kind,grade,x,y,angle,l,w,replace=None,offset=0):
        poly = affinity.rotate(box(x-l/2,y-w/2,x+l/2,y+w/2),angle)
        if not box(-999,-999,999,999).contains(poly) or any(poly.distance(q)<2 for q in placed):
            return False
        if not replace and any(poly.distance(geo[i])<1 for i in tree.query(poly.buffer(1))):
            return False
        if kind=="Vessel":
            if not wet.contains(poly.buffer(1)): return False
            z = 0
        else:
            if wet.intersects(poly.buffer(.7)): return False
            hs = [height(*xy) for xy in poly.exterior.coords[:4]]
            if kind!="Runway" and max(hs)-min(hs)>(.65 if kind in ("Hangar","Building") else .23):
                return False
            z = min(hs)-.06 if kind in ("Hangar","Building","Tower") else height(x,y)
        counts[kind]+=1
        num = counts[kind]
        row = dict(scene=name+"Civil",category=kind.lower(),target_id=f"{prefix}_{kind}_{num:03}",
                   severity=f"D{grade}",xyz=[x,y,z],yaw=angle,length=l,width=w,replace=replace,index=num)
        if kind=="Runway":
            c,s = math.cos(math.radians(angle)),math.sin(math.radians(angle))
            row["profile"] = [[round(height(x+t*c-d*s,y+t*s+d*c)-z,3) for d in range(-14,15,2)] for t in range(-420,421,2)]
        placed.append(poly)
        result.append(row)
        return True

    def strip(kind,g,u,v,delta,l,w):
        return put(kind,g,-273+.587785*u+.809017*v,-96-.809017*u+.587785*v,-54+delta,l,w)

    if airport:
        assert strip("Runway",2,0,0,0,840,28)
        assert any(strip("Tower",1,u,-193,90,13,13) for u in range(50,-260,-10))
        rng=random.Random(1815)
        for i in range(13):
            grade = (i+1)%3 if i<12 else 0
            u = -325+i*53+rng.uniform(-9,9)
            assert any(strip("Hangar",grade,u+j,v,90+rng.uniform(-7,7),21+i%4,24+i%5) for v in (-199,-172,-143,-118) for j in (0,12,-12)),i
        # Small civil aviation clubs, visiting exhibition and maintenance aprons.
        clusters=[(-325,-86,83),(-126,-86,98),(84,-96,81),(286,-82,100),(-207,79,-77),(186,85,-97)]
        types=["Kite","Sail","Atlas","Arrow","Heron"]
        for i in range(30):
            section=i//5
            u,v,bearing=clusters[section]
            style=types[(i+section*2)%5]
            for attempt in range(250):
                du=rng.uniform(-63,63)
                dv=rng.uniform(-22,22)
                turn=bearing+rng.uniform(-23,23)+(180 if i%4==2 else 0)
                if strip("Aircraft",(i*2+i//15)%3,u+du,v+dv,turn,17,17):
                    result[-1].update(style=style,apron=section)
                    break
            else: raise RuntimeError(i)
    else:
        anchors = json.loads((layout/(name+"-wind.json")).read_text())
        for kind in ["Building","Vessel","Vehicle"]:
            for anchor in [r for r in anchors if r["category"]==kind.lower()]:
                if counts[kind]>=12: break
                i = counts[kind]
                x,y,_ = anchor["xyz"]
                yaw = anchor["yaw"]
                if kind=="Building":
                    l,w = [a*b for a,b in zip(anchor["scale"],(31,19))]
                elif kind=="Vessel": l,w = 10+i%4,4.1
                else: l,w = 5.6,2.35
                put(kind,(i+i//3)%3,x,y,yaw,l,w,anchor["replace"])
            assert counts[kind]==12,(kind,counts)
        for i,(px,py,a) in enumerate([(396,443,111),(385,474,111),(372,511,110),(357,541,109),
                (413,432,176),(445,429,178),(465,432,11),(403,350,69),(344,568,23)]):
            assert any(put("Crane",i%3,px*2.5-1000+dx,py*2.5-1000+dy,a,13,4.8)
                       for dx,dy in sorted([(x,y) for x in range(-28,29,3) for y in range(-28,29,3)],key=lambda p:math.hypot(*p))),i
    assert len(placed)==45
    print(name,counts,Counter(r["severity"] for r in result if r["scene"]==name+"Civil"))
(out/"civil.json").write_text(json.dumps(result))
