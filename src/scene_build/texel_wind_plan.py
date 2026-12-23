"""Lay out civil storm props in the two Texel reconstructions (local UE metres)."""
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from shapely import Polygon, MultiPoint, box, union_all, affinity, STRtree
from scipy.ndimage import map_coordinates

root, out = map(Path,sys.argv[1:])
models = json.loads((out/"models.json").read_text())
families = {
    "Building":[["Shed0","Shed1","Shed2","Shed3","Shed4"],["ShedMinor"],
                ["ShedRoofCollapse1","ShedRoofCollapse2","ShedRoofCollapse3","ShedRoofCollapse4"]],
    "Vehicle":[["family_sedan","delivery_van","pickup_truck"],["VanMinor","SedanMinor"],["VanMajor","PickupMajor"]],
    "Aircraft":[["C172Intact"],["C172BentTip"],["C172BrokenWing"]],
    "Vessel":[["skiff","tugboat","speedboat","fishing_trawler"],["SkiffMinor","TugMinor","SpeedboatMinor"],
              ["SkiffMajor","TugMajor","TrawlerMajor","TugCabinMajor"]],
}


def footprint(x,y,l,w,angle):
    return affinity.rotate(box(x-l/2,y-w/2,x+l/2,y+w/2),angle)


def make(name):
    folder = root/name
    airport = name.startswith("Texel")
    rng = random.Random(name)
    prefix = "TXA" if airport else "TXH"
    base = json.loads((out/(name+"-buildings.json")).read_text())
    terrain = json.loads((folder/"terrain.json").read_text())
    z = np.array(terrain["heights"])
    plan = json.loads((folder/"plan.json").read_text())
    blocks = {}
    for page in plan["pages"]:
        data = json.loads((folder/page).read_text())
        transform = data["metadata"]["transform"]
        for f in data["features"]:
            key = "BAG_"+next(iter(f["CityObjects"])).split(".")[3].split("-")[0]
            if key not in base:
                continue
            raw = np.asarray(f["vertices"])[:,:2]
            xy = (raw*transform["scale"][:2]+(np.array(transform["translate"][:2])-plan["origin"]))*[1,-1]
            blocks[key] = MultiPoint(xy).convex_hull
    assert blocks.keys()==base.keys(), (len(base),len(blocks))
    shapes = list(blocks.values())
    index = STRtree(shapes)
    wet = union_all([Polygon([(x,-y) for x,y in t]) for t in terrain["water"]])
    assigned = []
    rows = []

    def ground(polygon):
        rect = polygon.minimum_rotated_rectangle
        corners = np.array(rect.exterior.coords[:4])
        xy = np.array([corners[0]+i*(corners[1]-corners[0])+j*(corners[3]-corners[0])
                       for i in np.linspace(0,1,5) for j in np.linspace(0,1,5)])
        return map_coordinates(z,[(1000-xy[:,1])/4,(1000+xy[:,0])/4],order=1)

    def clear(shape, ignore=None):
        return (all(shapes[i] is ignore or shape.distance(shapes[i])>1.5 for i in index.query(shape.buffer(2)))
                and all(shape.distance(other)>2 for other in assigned))

    def place(category,anchors):
        grades = [0,1,2]*5
        rng.shuffle(grades)
        for number,grade in enumerate(grades,1):
            options = families[category][grade]
            model = options[grades[:number-1].count(grade)%len(options)]
            length,width,_ = models[model]["size"]
            replace = None
            sx = sy = sz = 1
            if category=="Building":
                choices = []
                for key,hull in blocks.items():
                    rect = hull.minimum_rotated_rectangle
                    if rect.area<128 or hull.area/rect.area<.8:
                        continue
                    a,b,c = list(rect.exterior.coords)[:3]
                    if math.dist(b,c)>math.dist(a,b):
                        a,b,c = b,c,a
                    l = math.dist(a,b)
                    w = rect.area/l
                    if not (14<l<58 and 8<w<35 and 1.05<l/w<2.8):
                        continue
                    if not clear(rect,hull) or wet.intersects(rect):
                        continue
                    h = ground(rect)
                    if np.ptp(h)>.75:
                        continue
                    score = abs(math.log(l/length))+abs(math.log(w/width))+rng.random()*.45
                    choices.append((score,key,rect,l,w,math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])),h))
                assert choices,(name,number)
                _,replace,shape,l,w,yaw,h = min(choices)
                x,y = shape.centroid.coords[0]
                sx,sy = l/length,w/width
                sz = min(1.05,(sx+sy)*.45)
                height = h.min()-.12
            else:
                # Anchors are points on the 800 px overview, never a mission route.
                px,py,heading = anchors[number-1]
                vessel = category=="Vessel"
                for trial in range(350):
                    spread = 0 if trial==0 else 1+trial*.11
                    x = px*2.5-1000+rng.uniform(-spread,spread)
                    y = py*2.5-1000+rng.uniform(-spread,spread)
                    yaw = heading+rng.uniform(-4,4)
                    shape = footprint(x,y,length,width,yaw)
                    if not clear(shape):
                        continue
                    if vessel:
                        if not wet.contains(shape.buffer(3)):
                            continue
                        height = -(.43 if length<10 else 1.85)
                    else:
                        h = ground(shape)
                        if np.ptp(h)>(.32 if category=="Aircraft" else .19) or wet.intersects(shape.buffer(4)):
                            continue
                        height = np.median(h)-.015
                    break
                else:
                    raise ValueError((name,category,number))
            assigned.append(shape)
            rows.append(dict(target_id=f"{prefix}_{category}_{number:03}",category=category.lower(),
                 severity="D"+str(grade),model=model,replace=replace,xyz=[float(x),float(y),float(height)],
                 yaw=yaw,scale=[sx,sy,sz]))

    place("Building",None)
    if airport:
        place("Aircraft",[(191,327,36),(201,329,30),(207,321,38),(201,305,31),(210,311,33),
            (216,301,37),(220,289,31),(228,280,37),(234,267,32),(205,342,33),
            (214,348,34),(222,352,39),(230,357,40),(239,363,32),(247,367,31)])
        place("Vehicle",[(246,220,35),(257,225,35),(232,245,35),(218,263,126),(213,274,33),
            (196,295,33),(183,310,35),(174,332,35),(191,348,35),(196,353,35),
            (310,130,33),(318,136,33),(326,141,33),(341,160,34),(352,151,125)])
    else:
        place("Vessel",[(396,463,107),(413,470,108),(435,448,4),(455,449,111),(429,491,110),
            (393,505,109),(384,529,108),(362,564,107),(405,538,114),(374,583,110),
            (478,485,107),(501,458,107),(543,366,36),(554,344,39),(536,381,36)])
        place("Vehicle",[(394,447,110),(387,471,111),(379,492,113),(364,529,109),(350,558,112),
            (410,432,177),(425,427,178),(441,429,177),(460,431,178),(475,437,25),
            (426,353,160),(442,351,160),(405,343,69),(392,352,69),(343,565,24)])
    assert len(rows)==45
    (out/(name+"-wind.json")).write_text(json.dumps(rows,indent=2))
    print(name,len(rows),len(set(x["model"] for x in rows)))


for site in ("TexelAirfield2km","Oudeschild2km"):
    make(site)
