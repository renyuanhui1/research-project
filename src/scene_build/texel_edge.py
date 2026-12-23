"""Build a non-colliding ortho apron and a clipped, vertical quay along BGT edges."""
import json
import numpy as np
import shapely as sh
from shapely.geometry import shape
from scipy.ndimage import map_coordinates
from texel_data import ROOT, SITES, TILE, get, WMS


def build(name, east, north, count):
    out = ROOT/name
    half = count*TILE//2
    radius = 4096
    photo = out/f"T_{name}_Far.jpg"
    if TILE==512 and not photo.exists():
        result = get(WMS,dict(service="WMS",request="GetMap",version="1.1.1",
            layers="2025_ortho25",styles="",srs="EPSG:28992",width=2048,height=2048,
            bbox=f"{east-radius},{north-radius},{east+radius},{north+radius}",format="image/jpeg"))
        if not result.content.startswith(b'\xff\xd8'):
            raise ValueError(result.content[:600])
        photo.write_bytes(result.content)
    if not name.startswith("Oudeschild"):
        return
    from shapely.affinity import translate
    water = sh.union_all([shape(f["geometry"]).buffer(0) for p in out.glob("water_*.json")
                          for f in json.loads(p.read_text())["features"]])
    bounds = sh.box(-half,-half,half,half)
    wet = translate(water,-east,-north).intersection(bounds).simplify(.25)
    z = np.array(json.loads((out/"terrain.json").read_text())["heights"])
    # Recover the dry-side elevation from the adjacent grid, and cap the sawtooth edge.
    from scipy.ndimage import maximum_filter
    bank = maximum_filter(z,size=5)
    strip = wet.buffer(5).intersection(bounds).difference(wet)
    def height(x,y):
        return round(max(.22,map_coordinates(bank,[[(y+half)/4],[(x+half)/4]],order=1)[0]),3)
    faces = []
    for tri in sh.get_parts(sh.constrained_delaunay_triangles(strip.segmentize(4))):
        faces.append([(x,y,height(x,y)) for x,y in list(tri.exterior.coords)[:3]])
    for line in sh.get_parts(wet.boundary.segmentize(4)):
        for (x,y),(u,v) in zip(line.coords,list(line.coords)[1:]):
            if abs(x+u)>=2*half-.01 or abs(y+v)>=2*half-.01:
                continue
            faces.append([(x,y,height(x,y)),(u,v,height(u,v)),(u,v,-1.6),(x,y,-1.6)])
    (out/"bank.json").write_text(json.dumps(faces))
    print("bank",len(faces),flush=True)


for name,args in SITES.items():
    build(name,*args)
