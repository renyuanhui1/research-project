"""Create a regular, continuous 4 m terrain grid from AHN and clip BGT water."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from shapely.geometry import shape
from shapely import box, union_all, get_parts, constrained_delaunay_triangles, contains_xy

from texel_data import ROOT, SITES, TILE, get

WCS = "https://service.pdok.nl/rws/ahn/wcs/v1_0"
BGT = "https://api.pdok.nl/kadaster/bgt/ogc/v1/collections/waterdeel/items"
CRS = "http://www.opengis.net/def/crs/EPSG/0/28992"


def terrain(name, east, north, count):
    out = ROOT / name
    out.mkdir(exist_ok=True, parents=True)
    h = count*TILE//2
    x, y = east-h, north-h
    size = 2*h//4
    cache = out / "dtm.tif"
    if not cache.exists():
        r = get(WCS, dict(service="WCS",version="1.0.0",request="GetCoverage",
            coverage="dtm_05m",crs="EPSG:28992",bbox=f"{x},{y},{east+h},{north+h}",
            width=size,height=size,format="GEOTIFF"))
        if not r.content.startswith((b'II', b'MM')):
            raise ValueError(r.content[:550])
        cache.write_bytes(r.content)
    a = np.array(Image.open(cache),dtype=float)[::-1]
    assert a.shape == (size,size)
    bad = ~np.isfinite(a) | (a < -8) | (a > 45)
    assert not bad.all()
    a[bad] = a[tuple(ndimage.distance_transform_edt(bad,return_distances=False,return_indices=True)[:,bad])]
    a = ndimage.median_filter(a, size=3)
    v = np.arange(size+1)-0.5
    z = ndimage.map_coordinates(a,np.meshgrid(v,v,indexing="ij"),order=1,mode="nearest")
    print(name,z.min(),z.max(),flush=True)
    data = dict(heights=z.round(3).tolist(), step=4, water=[], wcs=WCS)
    if name.startswith("Oudeschild"):
        params = dict(bbox=f"{x},{y},{east+h},{north+h}",crs=CRS,limit=100,f="json")
        params["bbox-crs"] = CRS
        url, polygons = BGT,[]
        while url:
            path = out / f"water_{len(polygons)}.json"
            if not path.exists():
                path.write_bytes(get(url,params).content)
            batch = json.loads(path.read_text())
            polygons.extend(shape(f["geometry"]).buffer(0) for f in batch["features"])
            url = next((l["href"] for l in batch["links"] if l["rel"]=="next"),None)
            params = {}
        wet = union_all(polygons).intersection(box(x,y,east+h,north+h)).simplify(.25)
        print("BGT water area",wet.area,flush=True)
        data["bgt"] = BGT
        # AHN fills sea cells with land elevations. Keep the BGT water visible.
        yy, xx = np.meshgrid(y+4*np.arange(size+1), x+4*np.arange(size+1), indexing="ij")
        z[contains_xy(wet,xx,yy)] = -1.5
        data["heights"] = z.round(3).tolist()
        for tri in get_parts(constrained_delaunay_triangles(wet)):
            data["water"].append([[round(u-east,3),round(v-north,3)] for u,v in list(tri.exterior.coords)[:3]])
    (out/"terrain.json").write_text(json.dumps(data))


for name, args in SITES.items():
    terrain(name,*args)
