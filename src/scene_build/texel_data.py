"""Download georeferenced imagery and 3DBAG CityJSON for the two civil areas."""
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageStat
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(sys.argv[1])
SITES = {"TexelAirfield": (118000, 570000, 3), "Oudeschild": (119180, 562060, 2)}
TILE = 512
if ROOT.name == "Texel2km":
    TILE = 500
    SITES = {name+"2km": (x,y,4) for name,(x,y,_) in SITES.items()}
WMS = "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0"
BAG = "https://api.3dbag.nl/collections/pand/items"
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
    status_forcelist=(429, 500, 502, 503, 504))))


def get(url, params):
    r = session.get(url, params=params, timeout=70)
    r.raise_for_status()
    return r


def site(name, east, north, count):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    half = count * TILE//2
    w, s = east - half, north - half
    lat, lon, _ = subprocess.check_output(
        ["cs2cs", "-f", "%.9f", "EPSG:28992", "EPSG:4326"],
        input=f"{east} {north}\n", text=True).split()
    plan = dict(name=name, crs="EPSG:28992", origin=[east,north], lat=float(lat),
                lon=float(lon), width=count*TILE, tile_size=TILE, tiles=[], imagery=WMS, buildings=BAG,
                layer="2025_orthoHR")
    preview = Image.new("RGB", (count*384, count*384))
    def download(pair):
            row,col = pair
            x, y = w+TILE*col, s+TILE*row
            path = out / f"T_{name}_{col}_{row}.jpg"
            if not path.exists():
                r = get(WMS, dict(service="WMS", request="GetMap", version="1.1.1",
                        layers=plan["layer"], styles="", srs="EPSG:28992", width=2048,
                        height=2048, bbox=f"{x},{y},{x+TILE},{y+TILE}", format="image/jpeg"))
                if not r.content.startswith(b'\xff\xd8'):
                    raise ValueError(r.content[:500])
                Image.open(io.BytesIO(r.content)).verify()
                path.write_bytes(r.content)
            with Image.open(path) as image:
                assert image.size == (2048,2048)
                mini = image.convert("RGB").resize((384,384))
                assert max(ImageStat.Stat(mini).stddev)>.1, path
            print(name, path.name, path.stat().st_size,flush=True)
            return (col*384,(count-1-row)*384),mini,dict(file=path.name,x=x-east,y=y-north)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for position,mini,tile in pool.map(download,[(i,j) for i in range(count) for j in range(count)]):
            preview.paste(mini,position)
            plan["tiles"].append(tile)
    preview.save(out / "overview.jpg",quality=94)
    bbox = f"{w},{s},{east+half},{north+half}"
    offset = 1
    pages = []
    while True:
        path = out / f"city_{offset}.json"
        if not path.exists():
            data = get(BAG, dict(bbox=bbox,limit=100,offset=offset)).json()
            assert "features" in data, data.keys()
            path.write_text(json.dumps(data))
        data = json.loads(path.read_text())
        pages.append(path.name)
        offset += 100
        print(name, offset, data["numberMatched"],flush=True)
        if offset > data["numberMatched"]:
            break
    assert any(json.loads((out/p).read_text())["features"] for p in pages)
    plan["pages"] = pages
    (out/"plan.json").write_text(json.dumps(plan,indent=2))


if __name__ == "__main__":
    for scene, args in SITES.items():
        site(scene,*args)
