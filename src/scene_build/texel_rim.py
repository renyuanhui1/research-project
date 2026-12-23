"""Same-year orthophoto for the non-playable 2 km map perimeter."""
import json,sys,io
from pathlib import Path
from PIL import Image
import requests

src,dst=map(Path,sys.argv[1:])
for site in ("TexelAirfield","Oudeschild"):
    data=json.loads((src/(site+"2km")/"plan.json").read_text())
    x,y=data["origin"]
    output=dst/("Rim_"+site+".jpg")
    if output.exists(): continue
    try:
        r=requests.get(data["imagery"],params=dict(service="WMS",version="1.1.1",request="GetMap",
            srs="EPSG:28992",layers=data["layer"],styles="",width=2048,height=2048,format="image/jpeg",
            bbox=f"{x-1536},{y-1536},{x+1536},{y+1536}"),timeout=50)
        r.raise_for_status()
        image=Image.open(io.BytesIO(r.content))
        assert image.size==(2048,2048)
        image.save(output,quality=95)
        print(site,"PDOK",flush=True)
    except (requests.RequestException,OSError):
        # Only the peripheral strip is sampled, never replace the inner high resolution grid.
        old=src.parent/"Texel"/site/("T_"+site+"_Far.jpg")
        Image.open(old).crop((640,640,1408,1408)).resize((2048,2048)).save(output,quality=95)
        print(site,"local fallback",flush=True)
