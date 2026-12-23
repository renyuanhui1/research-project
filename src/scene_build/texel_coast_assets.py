"""Fetch additional scene props and stage unused civilian source models."""
from pathlib import Path
import json,sys,shutil,requests
from concurrent.futures import ThreadPoolExecutor
out=Path(sys.argv[1])
raw=out/"raw"
raw.mkdir(exist_ok=True,parents=True)
names="""plane-tree hazel-shrub juniper-shrub apple-tree shipping-container-20ft
shipping-container-40ft pushback-tug box-truck street-lamp black-steel-street-bollard""".split()
def get(name):
    path=raw/(name+".glb")
    if path.exists():return
    lod=1 if name.endswith(("tree","shrub")) else 0
    for level in range(lod,-1,-1):
        url=f"https://tevy.dev/models/{name}/v1/lod{level}.glb"
        res=requests.get(url,timeout=45)
        if res.content.startswith(b"glTF"):
            path.write_bytes(res.content)
            return dict(model=name,url=url)
    print("unavailable",name)
with ThreadPoolExecutor(4) as pool:
    urls=list(pool.map(get,names))
(out/"downloads.json").write_text(json.dumps([r for r in urls if r],indent=2))
for key in ["baggage-tractor","narrowbody-airliner","flat-bottom-boat","personal-watercraft"]:
    shutil.copy2(out.parent/"texel-studio-v5-20261215"/"raw"/(key+".glb"),raw)
