"""Download additional civilian GLBs for offline conversion; exclude legacy library."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,struct,sys
from pathlib import Path
import requests

out=Path(sys.argv[1])
old={a["file"] for a in json.loads(Path(__file__).with_name("source_assets.json").read_text())}
def fetch(name):
    file=out/"raw"/(name+".glb")
    assert file.name not in old
    src="https://tevy.dev/models/"+name
    url=src+"/v1/lod0.glb"
    if not file.exists():
        res=requests.get(url,timeout=55)
        res.raise_for_status()
        assert res.content.startswith(b"glTF"),name
        file.write_bytes(res.content)
    raw=file.read_bytes()
    doc=json.loads(raw[20:20+struct.unpack_from("<I",raw,12)[0]])
    print(name,len(raw),len(doc.get("materials",[])),len(doc.get("images",[])),flush=True)
    return dict(source=src,url=url,file=file.name,license=doc["asset"].get("copyright","See source"),
                sha256=hashlib.sha256(raw).hexdigest())

names="""business-jet light-aircraft narrowbody-airliner light-helicopter utility-helicopter
mobile-crane city-taxi classic-coupe family-minivan hatchback ambulance kei-van
fire-engine rigid-inflatable-boat sailing-yacht canal-narrowboat flat-bottom-boat
rowboat personal-watercraft aircraft-hangar control-tower baggage-tractor airstair-truck""".split()
records=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    jobs={name:pool.submit(fetch,name) for name in names}
    for key,job in jobs.items():
        try: records.append(job.result())
        except Exception as e: print(key,str(e),flush=True)
(out/"sources.json").write_text(json.dumps(records,indent=2))
