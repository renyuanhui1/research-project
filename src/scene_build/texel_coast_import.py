from pathlib import Path
import sys, json
import unreal as u
out=Path(__file__).parent
sys.path.insert(0,str(out))
import harbor_library_import as pbr
pbr.base="/Game/TexelCoast/Art"
sizes={}
for file in sorted((out/"raw").glob("*/model.gltf")):
    k=file.parent.name
    name=k.replace("-","_")
    pbr.model(file)
    mesh=pbr.ed.load_asset(pbr.base+"/"+name+"/"+name)
    b=mesh.get_bounding_box()
    sizes[k]=[(getattr(b.max,i)-getattr(b.min,i))/100 for i in "xyz"]
    u.log("COAST "+k+" "+str(sizes[k]))
    u.SystemLibrary.collect_garbage()
(out/"props.json").write_text(json.dumps(sizes))
