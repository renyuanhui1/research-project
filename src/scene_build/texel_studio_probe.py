"""Inspect the imported civil library in Blender metric coordinates."""
import bpy,sys,json
from pathlib import Path
from mathutils import Vector,Matrix
out=Path(sys.argv[-2])
report={}
for path in sorted((out/"raw").glob("*/model.gltf")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs=[o for o in bpy.context.scene.objects if o.type=="MESH"]
    pts=[o.matrix_world@Vector(p) for o in objs for p in o.bound_box]
    mn=Vector(map(min,zip(*pts)))
    mx=Vector(map(max,zip(*pts)))
    data=dict(size=[round(x,2) for x in mx-mn],objects=len(objs),polys=sum(len(o.data.polygons) for o in objs))
    print("STUDIO",path.parent.name,list(data.values()),flush=True)
    data["names"]=[o.name for o in objs]
    report[path.parent.name]=data
(out/"probe.json").write_text(json.dumps(report,indent=2))
