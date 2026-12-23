"""Export the graded hardstand and roof details with independent slots."""
from pathlib import Path
import json,sys,bpy
out=Path(sys.argv[-1])
for key in ("TXA","TXH"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rows=json.loads((out/(key+".json")).read_text())
    verts=[]
    faces=[]
    slots=["Yard","Stripe","Metal"]
    for slot,col,pts in rows:
        faces.append(tuple(range(len(verts),len(verts)+len(pts))))
        verts.extend((x,-y,z) for x,y,z in pts)
    mesh=bpy.data.meshes.new(key)
    mesh.from_pydata(verts,[],faces)
    for slot in slots:mesh.materials.append(bpy.data.materials.new(slot))
    mesh.update()
    mesh.uv_layers.new()
    color=mesh.color_attributes.new(name="Patina",type="BYTE_COLOR",domain="CORNER")
    for p,(slot,col,pts) in zip(mesh.polygons,rows):
        p.material_index=slots.index(slot)
        if p.normal.z<0:p.flip()
        for j in p.loop_indices:
            x,y,_=verts[mesh.loops[j].vertex_index]
            mesh.uv_layers.active.data[j].uv=(x/5,y/5)
            color.data[j].color=(*col,1)
    obj=bpy.data.objects.new(key,mesh)
    bpy.context.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    bpy.ops.export_scene.fbx(filepath=str(out/(key+"_Finish.fbx")),use_selection=True,
       axis_forward="-Y",axis_up="Z",mesh_smooth_type="FACE",add_leaf_bones=False,colors_type="LINEAR")
