"""Pose capsized yachts around the intact waterline, before bending the mast."""
import bpy,math,sys
from pathlib import Path
from mathutils import Matrix,Vector
out=Path(sys.argv[-1])
src=out.parent/"texel-studio-v5-20261215"/"raw"/"sailing-yacht"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(src/"SM_TXH_Vessel_008_D0.fbx"),use_custom_normals=True)
obj=next(o for o in bpy.context.scene.objects if o.type=="MESH")
mesh=obj.data
original=[v.co.copy() for v in mesh.vertices]
print("Local bounds",[(min(p[j] for p in original),max(p[j] for p in original)) for j in range(3)])
# Source mesh is already referenced to sea level, not to the keel.
for i,heel,trim,hinge,bend,sink in [(5,86,2.5,4,10,.24),(12,-51,-5,5,-57,.58)]:
    hull=Matrix.Rotation(math.radians(trim),3,"Y") @ Matrix.Rotation(math.radians(heel),3,"X")
    pivot=Vector((0,0,hinge))
    mast=Matrix.Rotation(math.radians(bend),3,"X")
    for v,p in zip(mesh.vertices,original):
        q=p if p.z<=hinge else pivot+mast@(p-pivot)
        v.co=hull@q-Vector((0,0,sink))
    mesh.update()
    obj.name=f"SM_TXH_Vessel_{i:03d}_D2_Waterline"
    bpy.ops.export_scene.fbx(filepath=str(out/(obj.name+".fbx")),use_selection=True,
        object_types={"MESH"},axis_forward="-Y",axis_up="Z",mesh_smooth_type="FACE",
        add_leaf_bones=False,bake_anim=False,path_mode="STRIP")
