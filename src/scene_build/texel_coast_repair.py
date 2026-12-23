"""Apply the terrain and waterline correction to the existing Coast levels."""
from pathlib import Path
import json
import unreal as u
out=Path(__file__).parent
ed=u.EditorAssetLibrary
tools=u.AssetToolsHelpers.get_asset_tools()
lib=u.MaterialEditingLibrary
root="/Game/TexelCoast"

def rim(scene):
    name="Rim_"+scene.removesuffix("2kmCivil")
    folder=root+"/Materials"
    dest=folder+"/MI_"+name
    if ed.does_asset_exist(dest):return ed.load_asset(dest)
    inst=tools.create_asset("MI_"+name,folder,u.MaterialInstanceConstant,u.MaterialInstanceConstantFactoryNew())
    lib.set_material_instance_parent(inst,ed.load_asset(folder+"/M_Ground"))
    tex=ed.load_asset("/Game/TexelCivilV4/Textures/"+name)
    if not tex:raise RuntimeError(name)
    lib.set_material_instance_texture_parameter_value(inst,"Ortho",tex)
    ed.save_loaded_asset(inst,False)
    return inst

def yacht(label):
    model="SM_"+label+"_D2_Waterline"
    folder=root+"/Yachts"
    if not ed.does_asset_exist(folder+"/"+model):
        opts=u.FbxImportUI()
        for k in ("automated_import_should_detect_type","import_materials","import_textures","import_as_skeletal"):
            opts.set_editor_property(k,False)
        opts.set_editor_property("mesh_type_to_import",u.FBXImportType.FBXIT_STATIC_MESH)
        data=opts.static_mesh_import_data
        data.set_editor_property("combine_meshes",True)
        data.set_editor_property("auto_generate_collision",False)
        data.set_editor_property("generate_lightmap_u_vs",False)
        job=u.AssetImportTask()
        for k,v in dict(filename=str(out/(model+".fbx")),destination_path=folder,automated=True,save=True,options=opts).items():
            job.set_editor_property(k,v)
        tools.import_asset_tasks([job])
    mesh=ed.load_asset(folder+"/"+model)
    for j,slot in enumerate(mesh.static_materials):
        key=str(slot.material_slot_name).split("_")[0]
        m=ed.load_asset("/Game/TexelStudioV5/Library/sailing_yacht/MI_"+key)
        if not m:raise RuntimeError(key)
        mesh.set_material(j,m)
    mesh.get_editor_property("body_setup").set_editor_property("collision_trace_flag",u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    ed.save_loaded_asset(mesh,False)
    return mesh

def apply(scene,records):
    actors=u.get_editor_subsystem(u.EditorActorSubsystem)
    for a in actors.get_all_level_actors():
        k=a.get_actor_label()
        if a.actor_has_tag("Rim"):
            a.static_mesh_component.set_material(0,rim(scene))
            u.log("FIXED "+k)
        elif k in ("TXH_Vessel_005","TXH_Vessel_012"):
            mesh=yacht(k)
            a.static_mesh_component.set_static_mesh(mesh)
            records[k]["model"]=mesh.get_name()
            u.log("FIXED "+mesh.get_name())

if __name__=="__main__":
    manifest=out/"texel_coast90.json"
    data=json.loads(manifest.read_text())
    records={r["target_id"]:r for r in data["targets"]}
    levels=u.get_editor_subsystem(u.LevelEditorSubsystem)
    for name in ("TexelAirfield2kmCivil","Oudeschild2kmCivil"):
        if not levels.load_level(root+"/Maps/"+name):raise RuntimeError(name)
        apply(name,records)
        if not levels.save_current_level():raise RuntimeError(name)
    manifest.write_text(json.dumps(data,indent=2))
