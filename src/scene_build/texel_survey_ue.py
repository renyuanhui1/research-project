"""Import the revised civil fleet into copies of the Coast levels."""
import unreal as u
import json
from pathlib import Path

out=Path(__file__).parent
manifest=out/"texel_survey90.json"
data=json.loads(manifest.read_text())
rows={r["target_id"]:r for r in data["targets"] if r["model"].startswith("Survey_")}
assets=u.EditorAssetLibrary
tools=u.AssetToolsHelpers.get_asset_tools()
levels=u.get_editor_subsystem(u.LevelEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
folder="/Game/TexelSurvey/Fleet"
base="/Game/TexelStudioV5/Library/"
glass=assets.load_asset("/Game/TexelField/Materials/M_SmokedGlass")
glazing={"business-jet":24,"light-aircraft":11,"light-helicopter":6,"utility-helicopter":6,
         "classic-coupe":17,"hatchback":9,"ambulance":1,"city-taxi":14,"kei-van":12,
         "family-minivan":14,"fire-engine":1,"mobile-crane":1,"rigid-inflatable-boat":2}

def load(r):
    name=r["model"]
    path=folder+"/"+name
    if not assets.does_asset_exist(path):
        opt=u.FbxImportUI()
        for key in ("automated_import_should_detect_type","import_materials","import_textures","import_as_skeletal"):
            opt.set_editor_property(key,False)
        opt.set_editor_property("mesh_type_to_import",u.FBXImportType.FBXIT_STATIC_MESH)
        d=opt.static_mesh_import_data
        d.set_editor_property("combine_meshes",True)
        d.set_editor_property("auto_generate_collision",False)
        d.set_editor_property("generate_lightmap_u_vs",False)
        job=u.AssetImportTask()
        for k,v in dict(filename=str(out/(name+".fbx")),destination_path=folder,automated=True,options=opt,save=True).items():
            job.set_editor_property(k,v)
        tools.import_asset_tasks([job])
    mesh=assets.load_asset(path)
    variant=r["variant"]
    lib=variant.replace("-","_")
    for j,slot in enumerate(mesh.static_materials):
        key=str(slot.material_slot_name).split("_")[0]
        mat=assets.load_asset(base+lib+"/MI_"+key)
        if not mat:raise ValueError((name,key))
        if key=="Slot%02d"%glazing.get(variant,-1):mat=glass
        mesh.set_material(j,mat)
    mesh.get_editor_property("body_setup").set_editor_property("collision_trace_flag",u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    assets.save_loaded_asset(mesh,False)
    return mesh

meshes={k:load(r) for k,r in rows.items()}
u.log("SURVEY imported "+str(len(meshes)))
for name in ["TexelAirfield2kmCivil","Oudeschild2kmCivil"]:
    if not levels.load_level("/Game/TexelCoast/Maps/"+name):raise RuntimeError(name)
    lookup={a.get_actor_label():a for a in actors.get_all_level_actors()}
    for r in data["targets"]:
        if r["scene"]!=name:continue
        key=r["target_id"]
        a=lookup[key]
        r["ue_actor_name"]=a.get_name()
        if key not in meshes:continue
        c=a.static_mesh_component
        # Keep the existing paint only where the source material belongs to this model.
        lib=r["variant"].replace("-","_")
        paint={}
        for j,slot in enumerate(c.static_mesh.static_materials):
            mat=c.get_material(j)
            if mat and mat.get_name().startswith(lib+"_MI_"):
                paint[str(slot.material_slot_name).split("_")[0]]=mat
        c.set_editor_property("override_materials",[])
        c.set_static_mesh(meshes[key])
        for j,slot in enumerate(c.static_mesh.static_materials):
            slot_name=str(slot.material_slot_name).split("_")[0]
            if slot_name in paint:c.set_material(j,paint[slot_name])
        if key in ("TXA_Aircraft_016","TXA_Aircraft_019","TXA_Aircraft_021","TXA_Aircraft_024"):
            for actor in lookup.values():
                if actor.get_actor_label().startswith("Ash_"+key):
                    half=meshes[key].get_bounding_box().max.x
                    actor.set_actor_location(a.get_actor_location()-a.get_actor_forward_vector()*(half*.69)+u.Vector(0,0,155),False,False)
    if not u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),data["map_root"]+"/"+name):raise RuntimeError(name)
    u.log("SURVEY saved "+name)
manifest.write_text(json.dumps(data,indent=2))
