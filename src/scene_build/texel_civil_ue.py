"""UE 5.2. New packages only; background maps and old model libraries are read-only."""
import json
import sys
from collections import Counter
from pathlib import Path
import unreal as u

out = Path(__file__).parent
sys.path.insert(0,str(out))
import harbor_import as hi

root = "/Game/TexelCivilV4"
ed, tools = hi.ED,hi.tools
level = u.get_editor_subsystem(u.LevelEditorSubsystem)
actor = u.get_editor_subsystem(u.EditorActorSubsystem)
editor = u.get_editor_subsystem(u.UnrealEditorSubsystem)
catalog = json.loads((out/"catalog.json").read_text())
context = json.loads((out/"context.json").read_text())
names = sorted(set(r["scene"] for r in catalog))
material = root+"/Materials/M_CivilEnamel"


def import_new():
    hi.ROOT = root
    mat = hi.material("CivilEnamel",vertex=True,rough=.56,metal=.07)
    tasks = []
    for photo in out.glob("Rim_*.jpg"):
        tex=root+"/Textures/"+photo.stem
        if not ed.does_asset_exist(tex):
            t=u.AssetImportTask()
            for k,v in dict(filename=str(photo),destination_path=root+"/Textures",automated=True,save=True).items():
                t.set_editor_property(k,v)
            tools.import_asset_tasks([t])
        hi.material(photo.stem,tex,rough=.92)
    added=[]
    for r in catalog+context:
        file = out/"Active"/(r["model"]+".fbx")
        if ed.does_asset_exist(root+"/Meshes/"+file.stem): continue
        added.append(r)
        job = u.AssetImportTask()
        opts = u.FbxImportUI()
        opts.set_editor_property("automated_import_should_detect_type",False)
        opts.set_editor_property("mesh_type_to_import",u.FBXImportType.FBXIT_STATIC_MESH)
        for key in ("import_materials","import_textures","import_as_skeletal"):
            opts.set_editor_property(key,False)
        data = opts.static_mesh_import_data
        data.set_editor_property("combine_meshes",True)
        data.set_editor_property("vertex_color_import_option",u.VertexColorImportOption.REPLACE)
        data.set_editor_property("auto_generate_collision",False)
        data.set_editor_property("generate_lightmap_u_vs",False)
        for key,value in dict(filename=str(file),destination_path=root+"/Meshes",automated=True,save=True,options=opts).items():
            job.set_editor_property(key,value)
        tasks.append(job)
    for i in range(0,len(tasks),8):
        tools.import_asset_tasks(tasks[i:i+8])
    for r in added:
        mesh = ed.load_asset(root+"/Meshes/"+r["model"])
        assert mesh and len(mesh.static_materials)==1,r["model"]
        slot=ed.load_asset(root+"/Materials/M_"+r["texture"]) if "texture" in r else mat
        if r["category"]=="Offshore":
            slot=ed.load_asset("/Game/CoastalHarbor/Materials/M_Water")
        assert slot
        mesh.set_material(0,slot)
        mesh.get_editor_property("body_setup").set_editor_property("collision_trace_flag",u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        assert ed.save_loaded_asset(mesh,False)
    u.log("CIVIL_OK import")


def build(name):
    base = name[:-5]
    assert level.load_level("/Game/Texel/"+base+"/Maps/"+base)
    lookup = {a.get_actor_label():a for a in actor.get_all_level_actors()}
    for r in catalog+context:
        if r["scene"]!=name: continue
        if r["replace"]: assert actor.destroy_actor(lookup[r["replace"]])
        mesh = ed.load_asset(root+"/Meshes/"+r["model"])
        pos = u.Vector(*(v*100 for v in r["xyz"]))
        a = actor.spawn_actor_from_object(mesh,pos,u.Rotator(yaw=r["yaw"]))
        a.set_actor_location(pos,False,False)
        a.set_actor_label(r["target_id"])
        if r["severity"]=="Context":
            a.set_folder_path("Surroundings/"+r["category"])
            a.set_editor_property("tags",["CivilContext",r["category"]])
            if r["category"] in ("StormDebris","Boundary","Rim","Offshore"):
                a.set_actor_enable_collision(False)
            continue
        a.set_folder_path("CivilAssessment/"+r["category"].title()+"/"+r["severity"])
        a.set_editor_property("tags",["CivilAssessment",r["target_id"],r["category"],r["severity"]])
    eye,goal = ((-503,-409,88),(-331,-192,4)) if name.startswith("Texel") else ((370,425,130),(42,103,3))
    start,end=(u.Vector(*(v*100 for v in xyz)) for xyz in (eye,goal))
    editor.set_level_viewport_camera_info(start,u.MathLibrary.find_look_at_rotation(start,end))
    return check(name)


def check(name):
    rows = []
    world = editor.get_editor_world()
    assert "ProjectAirSim" in world.get_world_settings().get_editor_property("default_game_mode").get_name()
    targets = [a for a in actor.get_all_level_actors() if a.actor_has_tag("CivilAssessment")]
    background = {a.get_actor_label():a for a in actor.get_all_level_actors() if a.actor_has_tag("CivilContext")}
    expected = [r for r in context if r["scene"]==name]
    assert len(background)==len(expected)
    for r in expected:
        c=background[r["target_id"]].static_mesh_component
        assert c.static_mesh.get_name()==r["model"] and c.get_material(0)
    u.log("CIVIL_OK environment "+str(Counter(r["category"] for r in expected)))
    lookup = {a.get_actor_label():a for a in targets}
    assert len(targets)==len(lookup)==45
    for r in catalog:
        if r["scene"]!=name: continue
        a = lookup[r["target_id"]]
        c = a.static_mesh_component
        mesh = c.static_mesh
        assert mesh.get_path_name().split(".")[0]==root+"/Meshes/"+r["model"]
        assert c.get_num_materials()==1 and c.get_material(0).get_path_name().split(".")[0]==material
        assert all(a.actor_has_tag(r[k]) for k in ("target_id","category","severity"))
        p = a.get_actor_location()
        assert max(abs(getattr(p,k)-v*100) for k,v in zip("xyz",r["xyz"]))<.2
        assert abs((a.get_actor_rotation().yaw-r["yaw"]+180)%360-180)<.02
        assert all(abs(getattr(a.get_actor_scale3d(),k)-1)<.0001 for k in "xyz")
        b = mesh.get_bounding_box()
        deviation = max(abs(getattr(q,k)/100-lim[i]) for k,lim in zip("xyz",r["bounds"]) for i,q in enumerate((b.min,b.max)))
        assert deviation<=.05,(r["target_id"],deviation,str(b),r["bounds"])
        rows.append(dict(scene=name,target_id=r["target_id"],category=r["category"],severity=r["severity"],variant=r.get("style",r["category"]),
                         model=r["model"],ue_actor_name=a.get_name(),bounds_error_m=round(deviation,5)))
    assert Counter(r["severity"] for r in rows)==dict(D0=15,D1=15,D2=15)
    u.log("CIVIL_OK checked "+name+" "+str(len(rows)))
    return rows


cmd=u.SystemLibrary.get_command_line()
if "-CivilBuild" in cmd:
    import_new()
    for name in names:
        dest=root+"/FinalCheck/"+name
        if not ed.does_asset_exist(dest):
            build(name)
            assert u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),dest)
elif "-CivilPublish" in cmd:
    for name in names:
        dest=root+"/Maps/"+name
        assert not ed.does_asset_exist(dest)
        assert level.load_level(root+"/FinalCheck/"+name)
        check(name)
        assert u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),dest)
elif "-CivilVerify" in cmd:
    rows=[]
    for name in names:
        assert level.load_level(root+"/Maps/"+name)
        rows.extend(check(name))
    (out/"texel_civil90_v4.json").write_text(json.dumps(dict(map_root=root+"/Maps",targets=rows),indent=2))
