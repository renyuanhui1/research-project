"""Build isolated V5 maps, then verify them in a fresh editor process."""
from pathlib import Path
from collections import Counter
import json
import unreal as u

out=Path(__file__).parent
root="/Game/TexelStudioV5"
ed=u.EditorAssetLibrary
level=u.get_editor_subsystem(u.LevelEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)

def read(name):
    return json.loads((out/(name+".json")).read_text())

catalog=read("catalog")
shells=read("shells")
fleet=read("fleet")
models={r["target_id"]:r for r in fleet}
models.update({r["id"]:r for r in shells if "id" in r})
names=sorted(set(r["scene"] for r in catalog))

def path(r):
    if "asset" in r:
        return root+"/Library/"+r["asset"].replace("-","_")+"/"+r["model"]
    if "slots" in r:return root+"/Shells/"+r["model"]
    assert r["category"]=="runway"
    return "/Game/TexelCivilV4/Meshes/"+r["model"]

def livery(c,r):
    slots={"business-jet":[8,11],"light-aircraft":[0,8],"utility-helicopter":[0],
           "light-helicopter":[0],"mobile-crane":[0],"hatchback":[0,15],"kei-van":[0]}
    key=r.get("asset")
    if key not in slots:return
    colors=[None,(.16,.39,.61),(.84,.32,.105),(.74,.82,.85),(.25,.53,.46),(.63,.18,.16),(.28,.33,.37)]
    if key=="mobile-crane":colors=[None,(1,.35,.7),(.52,.7,.61),(1,.14,.36)]
    i=int(r["target_id"].split("_")[-1])%len(colors)
    if not i:return
    for j in range(c.get_num_materials()):
        mat=c.get_material(j)
        if mat.get_name() not in ["MI_Slot%02d"%k for k in slots[key]]:continue
        dest=root+"/Finish/"+key.replace("-","_")+"_"+mat.get_name()+"_"+str(i)
        if not ed.does_asset_exist(dest):
            copy=ed.duplicate_asset(mat.get_path_name().split(".")[0],dest)
            u.MaterialEditingLibrary.set_material_instance_vector_parameter_value(copy,"Tint",u.LinearColor(*colors[i],1))
            actual=u.MaterialEditingLibrary.get_material_instance_vector_parameter_value(copy,"Tint")
            assert abs(actual.r-colors[i][0])<.001,(dest,actual)
            assert ed.save_loaded_asset(copy,False)
        c.set_material(j,ed.load_asset(dest))

def build(name):
    assert level.load_level("/Game/TexelCivilV4/Maps/"+name)
    lookup={a.get_actor_label():a for a in actors.get_all_level_actors()}
    prefix="TXA" if name.startswith("Texel") else "TXH"
    for a in lookup.values():
        if a.actor_has_tag("StormDebris"):assert actors.destroy_actor(a)
    for r in shells:
        if r["scene"]!=name or "replace" not in r:continue
        for key in r["replace"]:
            a=lookup.get(key) or lookup[prefix+"_Portal_"+key]
            assert actors.destroy_actor(a),key
        mesh=ed.load_asset(path(r))
        a=actors.spawn_actor_from_object(mesh,u.Vector(0,0,0))
        a.set_actor_location(u.Vector(0,0,0),False,False)
        a.set_actor_label(r["model"])
        a.set_folder_path("Surroundings/Town")
    for key,r in models.items():
        if r["scene"]!=name:continue
        a=lookup[key]
        mesh=ed.load_asset(path(r))
        assert mesh,path(r)
        c=a.static_mesh_component
        c.set_editor_property("override_materials",[])
        c.set_static_mesh(mesh)
        livery(c,r)
        assert c.static_mesh==mesh,key
    u.log("STUDIO_OK replaced "+name)

def check(name):
    world=editor.get_editor_world()
    assert "ProjectAirSim" in world.get_world_settings().get_editor_property("default_game_mode").get_name()
    all_a=actors.get_all_level_actors()
    lookup={a.get_actor_label():a for a in all_a}
    assert sum(a.actor_has_tag("CivilAssessment") for a in all_a)==45
    for r in shells:
        if r["scene"]!=name or "replace" not in r:continue
        a=lookup[r["model"]]
        assert a.static_mesh_component.static_mesh.get_name()==r["model"]
        assert a.get_actor_location().length()<.1
        assert not any(k in lookup or ("TXA" if name.startswith("Texel") else "TXH")+"_Portal_"+k in lookup for k in r["replace"])
    for r in fleet:
        if r["scene"]==name:
            assert lookup[r["target_id"]].static_mesh_component.static_mesh.get_name()==r["model"]
    rows=[]
    for row in catalog:
        if row["scene"]!=name:continue
        key=row["target_id"]
        a=lookup[key]
        c=a.static_mesh_component
        mesh=c.static_mesh
        r=models.get(key,row)
        assert mesh.get_path_name().split(".")[0]==path(r),key
        assert c.get_num_materials() and all(c.get_material(i) for i in range(c.get_num_materials())),key
        assert a.actor_has_tag("CivilAssessment") and all(a.actor_has_tag(row[k]) for k in ("target_id","category","severity"))
        p=a.get_actor_location()
        assert max(abs(getattr(p,k)-v*100) for k,v in zip("xyz",row["xyz"]))<.2,key
        assert abs((a.get_actor_rotation().yaw-row["yaw"]+180)%360-180)<.02
        assert all(abs(getattr(a.get_actor_scale3d(),k)-1)<.0001 for k in "xyz")
        b=mesh.get_bounding_box()
        bounds=list(r["bounds"])
        if "asset" in r:  # Raw Blender coordinates; FBX import flips lateral axis.
            bounds[1]=[-v for v in reversed(bounds[1])]
        error=max(abs(getattr(q,k)/100-lim[i]) for k,lim in zip("xyz",bounds) for i,q in enumerate((b.min,b.max)))
        assert error<=.05,(key,error,str(b),r["bounds"])
        rows.append(dict(scene=name,target_id=key,category=row["category"],severity=row["severity"],
                         variant=r.get("asset",r.get("profile",row["category"])),model=r["model"],
                         ue_actor_name=a.get_name(),bounds_error_m=round(error,5)))
    assert Counter(r["severity"] for r in rows)==dict(D0=15,D1=15,D2=15)
    u.log("STUDIO_OK checked "+name+" "+str(len(rows)))
    return rows

cmd=u.SystemLibrary.get_command_line()
rows=[]
for name in names:
    dest=root+"/Maps/"+name
    review=root+"/Proof/"+name
    if "-StudioBuild" in cmd:
        if ed.does_asset_exist(review):continue
        build(name)
        check(name)
        assert u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),review)
    elif "-StudioPublish" in cmd:
        assert not ed.does_asset_exist(dest)
        assert level.load_level(review)
        check(name)
        assert u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),dest)
    elif "-StudioVerify" in cmd:
        assert level.load_level(dest)
        rows.extend(check(name))
if rows:
    (out/"texel_studio90_v5.json").write_text(json.dumps(dict(map_root=root+"/Maps",targets=rows),indent=2))
u.log("STUDIO_OK complete")

