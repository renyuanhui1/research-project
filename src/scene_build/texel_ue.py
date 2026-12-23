"""Create TexelAirfield and Oudeschild in UE 5.2 without replacing populated maps."""
import json
import sys
from pathlib import Path

import unreal as u

sys.path.insert(0, str(Path(__file__).parent))
import harbor_import as hi
import harbor_level as hl

suffix = "2km" if "-Texel2km" in u.SystemLibrary.get_command_line() else ""
src = Path(u.Paths.convert_relative_path_to_full(u.Paths.project_dir()))/"SourceArt"/("Texel"+suffix)
ed, level, actors = hi.ED, hl.LEVEL, hl.ACTORS
tools = hi.tools


def task(file, dest):
    job = u.AssetImportTask()
    for key,value in dict(filename=str(file),destination_path=dest,automated=True,save=True).items():
        job.set_editor_property(key,value)
    if file.suffix == ".fbx":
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
        job.set_editor_property("options",opts)
    return job


def create(folder):
    name = folder.name
    root = "/Game/Texel/"+name
    world = root+"/Maps/"+name
    records = json.loads((folder/"objects.json").read_text())
    half_tile_cm = json.loads((folder/"plan.json").read_text()).get("tile_size",512)*50
    extend = False
    if ed.does_asset_exist(world):
        if not level.load_level(world):
            raise RuntimeError(world)
        existing = {a.get_actor_label() for a in actors.get_all_level_actors() if isinstance(a,u.StaticMeshActor)}
        if existing:
            if existing != {r["name"] for r in records if r["group"] not in ("Backdrop","Bank")}:
                u.log("TEXEL_EXISTING "+name)
                return
            extend = True
            records = [r for r in records if r["name"] not in existing]
    hi.ROOT = root
    tasks = []
    for f in list(folder.glob("T_*.jpg"))+[folder/"fbx"/(o["name"]+".fbx") for o in records]:
        dest = root+("/Meshes" if f.suffix==".fbx" else "/Textures")
        if not ed.does_asset_exist(dest+"/"+f.stem):
            tasks.append(task(f,dest))
    for i in range(0, len(tasks), 8):
        tools.import_asset_tasks(tasks[i:i+8])
        if i % 80 == 0:
            u.log("TEXEL_IMPORT "+name+" "+str(i)+" / "+str(len(tasks)))
    for f in folder.glob("T_*.jpg"):
        hi.material(f.stem,root+"/Textures/"+f.stem,rough=.92)
    for row in records:
        mesh = ed.load_asset(root+"/Meshes/"+row["name"])
        if not mesh:
            raise RuntimeError(row["name"])
        for i,s in enumerate(mesh.static_materials):
            key = str(s.material_slot_name)
            if key not in row["slots"]:
                raise RuntimeError((row["name"],key,row["slots"]))
            mat = ed.load_asset((root if key.startswith("T_") else "/Game/CoastalHarbor")+"/Materials/M_"+key)
            if not mat:
                raise RuntimeError(key)
            mesh.set_material(i,mat)
        mesh.get_editor_property("body_setup").set_editor_property(
            "collision_trace_flag",u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        if not ed.save_loaded_asset(mesh,False):
            raise RuntimeError(mesh.get_name())
    if not ed.does_asset_exist(world) and not level.new_level(world):
        raise RuntimeError(world)
    if not extend:
        hl.environment()
    for a in actors.get_all_level_actors():
        if str(a.get_folder_path()).startswith("Harbor/"):
            a.set_folder_path(name+"/Environment")
        if isinstance(a,u.PlayerStart):
            a.set_actor_label(name+"_Start")
            a.set_actor_location(hl.loc(0,0,6),False,False)
    for row in records:
        a = hl.place(root+"/Meshes/"+row["name"],row["xyz"],row["group"],row["name"])
        a.set_folder_path(name+"/"+row["group"])
        if row["group"]=="Backdrop":
            a.set_actor_enable_collision(False)
        a.set_editor_property("tags",[name,row["group"],row["name"]])
        if row["group"]=="Ground":
            c,b = a.get_actor_bounds(False)
            if abs(b.x-half_tile_cm)>3 or abs(b.y-half_tile_cm)>3:
                raise RuntimeError(str(b))
    if name.startswith("Oudeschild"):
        loc, rot = hl.loc(280,350,158),u.Rotator(yaw=-132,pitch=-25)
    else:
        loc, rot = hl.loc(-180,120,130),u.Rotator(yaw=-130,pitch=-25)
    u.EditorLevelLibrary.set_level_viewport_camera_info(loc,rot)
    if not level.save_current_level():
        raise RuntimeError(world)
    u.log("TEXEL_SAVED "+world+" "+str(len(records)))


for site in ("TexelAirfield","Oudeschild"):
    create(src/(site+suffix))
u.log("TEXEL_COMPLETE")
