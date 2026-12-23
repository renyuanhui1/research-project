"""Run with -ExecutePythonScript in an isolated rendering editor, no map saves."""
import json
import time
import traceback
from pathlib import Path
import unreal as u

actors = u.get_editor_subsystem(u.EditorActorSubsystem)
editor = u.get_editor_subsystem(u.UnrealEditorSubsystem)
level = u.get_editor_subsystem(u.LevelEditorSubsystem)
root = Path(u.Paths.convert_relative_path_to_full(u.Paths.project_dir()))/"SourceArt"/"Texel"
views = [
    ("TexelAirfield", (-225,90,150), (-516,-285,2)),
    ("Oudeschild", (285,320,220), (25,-68,3)),
]
if editor.get_editor_world().get_name().endswith("2km"):
    root = root.with_name("Texel2km")
    views = [(name+"2km", pos, aim) for name,pos,aim in views]
views = [v for v in views if editor.get_editor_world().get_name()==v[0]]
assert len(views)==1
camera = None
start = time.monotonic()


def load(name, pos, aim):
    global camera, target
    world = editor.get_editor_world()
    assert world.get_path_name().split(".")[0]=="/Game/Texel/"+name+"/Maps/"+name
    mode = world.get_world_settings().get_editor_property("default_game_mode").get_name()
    assert "ProjectAirSim" in mode
    rows = json.loads((root/name/"objects.json").read_text())
    objs = {a.get_actor_label():a for a in actors.get_all_level_actors() if isinstance(a,u.StaticMeshActor)}
    assert len(objs)==len(rows)
    for r in rows:
        a = objs[r["name"]]
        c = a.static_mesh_component
        assert c.static_mesh and c.get_num_materials()==len(r["slots"]),r["name"]
        assert all(c.get_material(i) for i in range(c.get_num_materials()))
        p = a.get_actor_location()
        assert max(abs(x-y*100) for x,y in zip((p.x,p.y,p.z),r["xyz"]))<.1
    report = dict(map=name,mode=mode,verified=len(objs))
    if name.endswith("2km"):
        centers = set()
        for row in rows:
            assert row["group"]!="Backdrop"
            if row["group"]!="Ground":
                continue
            actor = objs[row["name"]]
            center, extent = actor.get_actor_bounds(False)
            assert abs(extent.x-25000)<1 and abs(extent.y-25000)<1
            assert actor.static_mesh_component.get_material(0).get_name()=="M_"+row["slots"][0]
            centers.add((round(center.x),round(center.y)))
        assert centers=={(x,y) for x in range(-75000,75001,50000) for y in range(-75000,75001,50000)}
        report.update(span_m=[2000,2000],tiles=len(centers),buildings=sum(r["group"]=="Buildings" for r in rows))
    (root/name/"reload.json").write_text(json.dumps(report))
    u.log("TEXEL_RELOAD "+name+" "+str(len(objs)))
    eye, goal = (u.Vector(*(x*100 for x in v)) for v in (pos,aim))
    rot = u.MathLibrary.find_look_at_rotation(eye,goal)
    editor.set_level_viewport_camera_info(eye,rot)
    camera = actors.spawn_actor_from_class(u.SceneCapture2D,eye,rot)
    comp = camera.get_component_by_class(u.SceneCaptureComponent2D)
    target = u.RenderingLibrary.create_render_target2d(world,1200,800,u.TextureRenderTargetFormat.RTF_RGBA8)
    target.set_editor_property("target_gamma",2.2)
    comp.set_editor_property("texture_target",target)
    comp.set_editor_property("capture_source",u.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
    comp.set_editor_property("fov_angle",64)
    comp.set_editor_property("capture_every_frame",True)


def tick(dt):
    global camera,start
    try:
        if time.monotonic()-start<6:
            return
        if camera is not None:
            name = views.pop(0)[0]
            u.RenderingLibrary.export_render_target(editor.get_editor_world(),target,str(root/name),"ue.png")
            actors.destroy_actor(camera)
            camera = None
        if views:
            start = float("inf")
            load(*views[0])
            start = time.monotonic()
            return
    except Exception:
        u.log_error(traceback.format_exc())
    u.unregister_slate_post_tick_callback(handle)
    u.SystemLibrary.quit_editor()


handle = u.register_slate_post_tick_callback(tick)
