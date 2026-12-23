"""Capture a visual check of each category and grade from an unsaved editor session."""
import json
import time
import traceback
from pathlib import Path

import unreal as u

editor = u.get_editor_subsystem(u.UnrealEditorSubsystem)
actors = u.get_editor_subsystem(u.EditorActorSubsystem)
world = editor.get_editor_world()
root = Path(__file__).parent
name = world.get_name()
items = json.loads((root/"texel_wind90.json").read_text())["targets"]
all_actors = {a.get_actor_label():a for a in actors.get_all_level_actors()}
views = {}
for item in items:
    if item["scene"]==name:
        key = item["category"]+"_"+item["severity"]
        views.setdefault(key,all_actors[item["target_id"]])
assert len(views)==9
folder = root/name
folder.mkdir(exist_ok=True)
camera = actors.spawn_actor_from_class(u.SceneCapture2D,u.Vector(0,0,4000))
cap = camera.get_component_by_class(u.SceneCaptureComponent2D)
target = u.RenderingLibrary.create_render_target2d(world,768,512,u.TextureRenderTargetFormat.RTF_RGBA8)
target.set_editor_property("target_gamma",2.2)
cap.set_editor_property("texture_target",target)
cap.set_editor_property("capture_source",u.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
cap.set_editor_property("fov_angle",58)
cap.set_editor_property("capture_every_frame",True)
current = None
since = time.monotonic()


def tick(dt):
    global current,since
    if time.monotonic()-since<1.8:
        return
    try:
        if current:
            u.RenderingLibrary.export_render_target(world,target,str(folder),current+".png")
            u.log("WIND_OK "+current)
        if views:
            current,actor = views.popitem()
            p,b = actor.get_actor_bounds(False)
            radius = max(b.x,b.y)*2.9
            pos = p+actor.get_actor_forward_vector()*radius*.47+actor.get_actor_right_vector()*radius*.67+u.Vector(0,0,radius*.78)
            rot = u.MathLibrary.find_look_at_rotation(pos,p)
            camera.set_actor_location_and_rotation(pos,rot,False,False)
            editor.set_level_viewport_camera_info(pos,rot)
            since = time.monotonic()
            return
        actors.destroy_actor(camera)
    except Exception:
        u.log_error(traceback.format_exc())
    u.unregister_slate_post_tick_callback(handle)
    u.SystemLibrary.quit_editor()


handle = u.register_slate_post_tick_callback(tick)
