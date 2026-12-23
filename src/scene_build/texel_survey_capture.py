"""Capture the same local views in Coast and Survey, including all unchanged references."""
from pathlib import Path
import unreal as u
import time,traceback

out=Path(__file__).parent
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
world=editor.get_editor_world()
before="-SurveyBefore" in u.SystemLibrary.get_command_line()
folder=out/("Before" if before else "Images")
folder.mkdir(exist_ok=True)
views=[]
for a in sorted(actors.get_all_level_actors(),key=lambda item:item.get_actor_label()):
    if not a.actor_has_tag("CivilAssessment"):continue
    key=a.get_actor_label()
    if before and not any(k in key for k in ("Aircraft","Vehicle","Crane","Vessel")):continue
    p,extent=a.get_actor_bounds(False)
    if a.actor_has_tag("runway"):
        p=a.get_actor_location()
        extent=u.Vector(1200,1200,50)
    direction=a.get_actor_forward_vector()*.64+a.get_actor_right_vector()*.768
    radius=max(extent.x,extent.y,extent.z,175)
    for label,delta in [("near",direction*1.79+u.Vector(0,0,1.54)),("far",direction*2.72+u.Vector(0,0,3.4))]:
        eye=p+delta*radius
        views.append((key+"_"+label,eye,u.MathLibrary.find_look_at_rotation(eye,p)))
views.insert(0,views[0])
camera=actors.spawn_actor_from_class(u.SceneCapture2D,u.Vector(0,0,4500))
cap=camera.get_component_by_class(u.SceneCaptureComponent2D)
target=u.RenderingLibrary.create_render_target2d(world,1920,1080,u.TextureRenderTargetFormat.RTF_RGBA8)
target.set_editor_property("target_gamma",2.2)
cap.set_editor_property("texture_target",target)
cap.set_editor_property("capture_source",u.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
cap.set_editor_property("fov_angle",72)
cap.set_editor_property("capture_every_frame",True)
now=time.monotonic()
active=None
frames=0
def tick(dt):
    global active,now,frames
    frames+=1
    if frames<8 or time.monotonic()-now<(.45 if active else 5):return
    try:
        if active:u.RenderingLibrary.export_render_target(world,target,str(folder),active+".png")
        if views:
            active,p,rot=views.pop(0)
            camera.set_actor_location_and_rotation(p,rot,False,False)
            editor.set_level_viewport_camera_info(p,rot)
            now=time.monotonic()
            frames=0
            return
        actors.destroy_actor(camera)
        u.log("SURVEY capture "+world.get_name())
    except Exception:
        u.log_error(traceback.format_exc())
    u.unregister_slate_post_tick_callback(handle)
    u.SystemLibrary.quit_editor()
handle=u.register_slate_post_tick_callback(tick)
