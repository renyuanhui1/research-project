"""Editor-only three-view visual audit; never save the capture camera."""
from pathlib import Path
import json, time, traceback
import unreal as u

root=Path(__file__).parent
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
world=editor.get_editor_world()
views=[]
items={a.get_actor_label():a for a in actors.get_all_level_actors() if a.actor_has_tag("CivilAssessment")}
folder=root/"Images"
folder.mkdir(exist_ok=True)
for row in json.loads((root/"catalog.json").read_text()):
    if row["scene"]!=world.get_name(): continue
    key=row["target_id"]
    a=items[key]
    loc,b=a.get_actor_bounds(False)
    forward,right=a.get_actor_forward_vector(),a.get_actor_right_vector()
    if row["category"]=="runway":
        loc=a.get_actor_location()
        b=u.Vector(1270,1270,5)
    radius=max(b.x,b.y,b.z)
    for label,alt in [("near",0),("30m",3000),("45m",4500)]:
        if alt:
            eye=loc+u.Vector(0,0,max(alt,2.36*max(b.x,b.y)+b.z))
            rot=u.Rotator(pitch=-90,yaw=0)
        else:
            eye=loc+(forward*.58+right*.71+u.Vector(0,0,.76))*radius*2.75
            rot=u.MathLibrary.find_look_at_rotation(eye,loc)
        views.append((key+"_"+label,eye,rot))
assert len(views)==135
prefix="TXA" if world.get_name().startswith("Texel") else "TXH"
views.append((prefix+"_outline",u.Vector(0,0,319000),u.Rotator(pitch=-90)))
views.append((prefix+"_district",u.Vector(-57500,-45300,21200) if prefix=="TXA" else u.Vector(37100,45900,19000),
    u.Rotator(pitch=-28,yaw=51 if prefix=="TXA" else -130)))
entrances=[]
for r in json.loads((root/"catalog.json").read_text()):
    if r["target_id"] not in items or r["category"] not in ("hangar","building"):continue
    a=items[r["target_id"]]
    p=a.get_actor_location()
    f=a.get_actor_forward_vector()
    right=a.get_actor_right_vector()
    edge=p+f*(r["length"]*50)
    # Three parallel sight lines across the doorway; this is not a vehicle clearance test.
    hits=[]
    for side in (-70,0,70):
        mid=edge+right*side+u.Vector(0,0,149)
        hit=u.SystemLibrary.line_trace_single(world,mid+f*220,mid-f*280,u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,[],u.DrawDebugTrace.NONE,True)
        hits.append(bool(hit))
    entrances.append([r["target_id"],hits])
    if len(entrances)==1:
        eye=edge+f*930+right*220+u.Vector(0,0,268)
        views.append((prefix+"_door",eye,u.MathLibrary.find_look_at_rotation(eye,p+u.Vector(0,0,254))))
(root/(prefix+"_entry.json")).write_text(json.dumps(entrances))
if "-RepeatFirst" in u.SystemLibrary.get_command_line():
    views=[views[0]]*3
camera=actors.spawn_actor_from_class(u.SceneCapture2D,u.Vector(0,0,4200))
cap=camera.get_component_by_class(u.SceneCaptureComponent2D)
target=u.RenderingLibrary.create_render_target2d(world,768,576,u.TextureRenderTargetFormat.RTF_RGBA8)
target.set_editor_property("target_gamma",2.2)
cap.set_editor_property("texture_target",target)
cap.set_editor_property("capture_source",u.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
cap.set_editor_property("fov_angle",68)
cap.set_editor_property("capture_every_frame",True)
now=time.monotonic()
active=None
frames=0


def tick(dt):
    global now,active,frames
    frames+=1
    if frames<7 or time.monotonic()-now<(.36 if active else 3): return
    try:
        if active:
            u.RenderingLibrary.export_render_target(world,target,str(folder),active+".png")
        if views:
            active,p,r=views.pop(0)
            camera.set_actor_location_and_rotation(p,r,False,False)
            editor.set_level_viewport_camera_info(p,r)
            now=time.monotonic()
            frames=0
            return
        actors.destroy_actor(camera)
        u.log("CIVIL_OK capture "+world.get_name())
    except Exception:
        u.log_error(traceback.format_exc())
    u.unregister_slate_post_tick_callback(handle)
    u.SystemLibrary.quit_editor()


handle=u.register_slate_post_tick_callback(tick)
