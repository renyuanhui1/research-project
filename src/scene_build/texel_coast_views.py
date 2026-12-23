"""Capture authored views of the saved levels, without saving the review camera."""
from pathlib import Path
import time,traceback
import unreal as u
out=Path(__file__).parent
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
world=editor.get_editor_world()
is_air=world.get_name().startswith("Texel")
views=([("Airliner",(-611,164,22),(-562,155,4)),
        ("Hangars",(-471,-67,28),(-545,-91,5)),
        ("Airport",(-555,-330,159),(-312,-165,2)),
        ("Apron",(-459,-129,19),(-483,-151,3)),
        ("Terminal",(-340,-340,52),(-407,-246,5))] if is_air else
       [("Port",(348,457,167),(40,112,5)),
        ("Quay",(42,188,32),(-43,183,3)),
        ("Yard",(68,391,56),(138,323,2)),
        ("Warehouses",(-291,402,51),(-353,478,4)),
        ("SmallBoat",(2,167,6),(-5,161.5,.15)),
        ("Slip",(-55,462,8),(-65,457,.1)),
        ("Dock",(132,141,34),(101,72,3))])
if "-CoastWaterline" in u.SystemLibrary.get_command_line():
    views=[("AirportRim" if is_air else "PortRim",(0,0,3900),(.001,0,0))]
    for a in actors.get_all_level_actors():
        k=a.get_actor_label()
        if not k.startswith("TXH_Vessel_"):continue
        loc=a.get_actor_location()
        extent=a.static_mesh_component.static_mesh.get_bounding_box().max.x/100
        radius=max(extent*2.5,6)
        p=loc+a.get_actor_right_vector()*(radius*100)+a.get_actor_forward_vector()*(radius*17)
        views.append((k,(p.x/100,p.y/100,2+radius*.19),(loc.x/100,loc.y/100,radius*.052)))
views.insert(0,views[0])
camera=actors.spawn_actor_from_class(u.SceneCapture2D,u.Vector(0,0,4000))
cap=camera.get_component_by_class(u.SceneCaptureComponent2D)
target=u.RenderingLibrary.create_render_target2d(world,1440,900,u.TextureRenderTargetFormat.RTF_RGBA8)
target.set_editor_property("target_gamma",2.2)
cap.set_editor_property("texture_target",target)
cap.set_editor_property("capture_source",u.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
cap.set_editor_property("fov_angle",63)
cap.set_editor_property("capture_every_frame",True)
now=time.monotonic()
active=None
def tick(dt):
    global active,now
    if time.monotonic()-now<(1.35 if active else 5):return
    try:
        if active:u.RenderingLibrary.export_render_target(world,target,str(out),active+".png")
        if views:
            active,eye,goal=views.pop(0)
            p=u.Vector(*eye)*100
            rot=u.MathLibrary.find_look_at_rotation(p,u.Vector(*goal)*100)
            camera.set_actor_location_and_rotation(p,rot,False,False)
            editor.set_level_viewport_camera_info(p,rot)
            now=time.monotonic()
            return
        actors.destroy_actor(camera)
        u.log("COAST capture "+world.get_name())
    except Exception:
        u.log_error(traceback.format_exc())
    u.unregister_slate_post_tick_callback(handle)
    u.SystemLibrary.quit_editor()
handle=u.register_slate_post_tick_callback(tick)
