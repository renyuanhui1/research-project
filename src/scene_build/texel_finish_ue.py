"""Apply the finish pass to copies of the two civilian simulation levels."""
import sys,json,math,random
from pathlib import Path
import unreal as u
out=Path(__file__).parent
sys.path.insert(0,str(out))
import harbor_import as hi
ed,tools,lib=hi.ED,hi.tools,hi.lib
root=hi.ROOT="/Game/TexelField"
level=u.get_editor_subsystem(u.LevelEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
catalog=json.loads((out/"catalog.json").read_text())
fleet={r["target_id"]:r for r in json.loads((out/"fleet.json").read_text())}

def asset(file):
    dest=root+"/Art"
    if not ed.does_asset_exist(dest+"/"+file.stem):
        job=u.AssetImportTask()
        for k,v in dict(filename=str(file),destination_path=dest,automated=True,save=True).items():
            job.set_editor_property(k,v)
        if file.suffix==".fbx":
            opt=u.FbxImportUI()
            for k in ("automated_import_should_detect_type","import_textures","import_materials","import_as_skeletal"):
                opt.set_editor_property(k,False)
            opt.set_editor_property("mesh_type_to_import",u.FBXImportType.FBXIT_STATIC_MESH)
            data=opt.static_mesh_import_data
            data.set_editor_property("combine_meshes",True)
            data.set_editor_property("vertex_color_import_option",u.VertexColorImportOption.REPLACE)
            for k in ("auto_generate_collision","generate_lightmap_u_vs"):data.set_editor_property(k,False)
            job.set_editor_property("options",opt)
        tools.import_asset_tasks([job])
    return ed.load_asset(dest+"/"+file.stem)

def stain(name):
    dest=root+"/Materials"
    if ed.does_asset_exist(dest+"/M_"+name):return ed.load_asset(dest+"/M_"+name)
    tex=asset(out/(name+".png"))
    mat=tools.create_asset("M_"+name,dest,u.Material,u.MaterialFactoryNew())
    mat.set_editor_property("material_domain",u.MaterialDomain.MD_DEFERRED_DECAL)
    mat.set_editor_property("blend_mode",u.BlendMode.BLEND_TRANSLUCENT)
    t=lib.create_material_expression(mat,u.MaterialExpressionTextureSample,-400,0)
    t.set_editor_property("texture",tex)
    lib.connect_material_property(t,"RGB",u.MaterialProperty.MP_BASE_COLOR)
    lib.connect_material_property(t,"A",u.MaterialProperty.MP_OPACITY)
    lib.recompile_material(mat)
    ed.save_loaded_asset(mat,False)
    return mat

def draw(r,kind,x,y,z,l,w,h,yaw=0):
    a=math.radians(r["yaw"])
    p=u.Vector(*(v*100 for v in r["xyz"]))+u.Vector(x*math.cos(a)-y*math.sin(a),x*math.sin(a)+y*math.cos(a),z)*100
    actor=actors.spawn_actor_from_class(u.DecalActor,p,u.Rotator(pitch=-90,yaw=r["yaw"]+yaw))
    c=actor.get_component_by_class(u.DecalComponent)
    c.set_editor_property("decal_size",u.Vector(h*100,w*100,l*100))
    c.set_editor_property("fade_screen_size",.001)
    c.set_decal_material(decals[kind])
    actor.set_actor_label(kind+"_"+r["target_id"])
    actor.set_folder_path("Surface/"+kind)

def detail(r):
    rand=random.Random(r["target_id"])
    R=rand.uniform
    cat,g,i=r["category"],int(r["severity"][1]),r["index"]
    if cat=="runway":
        for a,b,d in [(0,1,4.4),(-35,-5,3.1),(77,5,3.9),(-132,3,4.3),(-231,-2,4),(182,-4,3.8),(263,1,5.7),(293,5,4.1),(-315,3,4.7)]:
            draw(r,"Ash",a,b,.5,d*2.4,d*1.92,2,R(-80,80))
        for _ in range(35):draw(r,"Rubber",R(-392,392),R(-4,4),.3,R(5,19),R(1,4),1.5,R(-4,4))
        return
    if cat in ("hangar","building"):
        l,w=r["length"],r["width"]
        draw(r,"Wear",l*.52,0,0,5,w*.45,.5)
        if g:
            center=random.Random(r["target_id"]).uniform(-.29,.29)*l*.5
            draw(r,"Ash",center,(-1 if i%2 else 1)*w*(.275 if g==1 else .06),6,l*(.32 if g==1 else .65),w*(.26 if g==1 else .68),6,R(-10,10))
        return
    (x1,x2),(y1,y2),(z1,z2)=fleet[r["target_id"]]["bounds"]
    l,w,h=x2-x1,y2-y1,z2-z1
    if cat not in ("vessel","tower"):
        draw(r,"Rubber",l*.34,R(-1,1),0,l*.37,3,.29,R(-15,15))
        draw(r,"Wear",R(-.25,.25)*l,R(-.5,.5),0,l*.8,w*.55,.22)
    if not g:return
    side=-1 if (i//2)%2 else 1
    if cat=="vehicle":
        x=(1 if i%3 else -1)*.37*l if g==1 else R(-.16,.16)*l
        draw(r,"Ash",x,.08*side*w,h*.49,l*(.32 if g==1 else .8),w*(.73 if g==1 else 1.3),h*.51,R(-23,23))
    elif cat=="aircraft":
        tail=g==1 and i%4==0 and "helicopter" not in fleet[r["target_id"]]["asset"]
        draw(r,"Ash",(-.38 if tail else -.06)*l,side*w*(.11 if tail else .39 if g==1 else .24),h*.56,l*(.24 if g==1 else .48),w*.34,h*.55,R(-22,22))
    elif cat=="crane":
        draw(r,"Ash",l*(.29 if g==1 else -.09),.11*w,h*.51,l*(.25 if g==1 else .59),w*.98,h*.56,R(-16,16))
    elif cat=="vessel":
        draw(r,"Wear" if g==1 else "Ash",l*.11,side*w*.14,z2*.55,l*(.34 if g==1 else .59),w*.54,z2*.49)
    elif cat=="tower":draw(r,"Ash",l*.21,w*.1,z2,l*.51,w*.65,h*.18)

def build(prefix,name):
    if not level.load_level("/Game/TexelStudioV5/Maps/"+name):raise RuntimeError(name)
    mesh=asset(out/(prefix+"_Finish.fbx"))
    for j,slot in enumerate(mesh.static_materials):
        mesh.set_material(j,mats[str(slot.material_slot_name)])
    ed.save_loaded_asset(mesh,False)
    for a in actors.get_all_level_actors():
        if a.actor_has_tag("Paving"):
            actors.destroy_actor(a)
        elif isinstance(a,u.StaticMeshActor):
            c=a.static_mesh_component
            key=fleet.get(a.get_actor_label(),{}).get("asset")
            for j in range(c.get_num_materials()):
                mat=c.get_material(j)
                if mat and mat.get_name()=="M_Water":c.set_material(j,water)
                if key in windows and mat and mat.get_name()=="MI_Slot%02d"%windows[key]:
                    c.set_material(j,glass)
            if a.actor_has_tag("runway"):c.set_material(0,strip)
        elif isinstance(a,u.DirectionalLight):
            a.light_component.set_editor_property("intensity",3.45)
            a.light_component.set_editor_property("light_source_angle",1.45)
        elif isinstance(a,u.ExponentialHeightFog):
            a.component.set_editor_property("fog_density",.012)
    a=actors.spawn_actor_from_object(mesh,u.Vector(0,0,0))
    a.set_actor_location(u.Vector(0,0,0),False,False)
    a.set_actor_enable_collision(False)
    a.set_actor_label(prefix+"_Surfaces")
    a.set_folder_path("Surface")
    for r in catalog:
        if r["scene"]==name:detail(r)
    eye,goal=((-451,-337,71),(-335,-230,4)) if prefix=="TXA" else ((154,155,54),(68,77,2))
    start,end=(u.Vector(*v)*100 for v in [eye,goal])
    editor.set_level_viewport_camera_info(start,u.MathLibrary.find_look_at_rotation(start,end))
    if not u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),root+"/Maps/"+name):
        raise RuntimeError(name)
    u.log("FIELD_SAVED "+name)

tex=hi.tile
windows={"airstair-truck":1,"ambulance":1,"business-jet":24,"city-taxi":14,
         "classic-coupe":17,"control-tower":9,"family-minivan":14,"fire-engine":1,
         "hatchback":9,"kei-van":12,"light-aircraft":11,"light-helicopter":6,
         "mobile-crane":1,"rigid-inflatable-boat":2,"sailing-yacht":2,"utility-helicopter":6}
glass=hi.material("SmokedGlass",tint=(.017,.033,.045),rough=.17,metal=.44)
mats={"Yard":hi.material("Yard",tex+"ConcreteFloor_BC",tex+"ConcreteFloor_N",vertex=True,rough=.77,world_scale=660),
      "Stripe":hi.material("Stripe",tex+"Plaster_BC",vertex=True,rough=.76,world_scale=360),
      "Metal":hi.material("Metal",vertex=True,rough=.29,metal=.34)}
water=hi.material("Tide",normal_map="/Engine/Functions/Engine_MaterialFunctions02/ExampleContent/Textures/water_n",
                  tint=(.009,.038,.036),rough=.29,metal=.37,world_scale=1910)
strip=hi.material("Runway",tex+"ConcreteFloor_BC",tex+"Asphalt_N",vertex=True,rough=.81,world_scale=710)
decals={k:stain(k) for k in ("Ash","Rubber","Wear")}
build("TXH","Oudeschild2kmCivil")
build("TXA","TexelAirfield2kmCivil")
