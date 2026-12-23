"""Build the Coast levels from Field, leaving previous levels and source materials intact."""
from pathlib import Path
import sys,json
import unreal as u

out=Path(__file__).parent
sys.path.insert(0,str(out))
import harbor_import as hi
import texel_coast_repair
ed,tools,lib=hi.ED,hi.tools,hi.lib
root="/Game/TexelCoast"
hi.ROOT=root
level=u.get_editor_subsystem(u.LevelEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
items=json.loads((out/"layout.json").read_text())
manifest=json.loads((out/"texel_field90.json").read_text())
manifest["map_root"]=root+"/Maps"
records={r["target_id"]:r for r in manifest["targets"]}

def terrain():
    folder=root+"/Materials"
    if ed.does_asset_exist(folder+"/M_Ground"):return ed.load_asset(folder+"/M_Ground")
    mat=tools.create_asset("M_Ground",folder,u.Material,u.MaterialFactoryNew())
    def expr(cls,x,y):return lib.create_material_expression(mat,cls,x,y)
    def link(a,b,key,channel=""):
        if not lib.connect_material_expressions(a,channel,b,key):raise RuntimeError(key)
    base=expr(u.MaterialExpressionTextureSampleParameter2D,-760,-380)
    base.set_editor_property("parameter_name","Ortho")
    base.set_editor_property("texture",ed.load_asset("/Game/Texel/Oudeschild2km/Textures/T_Oudeschild2km_0_0"))
    pos=expr(u.MaterialExpressionWorldPosition,-1400,120)
    xy=expr(u.MaterialExpressionComponentMask,-1180,120)
    for key in "rgba":xy.set_editor_property(key,key in "rg")
    link(pos,xy,"")
    uv=expr(u.MaterialExpressionMultiply,-970,120)
    uv.set_editor_property("const_b",1/530)
    link(xy,uv,"A")
    grain=expr(u.MaterialExpressionTextureSample,-740,120)
    grain.set_editor_property("texture",ed.load_asset(hi.tile+"ConcreteFloor_BC"))
    link(uv,grain,"")
    # Keep the geographic image in UV0, modulate at ground scale to retain detail on approach.
    detail=expr(u.MaterialExpressionMultiply,-460,100)
    detail.set_editor_property("const_b",1.25)
    link(grain,detail,"A")
    offset=expr(u.MaterialExpressionAdd,-270,100)
    offset.set_editor_property("const_b",.31)
    link(detail,offset,"A")
    product=expr(u.MaterialExpressionMultiply,-85,-275)
    link(base,product,"A")
    link(offset,product,"B")
    lib.connect_material_property(product,"",u.MaterialProperty.MP_BASE_COLOR)
    rough=expr(u.MaterialExpressionConstant,-90,265)
    rough.set_editor_property("r",.92)
    lib.connect_material_property(rough,"",u.MaterialProperty.MP_ROUGHNESS)
    mat.set_editor_property("two_sided",True)
    lib.recompile_material(mat)
    ed.save_loaded_asset(mat,False)
    return mat

def ground_material(scene,tex):
    folder=root+"/Materials"
    if ed.does_asset_exist(folder+"/MI_"+tex):return ed.load_asset(folder+"/MI_"+tex)
    inst=tools.create_asset("MI_"+tex,folder,u.MaterialInstanceConstant,u.MaterialInstanceConstantFactoryNew())
    lib.set_material_instance_parent(inst,base)
    lib.set_material_instance_texture_parameter_value(inst,"Ortho",ed.load_asset("/Game/Texel/"+scene+"/Textures/"+tex))
    ed.save_loaded_asset(inst,False)
    return inst

def repave(component,prefix):
    file=out/(prefix+"_Finish.fbx")
    dest=root+("/ServiceApron" if prefix=="TXA" else "/Surface")
    if not ed.does_asset_exist(dest+"/"+file.stem):
        opt=u.FbxImportUI()
        for k in ("automated_import_should_detect_type","import_textures","import_materials","import_as_skeletal"):
            opt.set_editor_property(k,False)
        opt.set_editor_property("mesh_type_to_import",u.FBXImportType.FBXIT_STATIC_MESH)
        data=opt.static_mesh_import_data
        data.set_editor_property("combine_meshes",True)
        data.set_editor_property("vertex_color_import_option",u.VertexColorImportOption.REPLACE)
        for k in ("auto_generate_collision","generate_lightmap_u_vs"):data.set_editor_property(k,False)
        job=u.AssetImportTask()
        for k,v in dict(filename=str(file),destination_path=dest,automated=True,save=True,options=opt).items():
            job.set_editor_property(k,v)
        tools.import_asset_tasks([job])
    new=ed.load_asset(dest+"/"+file.stem)
    for i,slot in enumerate(new.static_materials):
        new.set_material(i,ed.load_asset("/Game/TexelField/Materials/M_"+str(slot.material_slot_name)))
    ed.save_loaded_asset(new,False)
    component.set_static_mesh(new)

def mesh(key):
    k=key.replace("-","_")
    return ed.load_asset(root+"/Art/"+k+"/"+k)

def glaze(c,k):
    slot={"narrowbody-airliner":24,"baggage-tractor":2,"pushback-tug":1}.get(k)
    if slot is not None:
        for j in range(c.get_num_materials()):
            if c.get_material(j).get_name()=="MI_Slot%02d"%slot:c.set_material(j,glass)

def paint(c,k,n):
    tint=[None,(.28,.49,.66),(.61,.29,.15),(.23,.41,.37),(.65,.64,.59)][n%5]
    if not tint:return
    src=c.get_material(0)
    dest=root+"/Materials/Cargo_"+k.replace("-","_")+"_"+str(n%5)
    if not ed.does_asset_exist(dest):
        inst=ed.duplicate_asset(src.get_path_name().split(".")[0],dest)
        lib.set_material_instance_vector_parameter_value(inst,"Tint",u.LinearColor(*tint,1))
        ed.save_loaded_asset(inst,False)
    c.set_material(0,ed.load_asset(dest))

base=terrain()
glass=ed.load_asset("/Game/TexelField/Materials/M_SmokedGlass")
swaps={"TXA_Aircraft_001":("narrowbody-airliner",0),
       "TXH_Vessel_001":("personal-watercraft",-.41),
       "TXH_Vessel_010":("flat-bottom-boat",-.17)}

for scene in ("TexelAirfield2km","Oudeschild2km"):
    name=scene+"Civil"
    if not level.load_level("/Game/TexelField/Maps/"+name):raise RuntimeError(name)
    for a in actors.get_all_level_actors():
        key=a.get_actor_label()
        if key in ("TXA_Surfaces","TXH_Surfaces"):
            repave(a.static_mesh_component,key[:3])
            u.log("COAST pavement "+key)
        if a.actor_has_tag("Ground"):
            c=a.static_mesh_component
            c.set_material(0,ground_material(scene,key.replace("Land_","T_")))
        if key in swaps:
            k,z=swaps[key]
            c=a.static_mesh_component
            c.set_editor_property("override_materials",[])
            c.set_static_mesh(mesh(k))
            glaze(c,k)
            if z:
                p=a.get_actor_location()
                p.z=z*100
                a.set_actor_location(p,False,False)
            records[key].update(model=c.static_mesh.get_name(),variant=k)
        if key in records:records[key]["ue_actor_name"]=a.get_name()
    for i,(place,k,x,y,z,yaw,scale,kind) in enumerate(items):
        if place!=scene:continue
        p=u.Vector(x*100,y*100,z*100)
        a=actors.spawn_actor_from_object(mesh(k),p,u.Rotator(yaw=yaw))
        a.set_actor_location(p,False,False)
        a.set_actor_scale3d(u.Vector(scale,scale,scale))
        a.set_folder_path("Coast/"+kind)
        a.set_actor_label(k+"_"+str(i))
        c=a.static_mesh_component
        if kind=="Green":
            c.set_editor_property("ld_max_draw_distance",77000 if k.endswith("tree") else 42000)
        if "container" in k:paint(c,k,i)
        glaze(c,k)
    texel_coast_repair.apply(name,records)
    if not u.EditorLoadingAndSavingUtils.save_map(editor.get_editor_world(),root+"/Maps/"+name):raise RuntimeError(name)
    u.log("COAST saved "+name)
(out/"texel_coast90.json").write_text(json.dumps(manifest,indent=2))
