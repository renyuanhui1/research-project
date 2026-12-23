"""Import two-sided facade materials and complex door and window collision."""
from pathlib import Path
import sys,json
import unreal as u
out=Path(__file__).parent
sys.path.insert(0,str(out))
import harbor_import as hi
hi.ROOT=root="/Game/TexelStudioV5"
ed=hi.ED

def task(file,folder):
    job=u.AssetImportTask()
    for k,v in dict(filename=str(file),destination_path=root+"/"+folder,automated=True,save=True).items():
        job.set_editor_property(k,v)
    return job

mats={"Frame":hi.material("Frame",vertex=True,rough=.49,metal=.22)}
for key in ["Clad","Roof","Brick","Concrete"]:
    paths=[]
    for suffix in ["_D","_N"]:
        name=key+suffix
        path=root+"/Textures/"+name
        if not ed.does_asset_exist(path):
            hi.tools.import_asset_tasks([task(out/"Surfaces"/(name+".png"),"Textures")])
        tex=ed.load_asset(path)
        if suffix=="_N":
            tex.set_editor_property("compression_settings",u.TextureCompressionSettings.TC_NORMALMAP)
            tex.set_editor_property("srgb",False)
            ed.save_loaded_asset(tex,False)
        paths.append(path)
    metal=key in ("Roof","Clad")
    mats[key]=hi.material(key,*paths,vertex=True,rough=.55 if metal else .89,metal=.19 if metal else 0)

rows=json.loads((out/"shells.json").read_text())
for i in range(0,len(rows),10):
    pending=[]
    for r in rows[i:i+10]:
        if ed.does_asset_exist(root+"/Shells/"+r["model"]):continue
        job=task(out/"Shells"/(r["model"]+".fbx"),"Shells")
        opt=u.FbxImportUI()
        for k in ("automated_import_should_detect_type","import_textures","import_materials","import_as_skeletal"):
            opt.set_editor_property(k,False)
        opt.set_editor_property("mesh_type_to_import",u.FBXImportType.FBXIT_STATIC_MESH)
        data=opt.static_mesh_import_data
        data.set_editor_property("combine_meshes",True)
        data.set_editor_property("vertex_color_import_option",u.VertexColorImportOption.REPLACE)
        for k in ("auto_generate_collision","generate_lightmap_u_vs"):
            data.set_editor_property(k,False)
        job.set_editor_property("options",opt)
        pending.append(job)
    if pending:hi.tools.import_asset_tasks(pending)
    for r in rows[i:i+10]:
        mesh=ed.load_asset(root+"/Shells/"+r["model"])
        assert mesh,r["model"]
        for j,slot in enumerate(mesh.static_materials):
            name=str(slot.material_slot_name)
            assert name in r["slots"],(r["model"],name)
            mesh.set_material(j,mats[name])
        mesh.get_editor_property("body_setup").set_editor_property("collision_trace_flag",u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        assert ed.save_loaded_asset(mesh,False)
    u.log("STUDIO_OK facades "+str(i+len(rows[i:i+10])))

