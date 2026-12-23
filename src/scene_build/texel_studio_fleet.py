"""Normalize additional CC0 civilian models, preserving authored UVs and split normals."""
import bpy, sys, json, math, shutil
from pathlib import Path
from mathutils import Matrix, Vector
import numpy as np
from collections import defaultdict

out, old = map(Path,sys.argv[-2:])
rows=json.loads((old/"catalog.json").read_text())
jobs=defaultdict(list)
for r in rows:
    cat,i,g=r["category"],r["index"],int(r["severity"][1])
    if cat=="aircraft":
        key=["light-aircraft","business-jet","light-helicopter","utility-helicopter","business-jet",
             "light-aircraft","utility-helicopter","light-helicopter","business-jet","light-aircraft"][i%10]
    elif cat=="vessel":
        key=["rigid-inflatable-boat","sailing-yacht","canal-narrowboat","rowboat",
             "sailing-yacht","canal-narrowboat","rigid-inflatable-boat","sailing-yacht",
             "rigid-inflatable-boat","rowboat","canal-narrowboat","sailing-yacht"][i-1]
    elif cat=="vehicle":
        key=["hatchback","classic-coupe","family-minivan","ambulance","city-taxi","kei-van",
             "fire-engine","classic-coupe","hatchback","city-taxi","family-minivan","kei-van"][i-1]
    elif cat=="crane":key="mobile-crane"
    elif cat=="tower":key="control-tower"
    else:continue
    jobs[key].append(r)
for zone,prefix,count in [("TexelAirfield2kmCivil","TXA",13),("Oudeschild2kmCivil","TXH",12)]:
    for i in range(count):
        key=(["airstair-truck","kei-van","city-taxi","hatchback","ambulance","classic-coupe"] if prefix=="TXA"
             else ["hatchback","family-minivan","city-taxi","kei-van","classic-coupe"])[i% (6 if prefix=="TXA" else 5)]
        jobs[key].append(dict(scene=zone,target_id=f"{prefix}_Service_{i:02}",category="service",severity="D0",index=i))

def apply_damage(v,part,cat,idx,g,key,dim):
    if not g:return
    x,y,z=v.T
    l,w,h=dim
    side=1 if (idx//2)%2 else -1
    if cat=="aircraft":
        if "helicopter" in key:
            if "main_rotor" in part:
                amt=np.maximum(side*y/(w*.5)-(.55 if g==1 else .27),0)
                z-=amt*(h*.75 if g==1 else h*1.14)
                y-=side*amt*w*.32
            if g==2:
                amt=np.clip((-x/l-.18)*3.45,0,1)
                z-=amt*h*.27
                y+=side*amt*l*.17
                z[z>h*.43]=h*.43+(z[z>h*.43]-h*.43)*.52
            return
        if g==1 and idx%4==0:
            if "stabilizer" in part or "elevator" in part:
                amt=np.maximum(side*y-w*.071,0)
                y-=side*amt*.81
                z+=amt*.8
        else:
            fraction=.68+(idx%4)*.027 if g==1 else .25+.028*(idx%5)
            amt=np.maximum(side*y-fraction*w*.5,0)
            z+=amt*(.76 if g==1 else .55)
            y-=side*amt*(.94 if g==1 else 1.36)
            x+=amt*(.16+.07*(idx%5))
        if g==2:
            z-=np.maximum(z-h*.39,0)*np.exp(-((x/l+.02)/.27)**2)*.74
    elif cat=="vehicle":
        if g==1:
            end=1 if idx%3 else -1
            p=np.maximum(end*x/l-.30,0)*5
            z+=np.clip((z/h-.35)*4,0,1)*p*(.28+.19*side*y/w+.12*np.cos(y*7))
        else:
            p=np.clip((z/h-.49)*2.3,0,1)
            z-=h*p*(.38+.035*np.sin(7*x)+.02*np.cos(9*y))
            y+=p*side*w*.105
    elif cat=="vessel":
        if "yacht" in key:
            amt=np.maximum(z-h*(.64 if g==1 else .29),0)
            y+=amt*side*(.63 if g==1 else .94)
            z-=amt*(.29 if g==1 else .91)
        else:
            a=np.exp(-((x/l-(idx%3-1)*.22)/(.13 if g==1 else .31))**2)
            d=np.clip(side*y/w+.21,0,1)*np.clip((z/h-.21)*5,0,1)*a
            y-=side*d*w*(.39 if g==1 else .57)
            z-=d*h*(.22 if g==1 else .52)
            if g==2: z-=np.maximum(z-.39*h,0)*.59
    elif cat=="crane":
        if "boom" in part or "hook" in part or "hoist" in part:
            p=np.maximum(x-l*.13,0)
            y+=side*p*(.32+.02*idx)
            z-=p*.26
        if g==2:z-=np.maximum(z-h*.59,0)*.48
    elif cat=="tower":
        a=np.clip((z/h-.935)*16,0,1)*np.clip(x/(l*.36),0,1)
        z-=a*1.96
        x+=a*.58


def export(obj,dest):
    obj.name=dest.stem
    bpy.ops.export_scene.fbx(filepath=str(dest),use_selection=True,axis_forward="-Y",axis_up="Z",
         mesh_smooth_type="FACE",object_types={"MESH"},bake_anim=False,add_leaf_bones=False,path_mode="STRIP")

def bounds(arr):
    return [[float(minimum),float(maximum)] for minimum,maximum in zip(arr.min(0),arr.max(0))]

result=[]
for key,uses in jobs.items():
    src=out/"raw"/key
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src/"model.gltf"))
    objs=[o for o in bpy.context.scene.objects if o.type=="MESH"]
    transforms=[o.matrix_world.copy() for o in objs]
    bpy.ops.object.select_all(action="DESELECT")
    for i,(o,mat) in enumerate(zip(objs,transforms)):
        o.parent=None
        o.data=o.data.copy()
        o.data.transform(mat)
        o.matrix_world=Matrix.Identity(4)
        group=o.vertex_groups.new(name=f"Part_{i}")
        group.add(list(range(len(o.data.vertices))),1,"REPLACE")
        o.data.name=o.name
        o.select_set(True)
    names=[o.name for o in objs]
    bpy.context.view_layer.objects.active=objs[0]
    bpy.ops.object.join()
    obj=bpy.context.view_layer.objects.active
    m=obj.data
    b=np.empty(len(m.vertices)*3,dtype=np.float32)
    m.vertices.foreach_get("co",b)
    b=b.reshape(-1,3)
    b[:,:2]-=(b.min(0)[:2]+b.max(0)[:2])*.5
    b[:,2]-=b[:,2].min()
    if key!="control-tower":
        # longitudinal axis of the glTF models is Blender Y
        b[:,:2]=np.stack((b[:,1],-b[:,0]),axis=1)
    groups=np.array([v.groups[0].group for v in m.vertices])
    sections=[(names[int(v.name.split("_")[-1])],np.where(groups==v.index)[0]) for v in obj.vertex_groups if v.name.startswith("Part_")]
    # Orient according to authored wheels or nose; never mirror the normals.
    front=next((b[ids,0].mean() for part,ids in sections if any(k in part for k in ("gear_nose","wheel_FL","propeller_mesh","wheel_1L")) and len(ids)),1)
    if front<0 and not ("boat" in key or "yacht" in key):b[:,:2]*=-1
    sizes=np.ptp(b,axis=0)
    m.vertices.foreach_set("co",b.flatten())
    m.update()
    obj.vertex_groups.clear()
    export(obj,src/("Base_"+key.replace("-","_")+".fbx"))
    for row in uses:
        g=int(row["severity"][1])
        i=row["index"]
        cat=row["category"]
        arr=b.copy()
        for part,ids in sections:
            p=arr[ids].copy()
            apply_damage(p,part,cat,i,g,key,sizes)
            arr[ids]=p
        if g==2 and cat in ("vehicle","crane","vessel"):
            angle=(78 if cat=="vessel" else 89) if i%3 or cat=="crane" else 21
            arr=arr@np.asarray(Matrix.Rotation(math.radians(angle if i%2 else -angle),3,"X"),dtype=np.float32).T
            arr[:,1]-=(arr[:,1].min()+arr[:,1].max())*.5
        arr[:,2]-=arr[:,2].min()
        if cat=="vessel":
            water={"sailing-yacht":2.05,"canal-narrowboat":.47,"rowboat":.18,"rigid-inflatable-boat":.54}[key]
            arr[:,2]-=water if g<2 else min(np.ptp(arr[:,2])*.41,water+1)
        if cat=="tower":arr*=.69
        if cat=="service" and sizes[0]>6:arr*=.86
        if cat=="aircraft":
            arr*=.93+.017*(i%5)
        if g:
            assert np.max(np.abs(arr-b))>.01,(key,i)
        m.vertices.foreach_set("co",arr.flatten())
        m.update()
        model="SM_"+row["target_id"]+"_"+row["severity"]
        export(obj,src/(model+".fbx"))
        result.append(dict(target_id=row["target_id"],scene=row["scene"],category=cat,severity=row["severity"],
                           asset=key,model=model,bounds=bounds(arr),faces=len(m.polygons)))
    print("STUDIO",key,len(uses),flush=True)
(out/"fleet.json").write_text(json.dumps(result,indent=2))
