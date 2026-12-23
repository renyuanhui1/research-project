"""Re-pose the civilian source assemblies for the survey maps. Run in Blender."""
import json, sys, math
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix

out=Path(sys.argv[-1])
out.mkdir(exist_ok=True,parents=True)
src=out.parent/"texel-studio-v5-20261215"/"raw"
catalog=json.loads((out.parent/"texel-coast"/"texel_coast90.json").read_text())
jobs={}
swaps={11:"utility-helicopter",14:"utility-helicopter",21:"light-aircraft",
       16:"business-jet",25:"business-jet",23:"business-jet"}
for row in catalog["targets"]:
    cat=row["category"]
    i=int(row["target_id"][-3:])
    if cat=="aircraft" and i in swaps:row["variant"]=swaps[i]
    if cat=="crane" or (cat=="aircraft" and (i in swaps or row["severity"]!="D0")) or (
        cat=="vehicle" and row["severity"]!="D0") or (cat=="vessel" and i in (4,9,11)):
        jobs.setdefault(row["variant"],[]).append(row)

def turn(p,a,b,angle,center):
    c,s=np.cos(angle),np.sin(angle)
    u,v=p[:,a]-center[0],p[:,b]-center[1]
    p[:,a]=center[0]+c*u-s*v
    p[:,b]=center[1]+s*u+c*v

def pose(p,name):
    x,y,z=p.T
    if cat=="crane":
        if "superstructure" in name or any(k in name for k in ("boom","operator","hoist","hook","ram_")):
            turn(p,0,1,math.radians([0,-11,16][(i-1)//3]),(-l*.206,0))
        if not g:return
        if any(k in name for k in ("boom","hoist","hook")):
            anchor=l*(.22 if g==1 else .035)
            ix=x>anchor
            tip=p[ix].copy()
            turn(tip,0,1,side*math.radians(26 if g==1 else 43),(anchor,np.median(y)))
            turn(tip,0,2,math.radians(-18 if g==1 else -28),(anchor,3.2))
            p[ix]=tip
        if i in (6,9):
            z-=np.maximum(0,z-1.85)*(.61 if i==6 else .39)
        return
    if not g:return
    if cat=="aircraft":
        if "helicopter" in key:
            if "main_rotor_blades" in name:
                reach=side*y
                flex=np.maximum(0,reach-w*(.24 if g==1 else .115))
                z-=flex*(.68 if g==1 else .85)
                y-=side*flex*(.42 if g==1 else .89)
                x+=flex*(.39 if g==1 else .52)
            if g==2:
                amt=np.maximum((-x/l-.18)*3,0)
                y+=side*amt*l*.21
                z-=amt*h*.25
                z-=np.maximum(z-h*.42,0)*.38
            return
        if i in (16,19,21,24):
            # Fold the empennage with the aft end of the fuselage.
            a=-l*(.32 if g==1 else .23)
            ix=x<a
            aft=p[ix].copy()
            turn(aft,0,1,side*math.radians(37 if g==1 else 71),(a,0))
            p[ix]=aft
        else:
            # Rotate outer panels as rigid sections. Preserve wing thickness and UVs.
            a=side*w*(.308 if g==1 else .168)
            ix=side*(y-a)>0
            tip=p[ix].copy()
            turn(tip,1,2,side*math.radians(56 if g==1 else 119),(a,h*(.31 if key=="business-jet" else .68)))
            p[ix]=tip
        if g==2:
            compression=np.exp(-((x/l-(.24 if i%2 else -.06))/.24)**2)
            z-=np.maximum(z-.25*h,0)*compression*.65
        return
    if cat=="vehicle":
        if name.startswith(("wheel","caliper")):return
        if g==1:
            end=1 if i%3 else -1
            t=np.clip((end*x/l-.22)/.28,0,1)
            upper=np.clip((z/h-.18)*4,0,1)
            x-=end*t*upper*l*(.095+.045*side*y/w)
            z+=t*upper*(.27+.14*side*y/w+.095*np.sin(9*y))
            if "bonnet" in name:z+=t*.34
            if "glass" in name and "windshield" in name:
                z-=.16*np.exp(-((y/w-.12)/.24)**2)
        else:
            roof=np.clip((z/h-.4)/.6,0,1)
            dent=np.exp(-((x/l-(.13 if i%2 else -.08))/.29)**2)
            z-=h*roof*(.24+dent*.28+.043*np.sin(x*8+y*3))
            y+=side*roof*w*(.067+dent*.08)
        return
    if cat=="vessel":
        dent=np.exp(-((x/l-.1)/.17)**2)*np.clip(.33+side*y/w,0,1)*np.clip((z/h-.14)*4,0,1)
        y-=side*dent*w*.53
        z-=dent*h*.39

for key,rows in jobs.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src/key/"model.gltf"))
    objs=[o for o in bpy.context.scene.objects if o.type=="MESH"]
    matrices=[o.matrix_world.copy() for o in objs]
    bpy.ops.object.select_all(action="DESELECT")
    arrays=[]
    for o,mat in zip(objs,matrices):
        o.parent=None
        o.data=o.data.copy()
        o.data.transform(mat)
        o.matrix_world=Matrix.Identity(4)
        o.select_set(True)
        pts=np.empty(len(o.data.vertices)*3,dtype=np.float32)
        o.data.vertices.foreach_get("co",pts)
        arrays.append(pts.reshape((-1,3)))
    b=np.concatenate(arrays)
    center=(b.max(0)+b.min(0))/2
    center[2]=b[:,2].min()
    l,w,h=np.ptp(b,axis=0)[[1,0,2]]
    nose=next((a[:,1].mean()-center[1] for a,o in zip(arrays,objs)
               if any(k in o.name for k in ("gear_nose","wheel_FL","propeller_mesh","wheel_1L"))),1)
    for a in arrays:
        a-=center
        a[:,:2]=np.stack((a[:,1],-a[:,0]),axis=1)*(-1 if nose<0 else 1)
    for row in rows:
        i=int(row["target_id"][-3:])
        g=int(row["severity"][1])
        side=1 if (i//2)%2 else -1
        cat=row["category"]
        parts=[]
        for o,pts in zip(objs,arrays):
            p=pts.copy()
            pose(p,o.name)
            if (cat=="crane" and i==3) or (cat=="vehicle" and i in (5,7)):
                turn(p,1,2,math.radians(91 if i!=7 else -88),(0,0))
            parts.append(p)
        allpts=np.concatenate(parts)
        base=allpts[:,2].min()
        if cat=="vessel":base={4:.18,9:.54,11:.47}[i]
        for o,p in zip(objs,parts):
            p[:,2]-=base
            if cat=="aircraft":p*=.93+.017*(i%5)
            o.data.vertices.foreach_set("co",p.flatten())
            o.data.update()
        row["model"]="Survey_"+row["target_id"]+"_"+row["severity"]
        bpy.ops.export_scene.fbx(filepath=str(out/(row["model"]+".fbx")),use_selection=True,
            object_types={"MESH"},axis_forward="-Y",axis_up="Z",mesh_smooth_type="FACE",
            add_leaf_bones=False,bake_anim=False,path_mode="STRIP")
    print("SURVEY",key,len(rows),flush=True)
catalog["map_root"]="/Game/TexelSurvey/Maps"
(out/"texel_survey90.json").write_text(json.dumps(catalog,indent=2))
