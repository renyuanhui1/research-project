"""Rebuild actual wall openings and trusses, preserving CityJSON roof triangles."""
from pathlib import Path
import sys,json,random,math
from math import cos,sin,pi
from collections import defaultdict
import bpy
from mathutils import Vector as V, geometry

out,old=map(Path,sys.argv[-2:])
src=Path(r"D:/Program Files/Epic Games/Project_5.2/project_520/SourceArt/Texel2km")
folder=out/"Shells"
folder.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
materials={s:bpy.data.materials.new(s) for s in ("Frame","Brick","Roof","Concrete","Clad")}
cream=(.68,.63,.54)
zinc=(.35,.395,.42)
iron=(.037,.054,.062)
wood=(.31,.155,.068)
earth=(.195,.18,.164)
palette=[(.38,.13,.061),(.48,.33,.19),(.14,.24,.285),(.59,.54,.44),(.18,.29,.22)]
up=V((0,0,1))
records=[]
collection=json.loads((old/"catalog.json").read_text())
context=json.loads((old/"context.json").read_text())
def reset():
    global verts,faces,tags,tints
    verts,faces,tags,tints=[],[],[],[]

def face(vs,color,tag="Frame"):
    v=[V(p) for p in vs]
    if len(v)<3 or geometry.normal(v).length<.1:return
    faces.append(tuple(range(len(verts),len(verts)+len(v))))
    verts.extend(v)
    tags.append(tag)
    tints.append(color)

def beam(a,b,w,h,color,tag="Frame"):
    a,b=V(a),V(b)
    d=(b-a).normalized()
    if d.length<.1:return
    u=up.cross(d)
    if u.length<.001:u=V((1,0,0))
    u.normalize()
    v=d.cross(u)
    section=[u*i*w*.5+v*j*h*.5 for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    face([a+p for p in reversed(section)],color,tag)
    face([b+p for p in section],color,tag)
    for i,p in enumerate(section):
        q=section[i-1]
        face([a+q,a+p,b+p,b+q],color,tag)

def export(label,extra):
    m=bpy.data.meshes.new(label)
    m.from_pydata([(v.x,-v.y,v.z) for v in verts],[],[f[::-1] for f in faces])
    keys=list(dict.fromkeys(tags))
    for k in keys:m.materials.append(materials[k])
    m.polygons.foreach_set("material_index",[keys.index(k) for k in tags])
    m.update()
    m.uv_layers.new()
    color=m.color_attributes.new(name="Paint",type="BYTE_COLOR",domain="CORNER")
    uv=m.uv_layers.active
    for p in m.polygons:
        for i in p.loop_indices:
            x,y,z=verts[m.loops[i].vertex_index]
            uv.data[i].uv=(x*.5,y*.5) if abs(p.normal.z)>.55 else ((y if abs(p.normal.x)>.72 else x)*.5,z*.5)
            color.data[i].color=(*tints[p.index],1)
    o=bpy.data.objects.new(label,m)
    bpy.context.collection.objects.link(o)
    o.select_set(True)
    bpy.context.view_layer.objects.active=o
    bpy.ops.export_scene.fbx(filepath=str(folder/(label+".fbx")),use_selection=True,
           axis_forward="-Y",axis_up="Z",mesh_smooth_type="FACE",add_leaf_bones=False,colors_type="LINEAR")
    o.select_set(False)
    records.append(dict(model=label,slots=keys,bounds=[[min(a),max(a)] for a in zip(*verts)],**extra))
    bpy.data.objects.remove(o,do_unlink=True)
    bpy.data.meshes.remove(m)

def facade(a,b,z,height,col,tag,door=0,detailed=False,damaged=False):
    # Nothing spans a door/window: make only pier, sill, jamb, lintel and wall return faces.
    a,b=V((a[0],a[1],z)),V((b[0],b[1],z))
    L=(b-a).length
    d=(b-a).normalized()
    n=d.cross(up)
    def at(u,v,q=0):return a+u*d+up*v+n*q
    def wall(x1,x2,z1,z2):
        if x2-x1<.006 or z2-z1<.006:return
        face([at(x1,z1),at(x2,z1),at(x2,z2),at(x1,z2)],col,tag)
        if detailed:
            face([at(x1,z1,-.17),at(x1,z2,-.17),at(x2,z2,-.17),at(x2,z1,-.17)],earth,"Concrete")
    def reveal(x1,x2,lo,hi,opening):
        wall(x1,x2,-.75,lo)
        wall(x1,x2,hi,height)
        for x in (x1,x2):
            face([at(x,lo,.04),at(x,hi,.04),at(x,hi,-.19),at(x,lo,-.19)],iron)
            beam(at(x,lo,.016),at(x,hi,.016),.087,.087,cream if not opening else iron)
        for z0 in ([hi] if opening else [hi,lo]):
            beam(at(x1-.1,z0),at(x2+.1,z0),.34,.115,zinc)
        if not opening and x2-x1>1:
            mid=(x1+x2)/2
            face([at(mid-.025,lo),at(mid+.025,lo),at(mid+.025,hi),at(mid-.025,hi)],iron)
            if detailed:
                beam(at(x1,hi-.55),at(x2,hi-.55),.08,.066,iron)
        if opening and detailed:
            for j in range(5):
                beam(at(x1,hi+.08*j,.15),at(x2,hi+.08*j,.15),.16,.075,zinc)
            for x in (x1-.16,x2+.16):
                beam(at(x,.02,.35),at(x,1.2,.35),.13,.13,(.88,.41,.036))
                beam(at(x,.62,.35),at(x,.83,.35),.14,.14,iron)
    if door:
        w=min(door,L*.84)
        hi=min(height-.44,5.28 if detailed else 2.68)
        wall(0,(L-w)/2,-.75,height)
        wall((L+w)/2,L,-.75,height)
        reveal((L-w)/2,(L+w)/2,-.45,hi,True)
    else:
        bays=max(1,int(L/(3.2 if detailed else 4.1)))
        for i in range(bays):
            x1,x2=L*i/bays,L*(i+1)/bays
            w=(x2-x1)*.21
            wall(x1,x1+w,-.75,height)
            wall(x2-w,x2,-.75,height)
            lo=min(height*.45,1.11 if not detailed else 1.65)
            top=min(height-.42,lo+1.38)
            if top<=lo or L<2.6:wall(x1+w,x2-w,-.75,height)
            else:reveal(x1+w,x2-w,lo,top,False)
            if detailed:
                beam(at(x1,.02,-.21),at(x1,height,-.21),.21,.21,iron)
                beam(at(x1,.08,.06),at(x2,.08,.06),.17,.16,earth,"Concrete")
    beam(at(0,height-.04,.06),at(L,height-.04,.06),.19,.16,iron)
    if detailed:
        for x in (.2,L-.2):beam(at(x,0,.16),at(x,height,.16),.104,.104,zinc)
        if tag=="Clad":
            for j in range(1,int(L/.51)):
                x=j*.51
                if door and abs(x-L*.5)<min(door,L*.84)*.5+.12:continue
                beam(at(x,height*.72,.033),at(x,height-.06,.033),.044,.044,silver)

silver=zinc
def facility(r):
    reset()
    rand=random.Random(r["target_id"])
    idx=r["index"]
    g=int(r["severity"][1])
    hangar=r["category"]=="hangar"
    style=(idx+idx//3)%3 if hangar else (idx+idx//4)%3
    x,y=r["length"]*.5,r["width"]*.5
    h=(6.8 if hangar else 5.18)+.38*(idx%4)
    metal=hangar or style==1
    color=palette[idx%5]
    roof=[(.13,.17,.19),(.19,.235,.25),(.37,.136,.064)][style]
    for s in (-1,1):
        facade((s*x,-s*y),(s*x,s*y),0,h,color,"Clad" if metal else "Brick",
               (1.55 if hangar else 1.02)*y if s>0 or style==1 else 2.48,True)
        facade((s*x,s*y),(-s*x,s*y),0,h,color,"Clad" if metal else "Brick",0,True)
    face([(-x,-y,.125),(-x,y,.125),(x,y,.125),(x,-y,.125)],(.25,.245,.23),"Concrete")
    for s in (-1,1):
        beam((-x,s*y*.74,.134),(x,s*y*.74,.134),.095,.011,(.83,.48,.035))
        if style==1:
            beam((-x+.5,s*y*.87,h*.6),(x-.5,s*y*.87,h*.6),1.66,.22,iron)
        for i in range(1,6):
            u=-x+2*x*i/6
            beam((u,0,h+.1),(u,s*(y-.15),h-.32),.18,.21,iron)
            beam((u,s*y*.55,h-.3),(u,s*y*.55,h-.73),.05,.05,iron)
            beam((u-.88,s*y*.55,h-.75),(u+.88,s*y*.55,h-.75),.21,.12,cream)
    # Covered shelving and slatted freight pallets, with a clear centre aisle.
    for j in range(3+idx%4):
        u=-x+1.5+(j%3)*1.62
        v=(1 if j<3 else -1)*(y-1.29)
        for k in range(4):
            beam((u-.64,v-.5+k*.32,.25),(u+.64,v-.5+k*.32,.25),.26,.2,wood)
        for k in range(1+j%3):
            beam((u-.58,v,.79+k*.91),(u+.58,v,.79+k*.91),1.01,.88,wood)
            for shift in [-.47,.47]:
                beam((u+shift,v-.52,1.24+k*.91),(u+shift,v+.52,1.24+k*.91),.072,.055,iron)
    def top(v):
        t=v/y
        return h+([2.55*max(0,1-abs(t)),.4+2.53*max(0,1-t*t),1.28+.91*t][style])
    sheets=max(20,int(x*2))
    centre=rand.uniform(-.29,.29)*x
    for j in range(16):
        a,b=(j/8-1)*y,((j+1)/8-1)*y
        for s in (-1,1):
            face([(s*x,a,h),(s*x,b,h),(s*x,b,top(b)),(s*x,a,top(a))],color,"Clad")
        for k in range(sheets):
            u0,u1=-x+k*2*x/sheets,-x+(k+1)*2*x/sheets
            dist=abs((u0+u1)*.5-centre)/x
            damaged=g==1 and dist<.31 and (2<=j<=5 if idx%2 else 10<=j<=13)
            collapsed=g==2 and dist<.64 and 1<=j<=14
            if (damaged or collapsed) and rand.random()>.19:continue
            def pos(u,v):
                loss=max(0,1-abs(u-centre)/(x*.72)) if g==2 else 0
                return V((u,v,top(v)-loss*(1-abs(v/y))*h*.65))
            pts=[pos(u0,a),pos(u1,a),pos(u1,b),pos(u0,b)]
            if damaged or collapsed:
                pts[2].z+=rand.uniform(-1.65,.83)
                pts[3].z+=rand.uniform(-1.2,.92)
            face(pts,roof,"Roof")
            beam(pts[3],pts[0],.035,.06,zinc)
        for i in range(1,6):
            u=-x+i*x/3
            def tr(v):
                return top(v)-.15-(.65*h*max(0,1-abs(u-centre)/(x*.72))*(1-abs(v/y)) if g==2 else 0)
            beam((u,a,tr(a)),(u,b,tr(b)),.15,.16,iron)
            if j%3==1:
                beam((u,a,tr(a)),(u,b,h-.27),.088,.079,zinc)
    # Projecting loading canopy, side gutters, rain pipes and angled braces.
    for s in (-1,1):
        v=s*(y+.12)
        beam((-x,v,h-.23),(x,v,h-.23),.25,.22,zinc)
        for u in (-x+.34,x-.34):
            beam((u,v,h-.23),(u,v,.12),.135,.135,zinc)
        if not hangar:
            w=.58*y
            beam((x+.12,s*w,h-.21),(x+1.68,s*w,h-.41),.12,.15,iron)
            beam((x+.1,s*w,h-1.1),(x+1.4,s*w,h-.36),.09,.1,iron)
    if not hangar:
        beam((x,0,h-.12),(x+1.8,0,h-.32),1.25*y,.11,roof,"Roof")
    if g:
        for j in range(8 if g==1 else 37):
            u=rand.uniform(-x*.74,x*.74)
            v=rand.choice([-1,1])*rand.uniform(y*.23,y*.78)
            beam((u,v,.19),(u+rand.uniform(-1,1),v+rand.uniform(-.85,.85),rand.uniform(.21,.94)),
                 rand.uniform(.18,.67),.07,rand.choice([zinc,iron,roof,wood]))
    export("Hall_"+r["target_id"],dict(id=r["target_id"],scene=r["scene"],profile=["Gable","Vault","Mono"][style]))

for row in collection:
    if row["category"] in ("hangar","building"):facility(row)
print("STUDIO target facilities",len(records),flush=True)

for scene in ("TexelAirfield2kmCivil","Oudeschild2kmCivil"):
    prefix="TXA" if scene.startswith("Texel") else "TXH"
    folder_geo=src/scene[:-5]
    plan=json.loads((folder_geo/"plan.json").read_text())
    grid=json.loads((folder_geo/"terrain.json").read_text())["heights"]
    def ground(x,y):
        return grid[min(500,max(0,round((1000-y)/4)))][min(500,max(0,round((1000+x)/4)))]
    skip={r["replace"] for r in collection if r["scene"]==scene}
    existing={r["name"] for r in json.loads((folder_geo/"objects.json").read_text()) if r["group"]=="Buildings"}
    sectors=defaultdict(list)
    seen=set()
    for page in plan["pages"]:
        doc=json.loads((folder_geo/page).read_text())
        tr=doc["metadata"]["transform"]
        for feature in doc["features"]:
            key="BAG_"+next(k for k,v in feature["CityObjects"].items() if v["type"]=="Building").split(".")[-1]
            if key in skip or key not in existing or key in seen:continue
            seen.add(key)
            pts=[V((v[0]*tr["scale"][0]+(tr["translate"][0]-plan["origin"][0]),
                    -v[1]*tr["scale"][1]-(tr["translate"][1]-plan["origin"][1]),
                     v[2]*tr["scale"][2]+tr["translate"][2])) for v in feature["vertices"]]
            group=(int((pts[0].x+1000)//115),int((pts[0].y+1000)//115))
            sectors[group].append((key,pts,feature["CityObjects"]))
    for (i,j),units in sectors.items():
        reset()
        labels=[]
        doors=0
        for key,pts,objects in units:
            rand=random.Random(key)
            tone=rand.choice(palette)
            roof=rand.choice([(.15,.165,.17),(.29,.12,.06),(.094,.135,.15),(.36,.29,.19)])
            start=len(faces)
            before=doors
            low=min(p.z for p in pts)
            for part in objects.values():
                solid=next((g for g in part.get("geometry",[]) if g["lod"]=="2.2"),None)
                if not solid:continue
                for poly in solid["boundaries"][0]:
                    rings=[[pts[k] for k in loop] for loop in poly]
                    ring=rings[0]
                    normal=geometry.normal(ring)
                    ground_face=max(p.z for p in ring)<low+.04
                    done=False
                    if abs(normal.z)<.06 and len(rings)==1:
                        edges=[(a,b) for a,b in zip(ring[-1:]+ring[:-1],ring)
                               if abs(a.z-b.z)<.09 and max(a.z,b.z)<low+.23]
                        if edges:
                            a,b=max(edges,key=lambda e:(e[0]-e[1]).length)
                            length=(b-a).length
                            top=min((p.z for p in ring if p.z>low+.23),default=low)
                            floor=max(low,ground((a.x+b.x)/2,(a.y+b.y)/2))
                            if length>2.65 and top-floor>2.16:
                                opening=length>3.8 and (before==doors or length>12)
                                facade(a,b,floor,top-floor,tone,"Brick" if length<15 else "Clad",
                                       min(length*.38,5.1) if opening else 0)
                                doors+=int(opening)
                                # Keep the original pitched gable above the new lintel.
                                upper=[p for p in ring if p.z>=top-.03]
                                if len(upper)>2 and max(p.z for p in upper)>top+.02:face(upper,tone,"Clad")
                                done=True
                    if done:continue
                    mat="Concrete" if ground_face else "Roof" if abs(normal.z)>.13 else "Brick"
                    color=earth if ground_face else roof if mat=="Roof" else tone
                    flat=[p for r in rings for p in r]
                    for tri in geometry.tessellate_polygon(rings):face([flat[k] for k in tri],color,mat)
                    if mat=="Brick":
                        for a,b in zip(ring[-1:]+ring[:-1],ring):
                            if max(a.z,b.z)<low+.12:face([a,b,b-up*1.2,a-up*1.2],tone,"Brick")
            if len(faces)>start:labels.append(key)
        if labels:
            export(f"{prefix}_Town_{i}_{j}",dict(scene=scene,replace=labels,doors=doors))
    print("STUDIO",scene,len(seen),sum(len(r["replace"]) for r in records if "replace" in r and r["scene"]==scene),flush=True)
(out/"shells.json").write_text(json.dumps(records))
