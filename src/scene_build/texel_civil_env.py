"""Geometry for the surroundings, called by the Blender batch generator."""
import math
import json
import random
from math import sin,cos,pi,hypot,atan2
from pathlib import Path
from mathutils import Vector
import bpy


def build(api, base):
    root=api["root"]
    face,block,beam,loft=(api[k] for k in ("face","block","beam","loft"))
    dark,white,silver,amber,ink,red=(api[k] for k in ("dark","white","silver","amber","ink","red"))
    extras=[]
    for site in ("TexelAirfield","Oudeschild"):
        name=site+"2kmCivil"
        strip=site.startswith("Texel")
        prefix="TXA" if strip else "TXH"
        entries=[r for r in api["records"] if r["scene"]==name]
        folder=base/(site+"2km")
        grid=json.loads((folder/"terrain.json").read_text())["heights"]
        rng=random.Random(name)
        def height(x,y):
            i,j=(x+1000)/4,(1000-y)/4
            a,b=max(0,min(499,int(i))),max(0,min(499,int(j)))
            return sum(grid[b+v][a+u]*(i-a if u else 1-i+a)*(j-b if v else 1-j+b)
                       for u in range(2) for v in range(2))

        def emit(key,group,draw,pos=(0,0,0),yaw=0,replace=None):
            rec=dict(scene=name,model=prefix+"_"+key,category=group,xyz=list(pos),yaw=yaw,
                     replace=replace,target_id=prefix+"_"+key,severity="Context")
            api.update(row=rec,kind=group,grade=0)
            api["make"]("Active",rec["model"],draw)
            extras.append(rec)

        edge=[]
        for i in range(2000):
            x,y=1000,-1000+i%500*4
            for _ in range(i//500): x,y=-y,x
            a=atan2(y,x)
            shift=.23 if strip else 1.23
            r=1238/(cos(a)**4+sin(a)**4)**.25
            r+=95*sin(a*5+shift)+45*cos(a*9)+38*sin(a*17-shift)+21*sin(39*a)+9*cos(71*a)
            r=max(hypot(x,y)+48,min(r,1516/max(abs(cos(a)),abs(sin(a)))))
            z=height(x,y)
            sea=not strip and height(x*.992,y*.992)<-1.25 and (x==1000 or y==1000)
            if sea: z=-1.5
            edge.append(((x,y,z),(r*cos(a),r*sin(a),-1.5 if sea else max(0,z)*.65+sin(11*a)*.32)))
        def rim():
            for i,(inside,outer) in enumerate(edge):
                last,far=edge[i-1]
                face([last,far,outer,inside],white)
        def bank():
            for i,(inside,outer) in enumerate(edge):
                prev=edge[i-1][1]
                face([prev,outer,(*outer[:2],-9),(*prev[:2],-9)],(.112,.098,.074))
        def sea_extension():
            for i,(inside,outer) in enumerate(edge):
                last,far=edge[i-1]
                if min(inside[2],last[2])<-1.25 and (inside[0]==1000 or inside[1]==1000):
                    face([(*p[:2],0) for p in (last,far,outer,inside)],teal_color())
        if not strip:
            assert any(outside[2]==-1.5 for _,outside in edge)
            emit("Offshore","Offshore",sea_extension)
        emit("PerimeterC","Rim",rim)
        extras[-1]["texture"]="Rim_"+site
        emit("EarthCut","Boundary",bank)

        # Preserve the measured roof and walls. Clip one physical opening through the longest
        # accessible low vertical facade, including the decorative glazing on that plane.
        with bpy.data.libraries.load(str(folder/(site+"2km.blend"))) as (src,dst):
            dst.objects=[n for n in src.objects if n.startswith("BAG_")]
        replaced={r["replace"] for r in entries}
        def cut(poly,fn):
            inside=[]
            for p,q in zip(poly[-1:]+poly[:-1],poly):
                a,b=fn(p),fn(q)
                if (a<0)!=(b<0): inside.append(p.lerp(q,a/(a-b)))
                if b>=0: inside.append(q)
            return inside
        opened=0
        for obj in sorted(dst.objects,key=lambda a:a.name):
            if obj.name in replaced: continue
            x,y,z=obj.location
            y=-y
            if not strip and not (-565<x<515 and -400<y<765): continue
            mesh=obj.data
            pts=[Vector((v.co.x,-v.co.y,v.co.z)) for v in mesh.vertices]
            tint=mesh.color_attributes.get("Tint")
            if not tint: continue
            candidates=[]
            for p in mesh.polygons:
                if abs(p.normal.z)>.05: continue
                vs=[pts[i] for i in p.vertices]
                if max(v.z for v in vs)-min(v.z for v in vs)<2.44: continue
                for a,b in zip(vs[-1:]+vs[:-1],vs):
                    if abs(a.z-b.z)>.08 or (a-b).length<4.1: continue
                    mid=(a+b)*.5
                    floor=height(x+mid.x,y+mid.y)-z
                    if abs(floor-mid.z)>.75: continue
                    candidates.append(((a-b).length,mid,(b-a).normalized(),floor))
            if not candidates: continue
            length,mid,d,floor=max(candidates,key=lambda q:q[0])
            n=Vector((-d.y,d.x,0))
            span=min(2.6,length*.18)
            h=2.24 if length<11 else 2.55
            def shell():
                for p in mesh.polygons:
                    poly=[pts[i] for i in p.vertices]
                    col=tuple(tint.data[p.loop_start].color)[:3]
                    if max(abs((v-mid).dot(n)) for v in poly)>.24 or min(v.z for v in poly)>floor+h:
                        face(poly,col)
                        continue
                    for fn in [lambda v:(v-mid).dot(d)-span,lambda v:-(v-mid).dot(d)-span,
                               lambda v:v.z-floor-h,lambda v:floor-.42-v.z]:
                        part=cut(poly,fn)
                        if len(part)>2: face(part,col)
                        poly=cut(poly,lambda v:-fn(v))
                        if len(poly)<3: break
                pos=Vector((mid.x,mid.y,floor))
                for sign in (-1,1):
                    c=pos+d*(span+.055)*sign
                    beam(c-Vector((0,0,.21)),c+Vector((0,0,h)),.105,dark,6)
                c=pos+Vector((0,0,h+.084))
                beam(c-d*span,c+d*span,.17,silver,4,.26)
            emit("Portal_"+obj.name,"Portal",shell,(x,y,z),0,obj.name)
            opened+=1
        print("OPENED",site,opened,flush=True)

        def square(x,y,l,w,az,offset,col):
            c,s=cos(az),sin(az)
            def pt(u,v):
                a,b=x+c*u-s*v,y+s*u+c*v
                return (a,b,height(a,b)+offset)
            face([pt(i*l/2,j*w/2) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))],col)
        def groundworks():
            # One connected paved surface per apron, with rounded ends and cross lanes.
            a=math.radians(-54)
            def convert(u,v): return (-273+cos(a)*u-sin(a)*v,-96+sin(a)*u+cos(a)*v)
            pads=[]
            for r in entries:
                if r["category"] not in ("aircraft","hangar","tower"):continue
                x,y,_=r["xyz"]
                u,v=(x+273)*cos(a)+(y+96)*sin(a),-(x+273)*sin(a)+(y+96)*cos(a)
                pads.append((u,v,16 if r["category"]=="aircraft" else 24))
            def paved(u,v):
                if any(abs(u-j)<7 and min(0,k)<v<max(0,k) for j,k in
                       [(-325,-98),(89,-111),(290,-107),(-207,82),(186,86)]):return True
                if -388<u<343 and -99<v<-81:return True
                return any((u-p)**2+max(0,min(q,t)-v,v-max(q,t))**2<r*r
                           for p,q,r in pads for t in [-90 if q<0 else 83])
            for u in range(-411,411,3):
                for v in range(-234,129,3):
                    if paved(u,v):
                        k=.155+.008*sin(u*61+v*97)+.018*cos(u*.13+v*.15)
                        square(*convert(u,v),3.003,3.003,a,.048,(k,k*.99,k*.92))
            for u in range(-380,340,5):
                square(*convert(u,-90),4.98,.21,a,.1,amber)
            for r in entries:
                x,y,_=r["xyz"]
                if r["category"] not in ("aircraft","hangar","tower"): continue
                a=math.radians(r["yaw"])
                if r["category"]=="aircraft":
                    square(x+7*cos(a),y+7*sin(a),5,.19,a,.109,amber)
                    square(x+5*cos(a),y+5*sin(a),.18,3.6,a,.11,amber)
            for u in range(-412,417,16):
                for v in (-16,16):
                    x,y=-273+.587785*u+.809017*v,-96-.809017*u+.587785*v
                    z=height(x,y)
                    block(x,y,z+.19,.24,.24,.44,dark)
                    block(x,y,z+.49,.23,.23,.18,amber)
        if strip:
            emit("LinkedApronC","Paving",groundworks)

        def storm(r):
            x,y,z=r["xyz"]
            water=r["category"]=="vessel"
            large=r["category"] in ("building","hangar")
            radius=max(r["length"],r["width"])*.57
            if r["category"]=="runway":radius=2.5
            major=r["severity"]=="D2"
            for i in range(29 if major else 12):
                a=rng.uniform(.04,1.86)
                d=radius+rng.uniform(.4,11 if large else 6)
                px,py=x+d*cos(a),y+d*sin(a)
                h=height(px,py)
                if (h<-.9)!=water: continue
                if water:h=0
                b=rng.uniform(-.7,1.34)
                l=rng.uniform(.35,3.33 if large else 1.78)
                w=l*rng.uniform(.12,.52)
                c=rng.choice([dark,silver,(.31,.19,.1),(.18,.16,.12),(.4,.39,.34)])
                if i%3:
                    beam((px,py,h+.085),(px+l*cos(b),py+l*sin(b),h+.12),.105,c,4,w)
                else:
                    face([(px+cos(b)*k*w,py+sin(b)*k*w,h+.07+.12*(k%2)) for k in range(3)]+[(px-sin(b)*l,py+cos(b)*l,h+.09)],c)
            if not water and r["category"]!="runway":
                for i in range(10 if major else 4):
                    a=rng.random()*pi*2
                    px,py=x+radius*cos(a),y+radius*sin(a)
                    if height(px,py)<-.9:continue
                    for j in range(11):
                        t=2*pi*j/11
                        def point(t):
                            k=(2.45 if major else 1.21)*rng.uniform(.41,1.16)
                            u,v=px+cos(t)*k,py+sin(t)*k*.58
                            return (u,v,height(u,v)+.083)
                        face([(px,py,height(px,py)+.097),point(t),point(t+2*pi/11)],(.074,.063,.047))
        for entry in entries:
            if entry["severity"]!="D0":
                emit("Gust_"+entry["target_id"],"StormDebris",lambda r=entry:storm(r))

        def scene_props():
            if not strip:
                # Floating marina fingers and mooring posts in the mapped yacht basin.
                for i in range(6):
                    x,y=250+19*i,-50-20*i
                    for j in range(5):
                        a,b=x+10*j,y+9*j
                        if height(a,b)>-.9: continue
                        beam((a-4.9,b-4.41,.21),(a+4.9,b+4.41,.21),.42,(.37,.24,.14),4,1.68)
                        beam((a,b,-.29),(a,b,1.45),.21,white)
            for r in entries:
                if r["category"] not in ("hangar","building"):continue
                x,y,_=r["xyz"]
                angle=math.radians(r["yaw"])
                d=r["width"]*.5+3
                px,py=x+d*sin(angle),y-d*cos(angle)
                z=height(px,py)
                if z<-.9: continue
                for k in range(3):
                    block(px+k*1.23*cos(angle),py+k*1.23*sin(angle),z+.61,1,1,1.22,(.35,.23,.12))
                beam((px,py,z+.08),(px,py,z+6.35),.093,silver)
                block(px,py,z+6.36,1.18,.33,.16,white)
                if r["severity"]=="D2":
                    beam((px-1,py-1,z+.25),(px-1,py+4,z+.65),.14,(.18,.099,.046))
                    for k in range(7):
                        beam((px-1,py+3,z+.46),(px+rng.uniform(-3,1),py+rng.uniform(4,6),z+rng.uniform(.12,1.53)),.09,(.24,.14,.08))
        emit("HarbourWorks" if not strip else "Stores","Infrastructure",scene_props)
        # Independent non-assessment service vans, separate from the 45 labelled props.
        for i,r in enumerate(t for t in entries if t["category"] in ("building","hangar")):
            a=math.radians(r["yaw"])
            d=r["width"]*.5+4.6
            x,y=r["xyz"][0]-d*sin(a),r["xyz"][1]+d*cos(a)
            if height(x,y)<-.6: continue
            api.update(idx=i,side=1,accent=[amber,teal_color(),white][i%3])
            emit("Service_%02d"%i,"Service",lambda:api["truck"](False),(x,y,height(x,y)),r["yaw"])
    (root/"context.json").write_text(json.dumps(extras,indent=2))


def teal_color():
    return (.046,.18,.21)
