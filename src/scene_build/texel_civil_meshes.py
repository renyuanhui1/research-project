"""Generate new civil diorama meshes from dimensions, with no mesh imports. Blender 3.6."""
import sys, json, random
from pathlib import Path
from math import sin, cos, pi, sqrt, exp, atan2, hypot
from mathutils import Vector, geometry
import bpy

root = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
for sub in ("Clean","Active","Alternates"):
    (root/sub).mkdir(exist_ok=True)
paint = bpy.data.materials.new("CivilEnamel")
paint.use_nodes = True
nodes = paint.node_tree.nodes
color_node = nodes.new("ShaderNodeVertexColor")
color_node.layer_name = "Paint"
paint.node_tree.links.new(color_node.outputs[0],nodes["Principled BSDF"].inputs["Base Color"])
white=(.79,.8,.76)
ink=(.015,.021,.028)
dark=(.043,.056,.067)
glass=(.028,.102,.15)
silver=(.37,.42,.44)
red=(.68,.045,.02)
amber=(.95,.43,.025)
teal=(.04,.31,.34)
palette=[(.018,.19,.38),red,teal,(.82,.27,.025),(.15,.25,.31),(.12,.34,.22)]

def tint(col,k):
    return tuple(max(.002,min(1,x*k)) for x in col)


def face(points,col):
    pts = [Vector(v) for v in points]
    if geometry.normal(pts).length<.2: return
    faces.append(tuple(range(len(verts),len(verts)+len(pts))))
    verts.extend(pts)
    colors.append(col)


def loft(rings,col,caps=True):
    if caps:
        face(rings[0][::-1],col)
        face(rings[-1],col)
    for a,b in zip(rings,rings[1:]):
        for i in range(len(a)):
            face([a[i-1],a[i],b[i],b[i-1]],col)


def block(x,y,z,l,w,h,col):
    loft([[(x+i*l/2,y+j*w/2,k) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
          for k in (z-h/2,z+h/2)],col)


def beam(a,b,r,col,n=8,width=None):
    a,b = Vector(a),Vector(b)
    if (b-a).length<.001: return
    d = (b-a).normalized()
    u = Vector((0,0,1)).cross(d)
    if u.length<.001: u = Vector((1,0,0))
    u.normalize()
    v = d.cross(u)
    if width is None:
        offsets=[r*(cos(2*pi*i/n)*u+sin(2*pi*i/n)*v) for i in range(n)]
    else:
        offsets=[i*width/2*u+j*r/2*v for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
    loft([[q+p for p in offsets] for q in (a,b)],col)


def wheel(x,y,r):
    for s in (-1,1):
        beam((x,s*(y-.14),r),(x,s*(y+.14),r),r,ink,16)
        beam((x,s*(y+.14),r),(x,s*(y+.16),r),r*.61,silver,12)
        beam((x,s*(y+.16),r),(x,s*(y+.18),r),r*.26,dark,10)


def skin(x0,x1,y0,y1,level,col,opening=None):
    # A continuous ring of bent sheet around a torn opening; inner edges return into the cavity.
    if not opening:
        face([(x,y,level(x,y)) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))],col)
        return
    cx,cy,rx,ry,depth = opening
    angles = sorted([2*pi*i/32 for i in range(32)]+[atan2(y-cy,x-cx)%(2*pi) for x in (x0,x1) for y in (y0,y1)])
    rings = [[],[],[],[]]
    for i,t in enumerate(angles):
        a,b = cos(t),sin(t)
        far = min((x1-cx if a>0 else cx-x0)/max(abs(a),1e-8),
                  (y1-cy if b>0 else cy-y0)/max(abs(b),1e-8))
        rad = min(far*.83,rng.uniform(.76,1.1)/hypot(a/rx,b/ry))
        fold = rng.uniform(-.55,.55)*depth
        for ring,k,h in zip(rings,(far,min(far*.96,rad*1.23),rad,rad*.91),(0,0,fold,-depth)):
            x,y = cx+k*a,cy+k*b
            ring.append((x,y,level(x,y)+h))
    for j,c in enumerate((col,tint(col,.65),dark)):
        for i in range(len(angles)):
            a,b = rings[j:j+2]
            face([a[i-1],a[i],b[i],b[i-1]],tint(c,rng.uniform(.91,1.04)))
    for i in range(len(angles)):
        face([rings[-1][i-1],rings[-1][i],(cx,cy,level(cx,cy)-depth)],ink)


def exhibition(style):
    # Fictional, unarmed static airshow exhibits. Wing outlines are decorative silhouettes.
    delta = style=="Arrow"
    twin = style=="Kite"
    paint = (.31,.39,.46) if twin else (.79,.77,.67) if delta else (.28,.37,.44)
    if idx%3==0: paint=tint(paint,.66)
    band = [amber,teal,red,(.035,.12,.4)][idx%4]
    length = 1.06 if twin else .93 if delta else 1.0
    stations=[(-6,.63,.45,1.51),(-4.1,1.03,.79,1.62),(-1.5,1.34,.92,1.73),
              (1,1.18,.92,1.73),(3.7,.84,.69,1.7),(5.3,.54,.43,1.64),(7.36,.035,.03,1.51)]
    def ring(x,y,z,w,h):
        return [(x*length,y+w*cos(i*pi/10),z+h*sin(i*pi/10)) for i in range(20)]
    loft([ring(x,0,z,w,h) for x,w,h,z in stations],paint)
    loft([ring(x,0,z,w,h) for x,w,h,z in stations[-2:]],dark)
    canopy=[ring(x,0,2.24,w,h) for x,w,h in ((.22,.25,.19),(1.25,.67,.72),
            (2.48,.66,.85),(3.52,.54,.55),(4.14,.26,.09))]
    loft(canopy,(.024,.086,.131))
    for k in (1,3):
        for a,b in zip(canopy[k][:10],canopy[k][1:11]): beam(a,b,.042,silver)
    for s in (-1,1):
        if twin or style=="Atlas":
            loft([ring(x,s*1.14,1.49,w,h) for x,w,h in
                  ((-5.89,.51,.48),(-4.42,.69,.66),(-.54,.76,.69),(1.38,.42,.38))],paint)
            beam((-5.9*length,s*1.14,1.49),(-6.1*length,s*1.14,1.49),.485,dark,16)
        span=5.76 if twin else 5.15 if delta else 7.1
        damage=grade if side==s else 0
        t={0:1,1:rng.uniform(.74,.83),2:rng.uniform(.3,.47)}[damage]
        def section(t):
            front=3.28-6.2*t if delta else 2.4-4.78*t if twin else 1.88-2.04*t
            back=-4.05+.43*t if delta else -3.3-.18*t if twin else -1.75+.34*t
            return [(x*length,s*t*span,1.61+.19*t+z) for x,z in
                    ((back,-.06),(front,-.055),(front,.068),(.23*front+.77*back,.135),(back,.05))]
        loft([section(.07),section(t)],paint)
        for step in (.24,.51,.67):
            if step<t: beam(section(step)[2],section(step)[3],.019,silver)
        if damage:
            end=section(t)
            fold=[(x-.38,y-s*(.9 if damage==1 else .24),z+(1.1 if damage==1 else -.59)) for x,y,z in end]
            loft([end,fold],dark)
            for p in fold[:3]: beam(p,(p[0]+.4,p[1]+s*.18,p[2]+.26),.069,silver)
            if damage==2 and idx%2:
                loft([fold,[(x-1.3,y+s*1.21,.08+.05*i) for i,(x,y,z) in enumerate(fold)]],tint(paint,.47))
        else:
            loft([section(.8),section(.89)],band)
            beam(section(1)[1],section(1)[0],.075,band)
        if not delta:
            loft([[(-6*length,s*w,1.64),((-2.8-w*.6)*length,s*w,1.64),
                   ((-2.8-w*.6)*length,s*w,1.76),(-6*length,s*w,1.76)] for w in (.35,3.03)],paint)
        if twin or s>0:
            y=s*1.17 if twin else 0
            lean=s*.81 if twin else 0
            loft([[(-5.76*length,y+d,1.91),(-2.43*length,y+d,1.91),
                   (-4.43*length,y+lean+d,4.18),(-5.74*length,y+lean+d,4.32)] for d in (-.075,.075)],paint)
            beam((-5.74*length,y+lean,4.32),(-4.43*length,y+lean,4.18),.14,band,6,.21)
        beam((-1.36,s*1.07,1.52),(-1.69,1.58*s,.39),.105,silver)
    wheel(-1.69,1.58,.39)
    beam((3.25,0,1.39),(3.42,0,.28),.09,silver)
    beam((3.42,-.12,.28),(3.42,.12,.28),.28,ink,16)


def aircraft():
    if row.get("style") in ("Arrow","Kite","Atlas"):
        exhibition(row["style"])
        return
    # Civil touring monoplane, glazed cockpit, piston nose, faired landing gear.
    span = (6.77 if row.get("style")=="Heron" else 5.38)+idx%5*.14
    rings=[]
    for x,ry,rz,z in [(-4.15,.11,.12,1.12),(-3.4,.24,.27,1.08),(-1.3,.52,.47,1.1),
                       (.1,.72,.56,1.1),(1.35,.66,.52,1.1),(2.45,.48,.43,1.13),(2.82,.26,.25,1.15)]:
        rings.append([(x,ry*cos(i*pi/9),z+rz*sin(i*pi/9)) for i in range(18)])
    loft(rings,white)
    canopy=[]
    for x,r,h in [(-1,.42,.18),(-.52,.57,.74),(.42,.61,.83),(1.05,.58,.68),(1.54,.44,.1)]:
        ring=[(x,r*cos(i*pi/10),1.37+h*sin(i*pi/10)) for i in range(11)]
        canopy.append(ring)
        for a,b in zip(ring,ring[1:]):beam(a,b,.028,white,5)
    loft(canopy,glass)
    for s in (-1,1):
        beam((-3.7,s*.2,1.1),(-1.25,s*.54,1.16),.095,accent,4)
        beam((-1.25,s*.54,1.16),(1.2,s*.68,1.12),.075,accent,4)
        broken = s==side and grade
        end = span if not broken else (span*rng.uniform(.7,.78) if grade==1 else span*rng.uniform(.29,.46))
        def wing(t):
            chord = 1.05-.082*t
            return [(x+.22-.062*t,s*t,.94+.062*t+h) for x,h in
                    ((-chord,0),(.6*chord,-.05),(chord,.04),(.64*chord,.15),(-.45*chord,.12))]
        # Keep the inboard paint and joint lines identical on the clean and storm copies.
        loft([wing(.35),wing(end-.26),wing(end)],white)
        if not broken:
            loft([wing(end-.26),wing(end-.055)],accent)
        for t in (1.35,2.5,3.65,4.8):
            if t<end-.06:
                beam(wing(t)[3],wing(t)[4],.016,silver,5)
        if broken:
            face([(x,y+s*.01,z) for x,y,z in wing(end)],ink)
            for k,(a,b) in enumerate(zip(wing(end),wing(end)[1:])):
                face([a,b,(b[0]-.12,b[1]+s*rng.uniform(.08,.48),b[2]+rng.uniform(-.42,.34))],silver if k%2 else dark)
            if grade==1:
                # The folded tip stays attached; expose its underside and the torn seam.
                base=wing(end)
                back=.68+.14*(idx%4)
                high=.64+.13*(idx%3)
                turn=.52 if idx%4<2 else -.55
                folded=[(x*.91+turn,y-s*back,z+high+.24*x) for x,y,z in base]
                loft([base,folded],dark)
                loft([folded,[(x+.15*turn,y-s*.25,z+.11) for x,y,z in folded]],accent)
            elif idx%3!=0:
                stump=wing(end)
                kink=[(x-.75,y+s*.52,z-.26) for x,y,z in stump]
                drop=[(x*.8-1.85,y+s*1.25,.12+(.05 if k>1 else 0)) for k,(x,y,z) in enumerate(stump)]
                loft([stump,kink],dark)
                loft([kink,drop],tint(white,.47))
        else:
            loft([wing(end),[(x*.78,y+s*.14,z+.14) for x,y,z in wing(end)]],accent)
        if row.get("style")=="Heron":
            beam((.18,1.57*s,1.06),(.18,2.34*s,1.05),.12,accent)
            beam((-1.45,1.95*s,1.09),(1.65,1.95*s,1.09),.46,accent,14)
            beam((1.66,1.95*s,1.09),(1.83,1.95*s,1.09),.37,ink,14)
        beam((-.35,s*.35,.95),(-.5,s*1.03,.25),.065,silver)
        loft([[(-4,s*t,1.22),(-3.1-.23*t,s*t,1.22),(-3.1-.23*t,s*t,1.32),(-4,s*t,1.32)]
              for t in (.05,1.65+.1*(idx%4))],accent)
    loft([[(-4,y,1.15),(-2.85,y,1.15),(-3.6,y,2.6),(-4.03,y,2.67)] for y in (-.065,.065)],accent)
    wheel(-.5,1.03,.25)
    beam((1.88,0,.82),(2.03,0,.2),.055,silver)
    beam((2.03,-.09,.2),(2.03,.09,.2),.2,ink,14)
    beam((2.8,0,1.16),(3.15,0,1.16),.18,accent,14)
    for k in range(3):
        t = idx+2*k*pi/3
        beam((2.96,0,1.16),(2.96,cos(t),1.16+sin(t)),.052,dark,6,.135)


def roof_panels(l,w,h,rise,roof):
    # Individual standing-seam strips peel from the eaves or fold into a broken truss.
    count=max(16,round(l*2))
    pitch=(2*l+.46)/count
    cx=rng.uniform(-.32,.32)*l
    gap=(.335 if grade==1 else .69)*l
    def ridge(x):
        return h+rise-(.57*h*max(0,1-abs((x-cx)/gap)) if grade==2 else 0)
    for s in (-1,1):
        for i in range(count):
            x=-l-.23+i*pitch
            mid=x+pitch/2
            loss=grade and (s==side or grade==2) and abs(mid-cx)<gap
            color=tint(roof,.91+((i*13+idx)%11)*.017)
            def panel(k,t,dz=0):
                pos=x+k*pitch
                return (pos,s*t*(w+.24),ridge(pos)*(1-t)+h*t+dz)
            def piece(t0,t1,offset0=0,offset1=0,c=color):
                face([panel(0,t0,offset0),panel(1,t0,offset0),panel(1,t1,offset1),panel(0,t1,offset1)],c)
                beam(panel(0,t0,offset0),panel(0,t1,offset1),.038,tint(c,.59),5)
            if not loss:
                piece(0,1)
            else:
                a=rng.uniform(.15,.34) if grade==1 else rng.uniform(.025,.12)
                b=rng.uniform(.63,.86) if grade==1 else rng.uniform(.83,.98)
                piece(0,a)
                piece(b,1)
                fold=rng.uniform(-.18,.23)*w
                piece(a,a+.09,0,fold*.42,tint(color,.6))
                piece(a+.09,a+.15,fold*.42,fold,tint(color,.46))
                piece(b,b-.08,0,-rng.uniform(.35,1.45),silver)
            if i%3==0:
                p,q=panel(.5,0,-.18),panel(.5,1,-.18)
                beam(p,q,.11,dark,6,.12)
                if grade!=2 or not loss:
                    beam((mid,0,h-.25),q,.085,silver)
                    beam((mid,0,h-.25),p,.075,silver)
                else:
                    beam(q,(mid,s*w*.55,h*.46),.09,dark)
            beam(panel(0,0,.03),panel(1,0,.03),.09,silver)


def hall(hangar):
    l,w = row["length"]/2,row["width"]/2
    h = 6.6+idx%3*.46 if hangar else min(9,w*.64+1.5)
    wall = tint(white,.64+idx%4*.08)
    roof = (.14,.185,.205) if hangar else tint(accent,.47)
    block(0,0,.11,2*l,2*w,.42,dark)
    block(0,0,.24,l*1.96,w*1.94,.07,ink)
    for s in (-1,1):
        block(0,s*w,h/2,2*l,.16,h,wall)
        block(0,s*w,1,2*l,.21,1.5,accent)
        for i in range(int(l)):
            x = -l+1+i*2
            block(x,s*(w+.11),h*.7,1.55,.08,1.18,glass)
            block(x-.91,s*(w+.11),h/2,.08,.12,h,silver)
        clear = w*(.71 if hangar else .43)
        if s==1 or (hangar and idx%3==1):
            for t in (-1,1):
                y=t*(w+clear)*.5
                block(s*l,y,h/2,.15,w-clear,h,wall)
                block(s*(l+.12),y,h*.41,.16,w-clear,h*.82,accent)
                block(s*(l+.23),y,h*.57,.06,(w-clear)*.85,.55,glass)
                block(s*l,t*clear,h*.41,.32,.23,h*.82,dark)
            block(s*l,0,h*.91,.22,w*2,h*.18,wall)
            block(s*(l+.09),0,h*.82,.42,w*2,.21,silver)
        else:
            block(s*l,0,h/2,.15,w*2,h,wall)
        for i in range(5):
            x=-l+.5+(2*l-1)*i/4
            block(x,s*(w-.34),h*.5,.22,.31,h,dark)
            block(x,s*(w-.36),1.15,.24,.37,.23,amber)
        beam((l,s*clear,.29),(l+1.35,s*clear,.06),.10,amber,4,.2)
        block(0,s*(w-.96),.29,l*1.86,.115,.055,amber)
    block(0,0,.29,2*l-.04,2*w-.4,.07,(.17,.18,.18))
    face([(l,-clear,.33),(l,clear,.33),(l+1.8,clear,.04),(l+1.8,-clear,.04)],silver)
    for i in range(4 if hangar else 8):
        block(-l+1.35+1.38*(i%2),w-1.39-(i//2)*1.25,.86,1.22,1.07,1.1,(.37,.22,.092))
    for s in (-1,1):
        for y in (-w*.93,w*.93):
            block(s*(l+.15),y,h*.5,.2,.22,h,white)
    rise = min(3,w*.24)
    for s in (-1,1):
        face([(s*l,-w,h),(s*l,w,h),(s*l,0,h+rise)],wall)
    roof_panels(l,w,h,rise,roof)


def tower():
    for z,r,height,c in [(0,4.4,1,dark),(1,2.8,15,white),(15,3.1,1,red),
                         (16,5.5,.7,silver),(16.7,4.2,.9,white),(17.6,4.1,3.1,glass)]:
        beam((0,0,z),(0,0,z+height),r,c,12)
    for i in range(12):
        t=i*pi/6
        x,y=cos(t),sin(t)
        beam((4.1*x,4.1*y,17),(4.1*x,4.1*y,20.8),.12,white)
        beam((5.38*x,5.38*y,16.6),(5.38*x,5.38*y,17.65),.055,dark)
        beam((5.38*x,5.38*y,17.65),(5.38*cos(t+pi/6),5.38*sin(t+pi/6),17.65),.05,silver)
        if i%3==0:
            for k in range(5):
                beam((2.79*x,2.79*y,2+k*2.7),(2.79*x,2.79*y,3.45+k*2.7),.39,glass,6)
    beam((0,0,20.68),(0,0,20.76),4.69,dark,12)
    for i in range(12):
        x=-4.4+.8*i
        if grade and i>=8:
            block(x,-1.65,20.86,.78,6.3,.18,white)
            beam((x,1.48,20.86),(x,1.0+.28*(i-8),21.65+.22*(i-8)),.13,silver,4,.76)
        else:
            block(x,0,20.86,.78,9.6,.18,red if i in (4,5,6) else white)
    beam((-2,-2,20.7),(-2,-2,25),.08,silver)
    beam((-2,-2,24.7),(-2,-2,25.12),.18,red)
    block(-1.9,1.6,21.13,1.6,1.35,.81,white)


def runway():
    profile = row["profile"]
    pockets = [(0,1,4.4),(-35,-5,3.1),(77,5,3.9),(-132,3,4.3),(-231,-2,4),
               (182,-4,3.8),(263,1,5.7),(293,5,4.1),(-315,3,4.7)]
    if grade==0: pockets=[]
    if grade==1: pockets=[(0,1,2.2),(224,5,2.4)]
    def point(i,j):
        x,y=i*2-420,j*2-14
        return (x,y,profile[i][j]+.18)
    for i in range(420):
        for j in range(14):
            face([point(i,j),point(i+1,j),point(i+1,j+1),point(i,j+1)],
                 tint((.17,.18,.18),.975+.03*sin(i*.91+j)))
        if i%9<4:
            beam(point(i,7),point(i+1,7),.04,white,4,.38)
        for j in (0,14):
            beam(point(i,j),point(i+1,j),.05,white,4,.36)
    for cx,cy,rad in pockets:
        def point_at(x,y,h):
            i,j=int((x+420)/2),int((y+14)/2)
            a,b=(x+420)/2-i,(y+14)/2-j
            z = sum(profile[i+k][j+l]*(a if k else 1-a)*(b if l else 1-b) for k in (0,1) for l in (0,1))
            return (x,y,z+.18+h)
        rings = [[] for _ in range(4)]
        for i in range(23):
            a=2*pi*i/23
            r = rad*rng.uniform(.82,1.18)
            for ring,k,h in zip(rings,(1.37,1,.7,.42),(.02,rng.uniform(.25,.61),.15,.075)):
                ring.append(point_at(cx+k*r*cos(a),cy+k*r*sin(a),h))
            if i%3==0:
                p=rings[0][-1]
                for j in range(3):
                    q = point_at(p[0]+cos(a)*1.45,p[1]+sin(a)*.73+rng.uniform(-.38,.38),.05)
                    beam(p,q,.045,ink,4,.18-.045*j)
                    p=q
        for i in range(23):
            for j,col in enumerate([(.21,.17,.118),(.105,.079,.06),dark]):
                a,b=rings[j:j+2]
                face([a[i-1],a[i],b[i],b[i-1]],tint(col,rng.uniform(.5,1.15)))
            face([rings[-1][i-1],rings[-1][i],point_at(cx,cy,.066)],ink)


def vessel():
    l = row["length"]*.48
    w = 1.74+.06*(idx%3)
    def outline(scale,z):
        return [(x*l*scale,y*w*scale,z) for x,y in
                ((-.96,-.83),(-.82,-1),(.42,-1),(.78,-.62),(1,0),(.78,.62),(.42,1),(-.82,1),(-.96,.83))]
    loft([outline(.61,-.81),outline(.9,.2),outline(1,1.16)],accent)
    loft([outline(1,1.16),outline(1.01,1.31)],white)
    loft([outline(.96,1.31),outline(.96,1.35)],(.27,.19,.115))
    for s in (-1,1):
        for i in range(5):
            x = (-.81+.29*i)*l
            beam((x,s*w,1.27),(x,s*w,1.96),.038,silver)
            beam((x,s*w,1.96),(x+.29*l,s*w,1.96),.036,white)
            if i%2==0:beam((x,s*w,.56),(x,s*w,1.35),.185,dark,10)
    for s in (-1,1):
        block(-.52*l,1.41*s,1.66,.59*l,.09,.64,white)
        block((-.52+.29*s)*l,0,1.66,.08,2.82,.64,white)
    block(-.52*l,0,1.38,.57*l,2.7,.05,ink)
    for i in range(8):
        x=(-.81+.0725*i)*l
        y=1.4*side
        width=.0725*l
        if grade==1 and 1<=i<=5:
            reach=rng.uniform(-.3,.52)
            beam((x+width/2,-y,1.99),(x+width/2,reach,1.91),.08,silver,4,width*.96)
            beam((x+width/2,reach,1.91),(x+width/2-.14,reach-.25*side,2.8+rng.uniform(0,.31)),.09,accent,4,width*.97)
        else:
            block(x+width/2,0,2,width*.96,2.8,.08,tint((.53,.29,.115),.8+i%3*.11))
    for s in (-1,1):
        for t in (-.64,-.28,.06,.38):
            beam((l*t,s*w,1.48),(l*t,s*(w+.18),.41),.19,ink,12)
    for s in (-1,1):
        beam((2.36,s*1.68,1.33),(l*.93,0,1.45),.06,silver)
    top = 2.39 if grade==2 else 3.78
    block(1,0,1.49,3.25,2.72,.27,white)
    for s in (-1,1):
        block(1,1.27*s,(top+1.62)/2,3.16,.12,top-1.62,glass)
        block(1+s*1.53,0,(top+1.62)/2,.11,2.52,top-1.62,glass)
    for s in (-1,1):
        for x in (-.55,.35,1.41,2.56):
            beam((x,s*1.34,1.94),(x,s*1.34,top),.075,white)
    if grade==2:
        block(1,0,1.7,3.08,2.61,.085,ink)
        for s in (-1,1):
            for i in range(6):
                x=-.51+.6*i
                beam((x,s*1.39,top),(x-.08,s*rng.uniform(.28,1.12),1.76),.085,tint(white,.56),4,.57)
        beam((2.48,.72,top),(-.24,side*1.52,top+.25),.11,silver)
    else:
        block(1,0,top,3.58,2.98,.12,white)
    if grade!=2:
        beam((1.2,0,top),(1.2,0,top+1.67),.061,white)
        beam((1.2,-.75,top+1.28),(1.2,.75,top+1.28),.095,silver)
        beam((.18,.32,top),(.18,.32,top+.37),.32,accent,12)


def truck(crane):
    l = 5.45 if crane else 2.51
    w = 1.29 if crane else .965
    r = .57 if crane else .39
    color = [amber,(.81,.21,.022),(.85,.57,.032)][idx%3] if crane else accent
    block(0,0,r+.1,2*l,w*1.56,r,ink)
    block(0,0,1.86*r,l*2,w*2,.81*r,color)
    for x in ([-4.05,-2.65,2.55,4.02] if crane else [-1.62,1.57]):
        wheel(x,w-.09,r)
    for s in (-1,1):
        block(l+.01,s*w*.72,r*1.79,.055,.34,.17,white)
        block(-l-.01,s*w*.8,r*1.79,.055,.23,.15,red)
    block(l+.02,0,1.65*r,.04,w,.34,dark)
    a,b = (3.35,5.36) if crane else (.28,1.81)
    low,top = (1.96,3.09) if crane else (1.15,1.99)
    if grade==2 and not crane: top=1.37
    block((a+b)/2,0,(2*r+low)/2,b-a,2*w,low-2*r,color)
    if grade!=2 or crane:
        block((a+b)/2,0,(low+top)/2,b-a,w*1.94,top-low,glass)
    else:
        block((a+b)/2,0,low+.015,b-a,w*1.94,.03,ink)
    for s in (-1,1):
        for x in (a,b):
            beam((x,s*w*.97,low),(x,s*w*.97,top),.065,color)
        block(b-.16,s*(w+.13),low+.16,.16,.29,.24,dark)
    skin(a-.04,b+.04,-w,w,lambda x,y:top+.035,color,
         ((a+b)/2,.06,.85,.96,.17) if grade==2 and not crane else None)
    if not crane:
        block(-1.13,0,1.08,2.59,1.9,.42,dark)
        for x in (-2.396,.12):
            block(x,0,1.49,.095,1.9,1.29,white)
        for s in (-1,1):
            block(-1.13,s*.925,1.49,2.59,.07,1.29,white)
            for x in (-2.3,-1.53,-.77,.05):
                block(x,s*.96,1.53,.05,.035,1.28,silver)
            block(-1.11,s*.982,1.37,2.56,.025,.16,color)
        block(-2.45,0,1.5,.04,.045,1.28,dark)
        for i in range(8):
            x=-2.285+i*.328
            if grade and 1<=i<=5:
                y=rng.uniform(-.51,.03)*side
                beam((x,-side*.97,2.15),(x,y,2.14),.065,white,4,.317)
                beam((x,y,2.14),(x+.06,y-.37*side,rng.uniform(2.51,2.83)),.06,silver,4,.317)
            else:
                block(x,0,2.15,.32,1.95,.074,white)
        block(-1.13,0,1.32,2.45,1.8,.05,ink)
        for s in (-1,1):
            block(-1.13,s*.963,1.79,2.53,.032,.07,accent)
            block(.61,s*.943,1.23,.04,.04,.44,dark)
            block(.71,s*.96,1.1,.21,.04,.06,silver)
        return
    for x in (-4.8,2):
        block(x,0,.92,.5,4.29,.35,silver)
        for s in (-1,1):
            beam((x,s*2,.07),(x,s*2,1.54),.14,color)
            block(x,s*2,.06,.6,.56,.12,dark)
    beam((-2.1,0,1.25),(-2.1,0,1.86),1.23,dark,16)
    block(-2.5,0,2.22,3.8,2.4,.95,color)
    block(-1.46,-.82,2.95,1.49,.96,1.23,glass)
    block(-1.46,-.82,3.62,1.59,1.02,.14,color)
    block(-3.94,0,2.93,1,2.38,.46,ink)
    pivot=(-2.85,.37,2.84)
    mid=(2.84,.37,4.16)
    tip=(6.05,.37,4.95)
    if grade==1: tip=(4.32,side*(2.12+.08*idx),3.76)
    if grade==2:
        mid=(.13,.78,1.73)
        tip=(2.9,2.03,.37)
    beam(pivot,mid,.84,color,4,.75)
    for k in range(4):
        a=Vector(pivot).lerp(Vector(mid),.21+.14*k)
        b=Vector(pivot).lerp(Vector(mid),.25+.14*k)
        beam(a,b,.86,ink,4,.78)
    beam(mid,tip,.51,dark,4,.48)
    beam((-1.87,.68,1.98),mid,.14,silver)
    beam((tip[0],tip[1]-.37,tip[2]),(tip[0],tip[1]+.37,tip[2]),.29,color,12)
    if grade<2:
        end=tip[2]-(1.38 if not grade else .57)
        beam(tip,(tip[0],tip[1],end),.036,dark)
        block(tip[0],tip[1],end,.27,.29,.3,amber)


def make(folder,label,draw=None):
    global verts,faces,colors,rng
    rng=random.Random(row["target_id"])
    verts,faces,colors=[],[],[]
    if draw:
        draw()
    else:
        {"aircraft":aircraft,"tower":tower,"runway":runway,"vehicle":lambda:truck(False),
         "crane":lambda:truck(True),"building":lambda:hall(False),"hangar":lambda:hall(True),"vessel":vessel}[kind]()
    if grade==2 and (kind=="crane" or (kind=="vehicle" and idx%2)):
        floor=min(v.y*side for v in verts)
        offset=1.75 if kind=="crane" else 1.1
        verts=[Vector((v.x,side*(offset-v.z),v.y*side-floor)) for v in verts]
    mesh = bpy.data.meshes.new(label)
    mesh.from_pydata([(v.x,-v.y,v.z) for v in verts],[],[f[::-1] for f in faces])
    mesh.materials.append(paint)
    mesh.update()
    mesh.uv_layers.new()
    tint_attr=mesh.color_attributes.new(name="Paint",type="BYTE_COLOR",domain="CORNER")
    uv = mesh.uv_layers.active
    for p in mesh.polygons:
        for i in p.loop_indices:
            v = verts[mesh.loops[i].vertex_index]
            uv.data[i].uv = (.5+v.x/3072,.5-v.y/3072) if kind=="Rim" else (v.x+v.z*.23,v.y+v.z*.69)
            tint_attr.data[i].color=(*tint(colors[p.index],.49),1)
    obj = bpy.data.objects.new(label,mesh)
    scene.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    bpy.ops.export_scene.fbx(filepath=str(root/folder/(label+".fbx")),use_selection=True,
          axis_forward="-Y",axis_up="Z",mesh_smooth_type="FACE",add_leaf_bones=False,colors_type="LINEAR")
    obj.select_set(False)
    if folder=="Active":
        obj.location=(row["xyz"][0],-row["xyz"][1],row["xyz"][2])
        obj.rotation_euler.z=-row["yaw"]*pi/180
        row["bounds"]=[[min(axis),max(axis)] for axis in zip(*verts)]
        row["model"]=label
        obj["severity"]=row["severity"]
    else:
        bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.meshes.remove(mesh)


records=json.loads((root/"civil.json").read_text())
for row in records:
    idx,kind=row["index"],row["category"]
    side=1 if idx%2 else -1
    accent=palette[(idx*5+idx//4)%len(palette)]
    grade=0
    make("Clean","SM_"+row["target_id"]+"_D0")
    if kind in ("tower","runway"):
        grade=3-int(row["severity"][1])
        make("Alternates","SM_"+row["target_id"]+"_D"+str(grade))
    grade=int(row["severity"][1])
    make("Active","SM_"+row["target_id"]+"_"+row["severity"])
    row.pop("profile",None)
sys.path.insert(0,str(Path(__file__).parent))
import texel_civil_env
texel_civil_env.build(globals(),Path(sys.argv[-2]))
environment=json.loads((root/"context.json").read_text())
for name in set(r["scene"] for r in records):
    col = bpy.data.collections.new(name)
    scene.collection.children.link(col)
    for r in records+environment:
        if r["scene"]==name:
            obj=bpy.data.objects[r["model"]]
            col.objects.link(obj)
            scene.collection.objects.unlink(obj)
    col.hide_viewport = name.startswith("Oudeschild")
    col.hide_render = col.hide_viewport
(root/"catalog.json").write_text(json.dumps(records,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(root/"Civil.blend"))
print("CIVIL_DONE",len(records))
