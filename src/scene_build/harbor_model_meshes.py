"""Refine 17 harbor appearance assets for 22 actors without altering sources or pivots.

Blender 5: -b --factory-startup --disable-autoexec --python FILE -- SOURCE OUT [KEY ...]
Synthetic visual edits only. Original UVs/material slots and warehouse passage controls remain.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector


def bounds(obj):
    return [Vector([fn(v.co[i] for v in obj.data.vertices) for i in range(3)]) for fn in (min, max)]


def smooth(t):
    t = max(0, min(1, t))
    return t*t*(3-2*t)


def slot(obj, name):
    for i, mat in enumerate(obj.data.materials):
        if mat.name == name:
            return i
    mat = bpy.data.materials.new(name)
    obj.data.materials.append(mat)
    return len(obj.data.materials)-1


def bm_edit(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    return bm


def finish(obj, bm):
    # Fresh faces otherwise have zero UV/black vertex colors, which would turn
    # reused harbor Roof/Timber materials black despite a successful import.
    colors = list(bm.loops.layers.color.values())+list(bm.loops.layers.float_color.values())
    uv_layers = list(bm.loops.layers.uv.values())
    for face in bm.faces:
        name = obj.data.materials[face.material_index].name
        if name not in ('RoofRemnant','BrokenTimber','MetalEdge'):
            continue
        tint = (.38,.45,.43,1) if name=='RoofRemnant' else (.44,.32,.20,1)
        if name=='MetalEdge':tint=(.32,.33,.30,1)
        axis=max(range(3),key=lambda i:abs(face.normal[i]))
        a,b=((1,2),(0,2),(0,1))[axis]
        for loop in face.loops:
            for layer in colors:loop[layer]=tint
            for layer in uv_layers:loop[layer].uv=(loop.vert.co[a]/2,loop.vert.co[b]/2)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def refine(bm, predicate, step):
    for _ in range(3):
        edges = [e for e in bm.edges if e.calc_length()>step and predicate((e.verts[0].co+e.verts[1].co)*.5)]
        if not edges:
            break
        bmesh.ops.subdivide_edges(bm,edges=edges,cuts=2,use_grid_fill=True)


def rim(bm, edges, material, offset):
    if not edges:
        return 0
    geom = bmesh.ops.extrude_edge_only(bm,edges=edges)['geom']
    for item in geom:
        if isinstance(item,bmesh.types.BMVert):
            item.co += Vector(offset)
        elif isinstance(item,bmesh.types.BMFace):
            item.material_index = material
    return len(edges)


def beam(bm, a, b, width, depth, material):
    a,b=Vector(a),Vector(b)
    z=(b-a).normalized()
    x=z.cross(Vector((0,0,1)) if abs(z.z)<.9 else Vector((0,1,0))).normalized()*width/2
    y=z.cross(x.normalized())*depth/2
    verts=[bm.verts.new(p+sx*x+sy*y) for p in (a,b) for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1))]
    for ids in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
        f=bm.faces.new([verts[i] for i in ids]); f.material_index=material


def folded_sheet(bm, x, y, z, width, length, material, angle, lift):
    """Connected corrugated remnant, three wide unequal creases rather than spikes."""
    rows,cols=18,20
    verts={}
    for i in range(cols+1):
        for j in range(rows+1):
            u,v=i/cols,j/rows
            dx=(u-.5)*width
            dy=v*length*(1+.055*math.sin(u*17))
            dz=.018*math.cos(u*math.tau*9)+lift*smooth((v-.30)/.70)
            dz+=lift*.19*math.sin(u*7)*smooth(v)
            c,s=math.cos(angle),math.sin(angle)
            verts[i,j]=bm.verts.new((x+dx*c-dy*s,y+dx*s+dy*c,z+dz))
    for i in range(cols):
        for j in range(rows):
            f=bm.faces.new([verts[k] for k in ((i,j),(i+1,j),(i+1,j+1),(i,j+1))]);f.material_index=material


def roof(obj, severe, variant, protected=False):
    roof_slot=slot(obj,'Roof')
    bm=bm_edit(obj)
    # Only the coating panels: never move Paint steel purlins, Timber, floor or walls.
    if protected:
        refine(bm,lambda p: p.z>8 and p.y>1.0, .27)
    else:
        refine(bm,lambda p: p.z>8 and p.y<-.3, .27)
    moved=0
    for v in bm.verts:
        if not any(f.material_index==roof_slot for f in v.link_faces) or v.co.z<8:
            continue
        x,y,z=v.co
        if protected:
            # Cosmetic change to the opposite retained slope only. Existing opening
            # and crossing/cleared purlins stay byte-for-byte in local geometry.
            weight=math.exp(-((x+6.3)/2.6)**4)*smooth((y-.8)/3.4)
            v.co.z += .17*weight*math.sin(x*1.8+y*.35)
        else:
            weight=math.exp(-((x-(variant-1.5)*2.0)/10)**4)*smooth((-y-.8)/4)
            v.co.z += weight*(.16*math.sin(x*.9+variant)+.09*math.sin(y*1.7+x*.3))
            v.co.y += weight*.11*math.sin(x*1.3+variant)
        moved+=1
    if severe:
        # Remnants stay on existing cut panel ends, outside the clear interior bay.
        w=(bounds(obj)[1].x*2-1.2)/6
        missing={1:((-1,1),(-1,2),(-1,3),(-1,4),(1,2),(1,3)),
                 2:((1,0),(1,1),(1,2),(1,3),(-1,1)),
                 3:((-1,3),(-1,4),(-1,5),(1,3),(1,4),(1,5)),
                 4:((-1,1),(-1,2),(1,0),(1,1),(1,2))}[variant]
        timber=slot(obj,'BrokenTimber'); rem=slot(obj,'RoofRemnant')
        for n,(side,j) in enumerate(missing):
            x=-w*2.5+j*w
            at_ridge=n%2==0
            target=Vector((x+w*.34,side*(1.1 if at_ridge else 8.0),14 if at_ridge else 11.5))
            # Anchor to an actual retained steel stub, not an estimated roof plane.
            paint=next(i for i,m in enumerate(obj.data.materials) if m.name=='Paint')
            retained=[v for v in bm.verts if v.co.z>8 and abs(v.co.x-target.x)<w*.85
                      and v.co.y*side>0 and any(f.material_index==paint for f in v.link_faces)]
            assert retained,(variant,side,j,'no retained roof support')
            anchor=min(retained,key=lambda v:(v.co-target).length).co.copy()
            x,y,z=anchor.x,anchor.y,anchor.z+.025
            direction = side if at_ridge else -side
            width=w*(.32+.07*(n%3))
            folded_sheet(bm,x,y,z,width,1.0+.28*(n%3),rem,
                         math.pi if direction<0 else 0, .48 if n%2 else -.30)
            beam(bm,(x-width*.5,y,z-.065),(x+width*.5,y,z-.065),.13,.16,timber)
            beam(bm,anchor,(x+.10,y+direction*.75,z-.30),.13,.16,timber)
    finish(obj,bm)
    return dict(modified_vertices=moved,protected_passage=protected,roof_remnants=len(missing) if severe else 0)


def awning(obj):
    bm=bm_edit(obj)
    # Preserve the undamaged shop; fold only the already hanging end of the canopy.
    test=lambda p:p.x>2.1 and p.y<-4.35 and .95<p.z<2.8
    refine(bm,test,.075)
    moved=0
    for v in bm.verts:
        p=v.co
        if not test(p):continue
        w=smooth((p.x-2.3)/3.5)*smooth((-p.y-4.35)/.7)
        p.z-=.24*w*(.6+.4*math.cos(p.x*1.6))
        p.y+=.13*w*math.sin(p.x*2.4)
        p.x+=.075*w*math.sin(p.y*5)
        moved+=1
    finish(obj,bm)
    return dict(modified_vertices=moved,scope='hanging awning only')


def hull(obj, severe, seam_fraction=None):
    low,high=bounds(obj); size=high-low
    seam=low.x+size.x*(seam_fraction or .30)
    metal=slot(obj,'MetalEdge')
    bm=bm_edit(obj)
    if severe:
        region=lambda p:abs(p.x-seam)<size.x*.12 and p.z>.10 and p.z<size.z*.80
        refine(bm,region,min(.18,size.x*.015))
        # Rejoin coincident geometry locally, retaining per-loop UVs, so an actual
        # fracture edge can be distinguished from source material seams.
        local=[v for v in bm.verts if region(v.co)]
        bmesh.ops.remove_doubles(bm,verts=local,dist=.000015)
        moved=0
        for v in bm.verts:
            x,y,z=v.co
            w=math.exp(-((x-seam)/(size.x*.068))**4)*smooth(z/(size.z*.08))
            if not w:continue
            v.co.x+=w*size.x*.009*(math.sin(y*3.7+z*1.1)+.30*math.sin(z*7.3-y))
            v.co.y+=w*size.y*.022*math.sin(z*1.4+y*1.2)
            v.co.z+=w*size.z*.025*math.sin(y*2.4+z*.7)
            moved+=w>.02
        edges=[e for e in bm.edges if e.is_boundary and all(region(v.co) for v in e.verts)]
        edge_count=rim(bm,edges,metal,(0,0,-min(.05,size.z*.009)))
    else:
        refine(bm,lambda p:abs(p.x-seam)<size.x*.20 and p.y>size.y*.12 and p.z<size.z*.72,.12)
        moved=0
        for v in bm.verts:
            x,y,z=v.co
            w=math.exp(-((x-seam)/(size.x*.14))**4)*smooth((y-size.y*.09)/(size.y*.24))
            w*=math.exp(-((z/size.z-.33)/.30)**4)
            v.co.y-=size.y*.047*w
            v.co.z+=size.z*.023*w*math.sin((x-seam)/size.x*31+z*.8)
            moved+=w>.02
        edge_count=0
    finish(obj,bm)
    return dict(modified_vertices=moved,thickened_edges=edge_count,scope='existing seam and adjacent plating' if severe else 'local side dent and crease')


def cabin(obj, family, severe, vessel=False):
    low,high=bounds(obj); size=high-low
    metal=slot(obj,'MetalEdge')
    bm=bm_edit(obj)
    if vessel:
        center=-size.x*.09
        z0=size.z*.40
        rx=size.x*.20; ry=size.y*.45
    else:
        center=0 if family=='pickup-truck' else -.10*size.x
        z0=size.z*(.53 if severe else .65)
        rx=size.x*(.22 if severe else .16);ry=size.y*.38
    region=lambda p:abs(p.x-center)<rx*1.6 and abs(p.y)<ry*1.5 and p.z>z0
    refine(bm,region,.16 if vessel else .055)
    moved=0
    for v in bm.verts:
        x,y,z=v.co
        if not region(v.co):continue
        u=(x-center)/rx; t=y/ry
        w=math.exp(-((u+.21*t)**4+t**4)*.55)*smooth((z-z0)/(size.z*.18))
        amplitude=size.z*(.055 if severe else .045)
        # Two unequal broad folds die out smoothly into the original surface.
        folds=.60*math.exp(-((u+.21+.46*t)/.19)**2)-.42*math.exp(-((u-.39-.30*t)/.24)**2)
        v.co.z+=w*amplitude*(folds-.35)
        v.co.y+=w*size.y*.018*math.sin(u*3+t)
        moved+=w>.02
    edges=[]
    if severe:
        local=[v for v in bm.verts if region(v.co)]
        bmesh.ops.remove_doubles(bm,verts=local,dist=.00001)
        # Thicken only true open fracture edges. Vehicle wheel/trim slots are
        # excluded and never distorted by this operation.
        main_slots={0} if family=='delivery-van' or vessel else {3}
        edges=[e for e in bm.edges if e.is_boundary and all(region(v.co) for v in e.verts)
               and any(f.material_index in main_slots for f in e.link_faces)]
        # Irregularity is shared across the whole rim, not a random tooth per face.
        for v in {v for e in edges for v in e.verts}:
            p=v.co
            p.z+=min(.08,size.z*.027)*math.sin(p.x*8.1+p.y*5.2)
            p.x+=min(.035,size.x*.006)*math.sin(p.y*12.3)
        rim(bm,edges,metal,(0,0,-(.014 if not vessel else .045)))
    # The old cut crossed sparse roof triangles. Interpolate normals only on
    # retained painted sheet around that edit, never on glass, wheels or trim.
    painted={0} if family in ('delivery-van','dump-truck') or vessel else ({3} if family=='pickup-truck' else {4})
    if family=='delivery-van' and severe:
        # Weld coincident roof vertices before normal averaging. UV seams stay
        # per-loop; no coordinates move and the existing opening stays open.
        bmesh.ops.remove_doubles(bm,verts=[v for v in bm.verts if v.co.z>z0
            and any(f.material_index in painted for f in v.link_faces)],dist=.00001)
    for face in bm.faces:
        upper_van=family=='delivery-van' and severe and face.calc_center_median().z>z0
        if face.material_index in painted and (upper_van or region(face.calc_center_median())):
            face.smooth=True
    finish(obj,bm)
    return dict(modified_vertices=moved,thickened_edges=len(edges),scope='upper body folds; original wheels and pivot retained')


def build(source,out,selected):
    out.mkdir(parents=True,exist_ok=True)
    specs=[
        ('Awning','streets/ShopFishMarket.fbx','/Game/CoastalHarbor/StreetArchitecture/ShopFishMarket',['Building_071','Building_085'],'awning',{}),
        ('ShedMinor','terrain/ShedTornRoof.fbx','/Game/CoastalHarbor/Meshes/ShedTornRoof',['Building_095'],'roof',dict(severe=False,variant=0,protected=True)),
        ('ShedPassable','terrain/ShedTornRoof_Passable.fbx','/Game/CoastalHarbor/Meshes/ShedTornRoof_Passable',['Building_098'],'roof',dict(severe=False,variant=0,protected=True)),
    ]
    for i,t in enumerate(('Building_100','Building_101','Building_104','Building_106'),1):
        name='ShedRoofCollapse'+str(i)
        specs.append((name,'ResearchRoster/'+name+'.fbx','/Game/CoastalHarbor/ResearchRoster/'+name,[t],'roof',dict(severe=True,variant=i)))
    for key,family,targets in [('SkiffMinor','skiff',['Vessel_002','Vessel_037']),('SpeedboatMinor','speedboat',['Vessel_026']),('TugMinor','tugboat',['Vessel_035'])]:
        name=family.replace('-','_')+'_Storm'
        file='library/'+family+'/'+name+'.fbx';asset='/Game/CoastalHarbor/Library/'+family.replace('-','_')+'/'+name
        if key=='TugMinor':file='StormAftermath/TugBentMast.fbx';asset='/Game/CoastalHarbor/StormAftermath/TugBentMast'
        specs.append((key,file,asset,targets,'hull',dict(severe=False)))
    for key,family,name,target,seam in [('SkiffMajor','skiff','SkiffSplitHull','Vessel_034',.72),('TugMajor','tugboat','TugSplitHull','Vessel_038',.24)]:
        specs.append((key,'ResearchRoster/'+name+'.fbx','/Game/CoastalHarbor/ResearchRoster/'+name,[target],'hull',dict(severe=True,seam_fraction=seam)))
    for key,family,name,target in [('TrawlerMajor','fishing-trawler','TrawlerCrushedWheelhouse','Vessel_032'),('TugCabinMajor','tugboat','TugCrushedWheelhouse','Vessel_027'),('VanMajor','delivery-van','VanCrushedCabin','Vehicle_071'),('PickupMajor','pickup-truck','PickupCrushedCabin','Vehicle_090')]:
        specs.append((key,'ResearchRoster/'+name+'.fbx','/Game/CoastalHarbor/ResearchRoster/'+name,[target],'cabin',dict(family=family,severe=True,vessel=key.startswith(('Trawler','Tug')))))
    for key,family,targets in [('SedanMinor','family-sedan',['Vehicle_002','Vehicle_017']),('VanMinor','delivery-van',['Vehicle_069','Vehicle_084']),('DumpMajor','dump-truck',['Vehicle_092','Vehicle_099'])]:
        name=family.replace('-','_')+'_Storm'
        specs.append((key,'library/'+family+'/'+name+'.fbx','/Game/CoastalHarbor/Library/'+family.replace('-','_')+'/'+name,targets,'cabin',dict(family=family,severe=False)))
    # Installed passage-control meshes differ from these older source FBXs.
    # Keep both warehouse controls untouched in UE; do not regenerate substitutes.
    specs=[spec for spec in specs if spec[0] not in ('ShedMinor','ShedPassable')]
    records=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').exists() else []
    records=[r for r in records if r['name'] not in ('HarborRefined_ShedMinor','HarborRefined_ShedPassable')]
    for key,file,asset,targets,kind,params in specs:
        if selected and key not in selected:continue
        name='HarborRefined_'+key
        bpy.ops.wm.read_factory_settings(use_empty=True)
        path=source/file;assert path.exists(),path
        bpy.ops.import_scene.fbx(filepath=str(path),use_anim=False)
        obj,=[o for o in bpy.context.scene.objects if o.type=='MESH']
        obj.data.transform(obj.matrix_world);obj.matrix_world=Matrix.Identity(4);obj.name=name
        original=bounds(obj)
        evidence=globals()[kind](obj,**params)
        assert obj.data.uv_layers and all(math.isfinite(c) for v in obj.data.vertices for c in v.co)
        new=bounds(obj)
        assert abs(original[0].z-new[0].z)<.01,(key,original,new)
        bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
        bpy.ops.export_scene.fbx(filepath=str(out/(name+'.fbx')),use_selection=True,axis_forward='-Y',axis_up='Z',object_types={'MESH'},bake_anim=False,mesh_smooth_type='FACE',colors_type='SRGB')
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(out/(name+'.blend')))
        row=dict(name=name,source_asset=asset,target_ids=targets,evidence=evidence,
                 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),original_bounds_m=[list(v) for v in original],bounds_m=[list(v) for v in new],
                 vertices=len(obj.data.vertices),faces=len(obj.data.polygons),uv_layers=len(obj.data.uv_layers),materials=[m.name for m in obj.data.materials])
        records=[r for r in records if r['name']!=name]+[row]
        temp=out/'manifest.tmp';temp.write_text(json.dumps(records,indent=2));temp.replace(out/'manifest.json')
        print('HARBOR_REFINED',key,evidence,flush=True)
    if not selected:
        assert len(records)==17 and sum(len(r['target_ids']) for r in records)==22


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    build(Path(args[0]),Path(args[1]),args[2:])
