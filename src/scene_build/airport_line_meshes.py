"""Blender generation of independent task-3 runway and hangar assets.

No original Actor or mesh is changed. Runway damage lies above the existing
surface: the bowl is lower than its raised rim, not excavated below the map.
Hangar copies preserve source UVs and material assignments on retained faces;
new torn edges and supports use a separate neutral-metal slot.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

HANGAR_SLOTS=('RoofInner','Glass','MetalStructure','RoofOuter','Wall')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def export(obj,out,name):
    bpy.ops.object.select_all(action='DESELECT');obj.select_set(True)
    bpy.context.view_layer.objects.active=obj;obj.name=name
    blend=out/(name+'.blend');fbx=out/(name+'.fbx')
    assert not blend.exists() and not fbx.exists(),name
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    bpy.ops.export_scene.fbx(filepath=str(fbx),use_selection=True,object_types={'MESH'},
        axis_forward='-Y',axis_up='Z',add_leaf_bones=False,bake_anim=False,path_mode='STRIP')
    obj.data.calc_loop_triangles()
    points=[obj.matrix_world@v.co for v in obj.data.vertices]
    return dict(name=name,fbx=fbx.name,fbx_sha256=sha(fbx),blend=blend.name,blend_sha256=sha(blend),
        vertices=len(points),triangles=len(obj.data.loop_triangles),
        local_min_m=[min(p[i] for p in points) for i in range(3)],
        local_max_m=[max(p[i] for p in points) for i in range(3)],
        material_slots=[s.name for s in obj.material_slots],uv_layers=list(obj.data.uv_layers.keys()))


def runway(out,name,length,width,height,seed):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng=random.Random(seed);vertices=[];faces=[];slots=[]
    sectors=61
    phase=rng.random()*math.tau
    perturb=[1+.13*math.sin(k*math.tau/sectors*3+phase)+.075*math.sin(k*math.tau/sectors*7-.4)+rng.uniform(-.025,.025) for k in range(sectors)]
    # Raised islands interrupt the lip. This is surface upheaval rather than a
    # rotationally symmetric crater; the original ground is never excavated.
    rings=(.025,.23,.48,.67,.79,.90,1.)
    peaks=(.55,2.6,4.7)
    angular_height=[]
    for k in range(sectors):
        theta=k*math.tau/sectors
        strength=max(math.exp(-(math.atan2(math.sin(theta-p-phase),math.cos(theta-p-phase))/.47)**2) for p in peaks)
        angular_height.append(.06+.94*strength)
    for ring,radius in enumerate(rings):
        for k in range(sectors):
            theta=k*math.tau/sectors
            radial=radius*(1+.08*math.sin(theta*5+ring)) if ring not in (0,len(rings)-1) else radius
            shift=.10*math.sin(theta*2+phase)*(1-radius)
            if ring<3:z=.015+.018*(.5+.5*math.sin(theta*5+ring))
            elif ring==3:z=height*angular_height[k]*.43
            elif ring==4:z=height*angular_height[k]
            elif ring==5:z=height*angular_height[k]*.28
            else:z=.008
            vertices.append((math.cos(theta)*width*.5*radial*perturb[k]+shift,
                math.sin(theta)*length*.5*radial*perturb[k],max(.008,z)))
    # Keep the lip topology but triangulate the floor from scattered 2-D
    # points. A single exposed material avoids alternating radial wedges.
    boundary=[Vector((vertices[2*sectors+k][0],vertices[2*sectors+k][1])) for k in range(sectors)]
    planar=list(boundary)
    for x_index in range(-9,10):
        for y_index in range(-13,14):
            x=(x_index+rng.uniform(-.3,.3))*width/40
            y=(y_index+rng.uniform(-.3,.3))*length/56
            if (x/(width*.5*.38))**2+(y/(length*.5*.38))**2<1:planar.append(Vector((x,y)))
    points,_,tris,_,_,_=delaunay_2d_cdt(planar,
        [(k,(k+1)%sectors) for k in range(sectors)],
        [tuple(range(sectors))],1,1e-6)
    floor_start=len(vertices)
    vertices.extend((p.x,p.y,.028) for p in points)
    for tri in tris:
        faces.append(tuple(floor_start+k for k in tri));slots.append(1)
    # Match the lip's inner boundary to the same floor elevation.
    for k in range(sectors):
        x,y,_=vertices[2*sectors+k];vertices[2*sectors+k]=(x,y,.028)
    for j in range(2,len(rings)-1):
        for k in range(sectors):
            a=j*sectors+k;b=j*sectors+(k+1)%sectors;c=b+sectors;d=a+sectors
            faces.extend(((a,c,b),(a,d,c)))
            slots.extend((1 if j==2 else 0,1 if j==2 else 0))
    # Scattered low irregular fragments: local shapes, not repetitive cubes.
    for i in range(34 if height>.3 else 19):
        theta=rng.random()*math.tau;radius=rng.uniform(.6,1.13)
        cx=math.cos(theta)*width*.5*radius;cy=math.sin(theta)*length*.5*radius
        w=rng.uniform(.12,.34);l=rng.uniform(.17,.55)
        # Keep debris outside the bowl so it cannot cover the measured floor.
        radius=rng.uniform(1.04,1.22)
        cx=math.cos(theta)*width*.5*radius;cy=math.sin(theta)*length*.5*radius
        base=.008;h=rng.uniform(.035,.11) if height<.3 else rng.uniform(.07,.19)
        angle=rng.random()*math.tau;n=5;start=len(vertices)
        outline=[]
        for k in range(n):
            t=angle+k*math.tau/n
            outline.append((cx+math.cos(t)*w,cy+math.sin(t)*l))
        for z in (base,base+h):
            for x,y in outline:vertices.append((x,y,z+rng.uniform(0,.018)))
        faces.append(tuple(start+n+k for k in range(n)));slots.append(2)
        for k in range(n):faces.append((start+k,start+(k+1)%n,start+n+(k+1)%n,start+n+k));slots.append(2)
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj)
    for material_name in ('WeatheredAsphalt','ExposedAggregate','ConcreteFragments'):
        mesh.materials.append(bpy.data.materials.new(material_name))
    uv=mesh.uv_layers.new(name='UVMap')
    for face,index in zip(mesh.polygons,slots):
        face.material_index=index
        for li in face.loop_indices:
            p=mesh.vertices[mesh.loops[li].vertex_index].co;uv.data[li].uv=(p.x*.4,p.y*.4)
    row=export(obj,out,name)
    row.update(kind='runway',design_length_m=length,design_width_m=width,design_rim_height_m=height,
        minimum_surface_above_existing_ground_m=.008,relative_bowl_only=True,
        does_not_cut_original_ground=True)
    return row


def hangar(source,out,name,intervals,length):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    initial=sha(source)
    bpy.ops.import_scene.fbx(filepath=str(source),use_anim=False)
    objects=[o for o in bpy.context.scene.objects if o.type=='MESH'];assert len(objects)==1
    obj=objects[0];mesh=obj.data
    bpy.ops.object.select_all(action='DESELECT');obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    bpy.ops.object.transform_apply(location=False,rotation=True,scale=True)
    assert len(obj.material_slots)==5
    # The diagnostic source must carry unique real material names. UE FBX
    # export can reorder sections; duplicate WorldGrid names lose that mapping.
    aliases={'dach_01':'RoofInner','glass_03':'Glass','metal_03':'MetalStructure',
        'metal_04':'RoofOuter','wellblech':'Wall'}
    for slot in obj.material_slots:
        matches=[label for token,label in aliases.items() if token in slot.name]
        assert len(matches)==1,('Unmapped source material',slot.name)
        slot.material=bpy.data.materials.new(matches[0])
    # The uniquely materialized source shows dach_01 carries the broad sloped
    # roof. Semantic aliases are not evidence of section location.
    roof_slot=next(i for i,s in enumerate(obj.material_slots) if s.name=='RoofInner')
    assert len(mesh.uv_layers)>0
    lo=[min((obj.matrix_world@v.co)[i] for v in mesh.vertices) for i in range(3)]
    hi=[max((obj.matrix_world@v.co)[i] for v in mesh.vertices) for i in range(3)]
    sy=length/(hi[1]-lo[1]);sx=.38;sz=.48
    # Damage interval uses UE local +Y, hence Blender -Y. Source y max is s=0.
    local_intervals=[(hi[1]-b/sy,hi[1]-a/sy) for a,b in intervals]
    # Freeze the exact source triangulation before bisecting non-planar quads.
    mesh.calc_loop_triangles()
    source_uv=mesh.uv_layers[0]
    frozen=bpy.data.meshes.new(name+'_SourceTriangles')
    frozen.from_pydata([tuple(v.co) for v in mesh.vertices],[],[tuple(t.vertices) for t in mesh.loop_triangles])
    for material in mesh.materials:frozen.materials.append(material)
    frozen_uv=frozen.uv_layers.new(name='UVMap')
    for polygon,triangle in zip(frozen.polygons,mesh.loop_triangles):
        polygon.material_index=triangle.material_index
        for li,source_li in zip(polygon.loop_indices,triangle.loops):frozen_uv.data[li].uv=source_uv.data[source_li].uv
    obj.data=frozen;mesh=frozen
    bm=bmesh.new();bm.from_mesh(mesh)
    # Guard planes limit boundary deformation to a 1.2-metre strip, not an
    # entire long retained triangle extending across the building.
    for y in [q for pair in local_intervals for end in pair for q in (end-1.2/sy,end,end+1.2/sy)]:
        bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
            plane_co=(0,y,0),plane_no=(0,1,0),dist=.00001)
    for x in (-30,-30+2.5/sx):
        bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
            plane_co=(x,0,0),plane_no=(1,0,0),dist=.00001)
    damaged=[f for f in bm.faces if f.calc_center_median().x<-30 and f.calc_center_median().z>24
        and any(a-.0001<f.calc_center_median().y<b+.0001 for a,b in local_intervals)]
    removed=len(damaged);assert removed>0,(name,intervals)
    bmesh.ops.delete(bm,geom=damaged,context='FACES')
    # Subdivide only the new open boundary, not the whole preserved roof.
    cut_edges=[]
    for edge in bm.edges:
        if not edge.is_boundary or any(v.co.z<24 or v.co.x>-29.999 for v in edge.verts):continue
        same_end=any(all(abs(v.co.y-y)<.0002 for v in edge.verts)
            for pair in local_intervals for y in pair)
        same_inner=all(abs(v.co.x+30)<.0002 for v in edge.verts) and any(
            a-.001<(edge.verts[0].co.y+edge.verts[1].co.y)/2<b+.001 for a,b in local_intervals)
        if same_end or same_inner:cut_edges.append(edge)
    assert cut_edges
    bmesh.ops.subdivide_edges(bm,edges=cut_edges,cuts=15,use_grid_fill=False)
    # Save the actual roof hinge vertices before moving the cut boundary.
    hinges=[]
    for a,b in local_intervals:
        vertices={v for e in bm.edges if e.is_boundary and len(e.link_faces)==1
            and e.link_faces[0].material_index==roof_slot
            and all(abs(v.co.y-a)<.0002 and v.co.z>24 for v in e.verts)
            for v in e.verts if v.co.x<-36}
        hinges.append(sorted(vertices,key=lambda v:v.co.x))
        assert len(hinges[-1])>=4,(name,'No subdivided roof hinge')
    for vertex in bm.verts:
        p=vertex.co
        if p.z<24 or p.x>-29.999:continue
        old_y=p.y
        for a,b in local_intervals:
            for edge_y in (a,b):
                if abs(old_y-edge_y)<.0002:
                    p.y+=(.42*math.sin(p.x*1.31+edge_y)+.19*math.sin(p.x*3.7+.8))/sy
                    p.z+=(.11+.17*math.sin(p.x*2.13+edge_y))/sz
        if abs(p.x+30)<.0002 and any(a-.001<=old_y<=b+.001 for a,b in local_intervals):
            p.x+=(1.2*math.sin(old_y*1.13)+.55*math.sin(old_y*3.71))/sx
            p.z+=(.09+.12*math.sin(old_y*2.39))/sz
    bm.verts.index_update()
    hinge_indices=[[v.index for v in vertices] for vertices in hinges]
    bm.to_mesh(mesh);bm.free();mesh.update()
    # A sixth slot is used only on new exposed metal and supports. Original
    # blue trim remains in its original slot and is never globally recolored.
    mesh.materials.append(bpy.data.materials.new('TornMetal'))
    torn_slot=len(mesh.materials)-1
    # New sheets reuse the actual boundary vertex indices at their hinge.
    verts=[tuple(v.co) for v in mesh.vertices]
    faces=[tuple(p.vertices) for p in mesh.polygons]
    mat=[p.material_index for p in mesh.polygons]
    uv_per_face=[[tuple(mesh.uv_layers[0].data[i].uv) for i in p.loop_indices] for p in mesh.polygons]
    def support_beam(a,b,width,depth):
        a,b=Vector(a),Vector(b);axis=(b-a).normalized()
        side=axis.cross(Vector((0,0,1))).normalized()*width/2
        up=axis.cross(side.normalized())*depth/2
        start=len(verts)
        verts.extend(tuple(p+sx*side+sy*up) for p in (a,b) for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1)))
        material=torn_slot
        for indices in ((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            face=tuple(start+i for i in indices);faces.append(face);mat.append(material)
            uv_per_face.append([(verts[k][0]/3,verts[k][1]/3) for k in face])
    for (a,b),hinge in zip(local_intervals,hinge_indices):
        for fraction in (.39,.76):
            y=a+(b-a)*fraction
            support_beam((-52.7,y,35.05826+.17633*-52.7-.42),
                (-28.5,y+.18/sy,35.05826+.17633*-28.5-.42),.22,.32)
        strips=[hinge];ny=8
        for j in range(1,ny+1):
            u=j/ny;strip=[]
            for i,index in enumerate(hinge):
                x,y,z=verts[index]
                span=min(1.6/sy,(b-a)*.24)
                width_factor=.68+.27*math.sin(i*.57+.3)**2
                strip.append(len(verts))
                verts.append((x,y+span*u*width_factor,z+3.1*u*u+.14*math.sin(i*1.7)*u))
            strips.append(strip)
        for j in range(ny):
            for i in range(len(hinge)-1):
                ids=(strips[j][i],strips[j][i+1],strips[j+1][i+1],strips[j+1][i])
                faces.append(ids);mat.append(roof_slot)
                uv_per_face.append([(verts[k][0]/5,verts[k][1]/5) for k in ids])
        # Narrow underside along the torn free edge, not a dark cover polygon.
        for i in range(len(hinge)-1):
            left,right=strips[-1][i:i+2];lower=[]
            for index in (right,left):
                x,y,z=verts[index];lower.append(len(verts));verts.append((x,y,z-.045/sz))
            ids=(left,right,*lower);faces.append(ids);mat.append(torn_slot)
            uv_per_face.append([(verts[k][0]/3,verts[k][1]/3) for k in ids])
    replacement=bpy.data.meshes.new(name);replacement.from_pydata(verts,[],faces);replacement.update()
    for slot in obj.material_slots:replacement.materials.append(slot.material)
    uv=replacement.uv_layers.new(name='UVMap')
    for polygon,index,coords in zip(replacement.polygons,mat,uv_per_face):
        polygon.material_index=index
        for li,coord in zip(polygon.loop_indices,coords):uv.data[li].uv=coord
    # Bake final triangulation as well as source triangulation. Otherwise UE
    # and Blender may split the newly warped cut-boundary n-gons differently.
    replacement.calc_loop_triangles()
    fixed=bpy.data.meshes.new(name+'_FixedTriangles')
    fixed.from_pydata([tuple(v.co) for v in replacement.vertices],[],
        [tuple(t.vertices) for t in replacement.loop_triangles])
    for material in replacement.materials:fixed.materials.append(material)
    fixed_uv=fixed.uv_layers.new(name='UVMap')
    for polygon,triangle in zip(fixed.polygons,replacement.loop_triangles):
        polygon.material_index=triangle.material_index
        for li,source_li in zip(polygon.loop_indices,triangle.loops):
            fixed_uv.data[li].uv=uv.data[source_li].uv
    fixed.update();obj.data=fixed
    row=export(obj,out,name)
    row.update(kind='hangar',source_fbx=str(source),source_sha256=initial,
        actor_scale=[sx,sy,sz],eave_length_m=length,
        damage_intervals_m=[list(p) for p in intervals],removed_faces=removed,
        reference_s0_blender_y_m=hi[1],eave_local_x_blender_m=-53.1,
        eave_height_world_m=(35.05826+.17633*-53.1)*sz,
        original_source_unchanged=sha(source)==initial)
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hangar-source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,L,W,H,seed in (('Runway_D1_Main',5.,3.3,.16,12),('Runway_D2_Main',8.,5.2,.54,31),
        ('Runway_D1_Heldout',4.5,3.,.18,42),('Runway_D2_Heldout',6.8,4.4,.49,57)):
        rows.append(runway(args.output,name,L,W,H,seed))
    rows.append(hangar(args.hangar_source,args.output,'Hangar_Line_Long',((25.,32.),(56.,64.)),80.))
    rows.append(hangar(args.hangar_source,args.output,'Hangar_Line_Gap_Damaged',((18.,26.),),60.))
    (args.output/'manifest.json').write_text(json.dumps(dict(assets=rows,physical_validation=False,
        flight_validated=False,original_actors_modified=False),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
