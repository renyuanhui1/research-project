"""Measure generated eave damage from cold-imported FBX, not design intervals.

Run with Blender --factory-startup --disable-autoexec. A damaged strip means
missing or displaced roof covering, not a flight-clearance claim. Metal supports
remain in the recorded physical first hits and are not counted as roof covering.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(root):
    manifest_path=root/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    result=[]
    step=.1
    for row in manifest['assets']:
        if row['kind']!='hangar':
            continue
        fbx=root/row['fbx']
        assert sha(fbx)==row['fbx_sha256']
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(fbx),use_anim=False)
        obj=next(o for o in bpy.context.scene.objects if o.type=='MESH')
        mesh=obj.data;mesh.calc_loop_triangles()
        vertices=[obj.matrix_world@v.co for v in mesh.vertices]
        triangles=[tuple(t.vertices) for t in mesh.loop_triangles]
        double_tree=BVHTree.FromPolygons(vertices,triangles,all_triangles=True)
        def upward(v,t):
            a,b,c=[v[k] for k in t.vertices]
            return (b-a).cross(c-a).z>0
        physical_triangles=[t for t in mesh.loop_triangles if upward(vertices,t)]
        tree=BVHTree.FromPolygons(vertices,[tuple(t.vertices) for t in physical_triangles],all_triangles=True)
        roof_triangles=[tuple(t.vertices) for t in physical_triangles if obj.material_slots[t.material_index].name in ('RoofInner','RoofOuter')]
        roof_tree=BVHTree.FromPolygons(vertices,roof_triangles,all_triangles=True)
        bpy.ops.import_scene.fbx(filepath=row['source_fbx'],use_anim=False)
        source=next(o for o in bpy.context.scene.objects if o.type=='MESH' and o!=obj)
        source.data.calc_loop_triangles()
        source_vertices=[source.matrix_world@v.co for v in source.data.vertices]
        source_triangles=[tuple(t.vertices) for t in source.data.loop_triangles if upward(source_vertices,t) and any(token in source.material_slots[t.material_index].name for token in ('dach_01','metal_04'))]
        intact_tree=BVHTree.FromPolygons(source_vertices,source_triangles,all_triangles=True)
        sy=row['actor_scale'][1];sz=row['actor_scale'][2]
        samples=[]
        for i in range(math.ceil(row['eave_length_m']/step)):
            s=min((i+.5)*step,row['eave_length_m'])
            y=row['reference_s0_blender_y_m']-s/sy
            hits=[]
            for x in (-50.,-44.,-36.):
                p,normal,index,_=tree.ray_cast(Vector((x,y,50)),Vector((0,0,-1)),60)
                slot=obj.material_slots[physical_triangles[index].material_index].name if p else None
                double,_,_,_=double_tree.ray_cast(Vector((x,y,50)),Vector((0,0,-1)),60)
                base,_,_,_=intact_tree.ray_cast(Vector((x,y,50)),Vector((0,0,-1)),60)
                roof,_,_,_=roof_tree.ray_cast(Vector((x,y,50)),Vector((0,0,-1)),60)
                expected=base.z*sz if base else None
                displaced=base is not None and (roof is None or abs(roof.z*sz-expected)>.12)
                hits.append(dict(x_blender_m=x,first_hit_z_world_m=p.z*sz if p else None,
                    material_slot=slot,double_sided_first_hit_z_world_m=double.z*sz if double else None,
                    reference_roof_z_world_m=expected,roof_hit_z_world_m=roof.z*sz if roof else None,
                    roof_cover_missing_or_displaced=displaced))
            samples.append(dict(s_m=s,damaged=sum(h['roof_cover_missing_or_displaced'] for h in hits)>=2,hits=hits))
        state='damaged' if samples[0]['damaged'] else 'intact';start=0;segments=[]
        for i,sample in enumerate(samples[1:],1):
            current='damaged' if sample['damaged'] else 'intact'
            if current!=state:
                end=round(i*step,6)
                segments.append(dict(state=state,s_start_m=start,s_end_m=end))
                start=end;state=current
        segments.append(dict(state=state,s_start_m=start,s_end_m=row['eave_length_m']))
        damage=[[s['s_start_m'],s['s_end_m']] for s in segments if s['state']=='damaged']
        assert damage,(row['name'],'No measured damage')
        result.append(dict(name=row['name'],fbx_sha256=row['fbx_sha256'],
            design_intervals_m=row['damage_intervals_m'],damage_intervals_m=damage,segments=segments,
            sample_spacing_m=step,interval_endpoint_resolution_m=step,
            definition='majority of 3 vertical front-facing roof-only rays at Blender x=-50,-44,-36 m: intact source roof exists but generated roof is absent or displaced >0.12 world m; front-facing physical hits including supports and double-sided diagnostic hits are retained separately',
            samples=samples))
        print('MEASURED_LINE',row['name'],damage,flush=True)
    return dict(manifest_sha256=sha(manifest_path),assets=result,flight_validated=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    output=args.source/'measured-eave-profiles.json'
    assert not output.exists()
    output.write_text(json.dumps(measure(args.source),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
