"""Blender: create independent collision candidates, never edit vessel render FBX.

Use planar dissolution, not convex wrapping: boundaries and open compartments stay
open. Validation compares deterministic exterior rays and bidirectional surface
samples against the actual source. These are geometry tests, not flight or FPS.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(obj):
    m=obj.data;m.calc_loop_triangles()
    v=[obj.matrix_world@p.co for p in m.vertices]
    t=[tuple(p.vertices) for p in m.loop_triangles]
    return v,t,BVHTree.FromPolygons(v,t,all_triangles=True)


def compare(source,candidate):
    sv,st,sb=source;cv,ct,cb=candidate
    low=Vector([min(v[i] for v in sv) for i in range(3)])
    high=Vector([max(v[i] for v in sv) for i in range(3)])
    differences=[];hit_mismatches=0;ray_count=0
    for axis in range(3):
        a,b=[i for i in range(3) if i!=axis]
        for sign in (-1,1):
            direction=Vector((0,0,0));direction[axis]=sign
            for i in range(71):
                for j in range(37):
                    origin=(low+high)*.5
                    origin[axis]=low[axis]-2 if sign>0 else high[axis]+2
                    origin[a]=low[a]+(high[a]-low[a])*(i+.37)/71
                    origin[b]=low[b]+(high[b]-low[b])*(j+.61)/37
                    sh=sb.ray_cast(origin,direction,1000)[0]
                    ch=cb.ray_cast(origin,direction,1000)[0]
                    ray_count+=1
                    if (sh is None)!=(ch is None):hit_mismatches+=1
                    elif sh is not None:differences.append((sh-ch).length)
    rng=random.Random(20261202)
    nearest=[]
    for vertices,triangles,tree in ((sv,st,cb),(cv,ct,sb)):
        for tri in rng.sample(triangles,min(5000,len(triangles))):
            point=sum((vertices[k] for k in tri),Vector())/3
            result=tree.find_nearest(point)
            nearest.append(result[3] if result[0] is not None else 1000)
    differences.sort();nearest.sort()
    return dict(ray_count=ray_count,hit_mismatches=hit_mismatches,
        ray_distance_max_m=max(differences,default=0),
        ray_distance_p99_m=differences[int(.99*(len(differences)-1))] if differences else None,
        bidirectional_surface_sample_count=len(nearest),surface_distance_max_m=max(nearest,default=0),
        surface_distance_p99_m=nearest[int(.99*(len(nearest)-1))] if nearest else None)


def build(source,out,selected):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name in selected:
        path=source/(name+'.fbx');initial=sha(path)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(path),use_anim=False)
        objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
        assert len(objects)==1,(name,len(objects))
        obj=objects[0];bpy.context.view_layer.objects.active=obj;obj.select_set(True)
        source_geometry=geometry(obj)
        original=obj.data.copy()
        trials=[];accepted=None
        for angle in (.001,.01,.05,.1):
            obj.data=original.copy()
            modifier=obj.modifiers.new('Planar collision reduction','DECIMATE')
            modifier.decimate_type='DISSOLVE';modifier.angle_limit=math.radians(angle)
            modifier.use_dissolve_boundaries=False
            modifier.delimit={'MATERIAL','SHARP','SEAM'}
            bpy.ops.object.modifier_apply(modifier=modifier.name)
            candidate=geometry(obj)
            metrics=compare(source_geometry,candidate)
            reduction=1-len(candidate[1])/len(source_geometry[1])
            passed=(metrics['hit_mismatches']==0 and metrics['ray_distance_max_m']<=.04
                and metrics['surface_distance_max_m']<=.025 and reduction>=.35)
            trial=dict(angle_deg=angle,triangles=len(candidate[1]),reduction_fraction=reduction,
                passed=passed,**metrics);trials.append(trial)
            print('COLLISION_TRIAL',name,json.dumps(trial),flush=True)
            if passed:
                accepted=trial;break
        row=dict(source=str(path),source_sha256=initial,trials=trials,accepted=accepted is not None,
            render_mesh_unchanged=True,flight_validated=False,performance_validated=False)
        if accepted:
            obj.name='Collision_'+name
            output=out/(obj.name+'.fbx');assert not output.exists()
            bpy.ops.export_scene.fbx(filepath=str(output),use_selection=True,object_types={'MESH'},
                axis_forward='-Y',axis_up='Z',add_leaf_bones=False,bake_anim=False,
                use_mesh_modifiers=True,path_mode='STRIP',use_custom_props=False)
            row.update(fbx=output.name,fbx_sha256=sha(output),source_triangles=len(source_geometry[1]),
                collision_triangles=accepted['triangles'],geometry_validation=accepted)
        assert sha(path)==initial
        manifest.append(row)
        (out/'manifest.json').write_text(json.dumps(dict(method='boundary-preserving planar dissolve; no convex hull',assets=manifest),indent=2)+'\n',encoding='utf8')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('names',nargs='+')
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    build(args.source,args.output,args.names)
