"""Test and optionally apply a separate complex-collision mesh on a render copy.

Never mutate the original render mesh. Rendering/LOD/material data are duplicated
unchanged. Only Vessel_032 can reference the copy; all other Actors are frozen.
"""
import hashlib
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path
import unreal as u

BASE=Path(__file__).resolve().parent
CFG=json.loads((BASE/'collision-config.json').read_text(encoding='utf8'))
OUT=Path(CFG['results']);SOURCE=Path(CFG['source'])
ORIGINAL='/Game/CoastalHarbor/ModelRefinement/HarborRefined_TrawlerMajor'
DEST='/Game/CoastalHarbor/CollisionOptimized'
PROXY=DEST+'/Collision_Vessel_032'
COPY=DEST+'/SM_Trawler_RenderWithCollisionProxy'
ACTORS=u.get_editor_subsystem(u.EditorActorSubsystem)
EDITOR=u.get_editor_subsystem(u.UnrealEditorSubsystem)
LEVEL=u.get_editor_subsystem(u.LevelEditorSubsystem)
MESHES=u.get_editor_subsystem(u.StaticMeshEditorSubsystem)
TARGET='StaticMeshActor_1372'


def read(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def write(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def report(**kw):return dict(run_id=CFG['run_id'],pid=os.getpid(),**kw)
def asset(v):return v.get_path_name().split('.')[0] if v else None


def snapshot():
    rows={}
    for a in ACTORS.get_all_level_actors():
        components=[]
        for cls in (u.StaticMeshComponent,u.SkeletalMeshComponent):
            for c in a.get_components_by_class(cls):
                m=c.static_mesh if cls==u.StaticMeshComponent else c.get_skinned_asset()
                components.append(dict(name=c.get_name(),mesh=asset(m),materials=[asset(x) for x in c.get_materials()],collision=str(c.get_collision_enabled()),profile=str(c.get_collision_profile_name())))
        center,extent=a.get_actor_bounds(False)
        rows[a.get_name()]=dict(path=a.get_path_name(),label=a.get_actor_label(),tags=[str(t) for t in a.tags],folder=str(a.get_folder_path()),location=list(a.get_actor_location().to_tuple()),rotation=list(a.get_actor_rotation().to_tuple()),scale=list(a.get_actor_scale3d().to_tuple()),center_m=[k/100 for k in center.to_tuple()],extent_m=[k/100 for k in extent.to_tuple()],components=components)
    return rows


def fingerprint(mesh):
    box=mesh.get_bounding_box()
    return dict(min_cm=list(box.min.to_tuple()),max_cm=list(box.max.to_tuple()),
        vertices=MESHES.get_number_verts(mesh,0),lods=MESHES.get_lod_count(mesh),
        screen_sizes=list(MESHES.get_lod_screen_sizes(mesh)),
        slots=[dict(name=str(s.material_slot_name),material=asset(s.material_interface)) for s in mesh.static_materials],
        nanite_enabled=mesh.get_editor_property('nanite_settings').enabled)


def inventory():
    assert not (OUT/'scene-before.json').exists()
    state=snapshot();assert len(state)==1641
    catalog=json.loads((BASE/'harbor-before.json').read_text(encoding='utf8'));assert len(catalog['targets'])==36
    for row in catalog['targets']:assert state[row['actor']]['path']==row['actor_path']
    assert state[TARGET]['components'][0]['mesh']==ORIGINAL
    write('scene-before.json',state)
    write('inventory.json',report(actors=1641,targets=36,source=fingerprint(u.load_asset(ORIGINAL)),map_saved=False))


def diagnose():
    original=u.load_asset(ORIGINAL)
    path=DEST+'/DiagnosticRenderCopy'
    assert not u.EditorAssetLibrary.does_asset_exist(path)
    before=fingerprint(original)
    copy=u.EditorAssetLibrary.duplicate_asset(ORIGINAL,path);assert copy
    immediate=fingerprint(copy)
    copy.set_editor_property('complex_collision_mesh',u.load_asset(PROXY))
    copy.get_editor_property('body_setup').set_editor_property('collision_trace_flag',u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    configured=fingerprint(copy)
    write('diagnose.json',report(original_before=before,duplicate_immediate=immediate,
        duplicate_configured=configured,original_after=fingerprint(original),map_saved=False))


def stage():
    assert not u.EditorAssetLibrary.does_asset_exist(PROXY) and not u.EditorAssetLibrary.does_asset_exist(COPY)
    manifest=json.loads((SOURCE/'manifest.json').read_text());row=next(r for r in manifest['assets'] if r.get('fbx')=='Collision_Vessel_032.fbx')
    fbx=SOURCE/row['fbx'];assert hashlib.sha256(fbx.read_bytes()).hexdigest()==row['fbx_sha256']
    options=u.FbxImportUI();options.automated_import_should_detect_type=False
    options.mesh_type_to_import=u.FBXImportType.FBXIT_STATIC_MESH
    options.import_materials=options.import_textures=options.import_as_skeletal=False
    data=options.static_mesh_import_data;data.combine_meshes=True;data.auto_generate_collision=False;data.generate_lightmap_u_vs=False
    task=u.AssetImportTask();task.filename=str(fbx);task.destination_path=DEST;task.destination_name=PROXY.rsplit('/',1)[1]
    task.automated=True;task.options=options;task.save=False
    u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    proxy=u.load_asset(PROXY);assert proxy
    proxy.get_editor_property('body_setup').set_editor_property('collision_trace_flag',u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    assert u.EditorAssetLibrary.save_loaded_asset(proxy,False)
    original=u.load_asset(ORIGINAL);before=fingerprint(original)
    copy=u.EditorAssetLibrary.duplicate_asset(ORIGINAL,COPY);assert copy
    copy.set_editor_property('complex_collision_mesh',proxy)
    copy.get_editor_property('body_setup').set_editor_property('collision_trace_flag',u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    assert asset(copy.get_editor_property('complex_collision_mesh'))==PROXY
    assert fingerprint(copy)==before==fingerprint(original)
    assert u.EditorAssetLibrary.save_loaded_asset(copy,False)
    write('stage.json',report(source=ORIGINAL,copy=COPY,proxy=PROXY,render_settings_identical=True,
        source_triangles=row['source_triangles'],collision_triangles=row['collision_triangles'],map_saved=False))


def query(start,end,complex_trace):
    hit=u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),start,end,u.TraceTypeQuery.TRACE_TYPE_QUERY1,
        complex_trace,[],u.DrawDebugTrace.NONE,True)
    if not hit:return None
    values=hit.to_tuple()
    comp=next((v for v in values if isinstance(v,u.StaticMeshComponent)),None)
    return dict(actor=comp.get_owner().get_name() if comp else None,point=values[5])


def test():
    original=u.load_asset(ORIGINAL);copy=u.load_asset(COPY)
    assert fingerprint(copy)==fingerprint(original)
    assert asset(copy.get_editor_property('complex_collision_mesh'))==PROXY
    temp=[];offsets=(u.Vector(0,0,10000),u.Vector(10000,0,10000))
    for mesh,offset in zip((original,copy),offsets):
        a=ACTORS.spawn_actor_from_class(u.StaticMeshActor,offset,u.Rotator());a.static_mesh_component.set_static_mesh(mesh)
        a.static_mesh_component.set_collision_profile_name('BlockAll');temp.append(a)
    try:
        box=original.get_bounding_box();lo=list(box.min.to_tuple());hi=list(box.max.to_tuple());rays=[]
        for axis in range(3):
            p,q=[i for i in range(3) if i!=axis]
            for sign in (-1,1):
                for i in range(47):
                    for j in range(29):
                        start=[(a+b)/2 for a,b in zip(lo,hi)];end=list(start)
                        start[axis]=lo[axis]-200 if sign>0 else hi[axis]+200
                        end[axis]=hi[axis]+200 if sign>0 else lo[axis]-200
                        for vec in (start,end):
                            vec[p]=lo[p]+(hi[p]-lo[p])*(i+.37)/47
                            vec[q]=lo[q]+(hi[q]-lo[q])*(j+.61)/29
                        rays.append((u.Vector(*start),u.Vector(*end)))
        metrics=[]
        for complex_trace in (False,True):
            mismatch=0;max_error=0;hits=0
            for start,end in rays:
                values=[]
                for offset,a in zip(offsets,temp):
                    hit=query(start+offset,end+offset,complex_trace)
                    assert hit is None or hit['actor']==a.get_name(),('Unexpected collision actor',hit)
                    values.append(hit['point']-offset if hit else None)
                if (values[0] is None)!=(values[1] is None):mismatch+=1
                elif values[0] is not None:
                    error=(values[0]-values[1]).length()/100;max_error=max(max_error,error);hits+=1
            metrics.append(dict(trace_complex=complex_trace,ray_count=len(rays),hit_mismatches=mismatch,max_distance_error_m=max_error,hit_pairs=hits))
        # Paired repeated query timings, not an in-flight FPS benchmark.
        timing=[];subset=rays[::8]
        for repeat in range(6):
            order=(0,1) if repeat%2==0 else (1,0)
            result={}
            for k in order:
                then=time.perf_counter()
                for start,end in subset:query(start+offsets[k],end+offsets[k],False)
                result['source' if k==0 else 'proxy']=time.perf_counter()-then
            timing.append(result)
        passed=all(m['hit_mismatches']==0 and m['max_distance_error_m']<=.04 for m in metrics)
        write('test.json',report(cold_loaded=True,geometry_query_passed=passed,metrics=metrics,
            timing_batches=timing,queries_per_batch=len(subset),
            source_median_s=statistics.median(t['source'] for t in timing[1:]),
            proxy_median_s=statistics.median(t['proxy'] for t in timing[1:]),
            frame_rate_validated=False,render_settings_identical=True,map_saved=False))
        assert passed,'UE collision candidate rejected'
    finally:
        for a in temp:ACTORS.destroy_actor(a)


def validate():
    current=snapshot();before=read('scene-before.json');assert set(current)==set(before)
    for name,ref in before.items():
        now=current[name]
        if name==TARGET:
            expected=json.loads(json.dumps(ref));expected['components'][0]['mesh']=COPY
            assert now==expected,('Unexpected target edit',name)
        else:assert now==ref,('Outside collision scope changed',name)
    assert fingerprint(u.load_asset(COPY))==fingerprint(u.load_asset(ORIGINAL))
    assert asset(u.load_asset(COPY).get_editor_property('complex_collision_mesh'))==PROXY
    return dict(actors=1641,targets=36,modified_actor_count=1,unchanged_actors=1640,
        protected_building_095_098_unchanged=True,render_settings_identical=True,flight_validated=False,frame_rate_validated=False)


def apply():
    decision=read('adoption-decision.json')
    assert decision['accepted'],'Collision candidate has not passed the adoption gate'
    assert read('test.json')['geometry_query_passed']
    assert snapshot()==read('scene-before.json')
    actor=next(a for a in ACTORS.get_all_level_actors() if a.get_name()==TARGET)
    actor.modify();actor.static_mesh_component.set_static_mesh(u.load_asset(COPY))
    result=validate();assert LEVEL.save_current_level()
    write('scene-after.json',snapshot());write('apply.json',report(**result,map_saved=True))


def verify():
    previous=read('apply.json');assert previous['pid']!=os.getpid() and previous['run_id']!=CFG['run_id']
    assert snapshot()==read('scene-after.json')
    write('verify.json',report(**validate(),cold_reopen=True,map_saved=False))


if __name__=='__main__':
    try:globals()[CFG['mode']]()
    except Exception:
        write(CFG['mode']+'-error.json',report(traceback=traceback.format_exc()))
        u.log_error(traceback.format_exc());u.SystemLibrary.quit_editor();raise
    else:u.SystemLibrary.quit_editor()
