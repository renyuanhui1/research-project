"""Read-only UE scene measurements for line assets and flight readiness.

Launched with a JSON config beside a staged copy. This script never saves maps
or changes collision/render settings. Exported FBX files are diagnostic copies.
"""
import json
import os
import time
import traceback
from pathlib import Path

import unreal as u

BASE=Path(__file__).resolve().parent
CFG=json.loads((BASE/'readiness-config.json').read_text(encoding='utf8'))
OUT=Path(CFG['results'])
OUT.mkdir(parents=True,exist_ok=True)
ACTORS=u.get_editor_subsystem(u.EditorActorSubsystem)
EDITOR=u.get_editor_subsystem(u.UnrealEditorSubsystem)
MESHES=u.get_editor_subsystem(u.StaticMeshEditorSubsystem)


def xyz(value):return list(value.to_tuple())


def asset_path(asset):return asset.get_path_name().split('.')[0] if asset else None


def snapshot():
    result={}
    for a in ACTORS.get_all_level_actors():
        center,extent=a.get_actor_bounds(False)
        components=[]
        for cls in (u.StaticMeshComponent,u.SkeletalMeshComponent):
            for c in a.get_components_by_class(cls):
                mesh=c.static_mesh if cls==u.StaticMeshComponent else c.get_skinned_asset()
                components.append(dict(name=c.get_name(),mesh=asset_path(mesh),
                    materials=[asset_path(m) for m in c.get_materials()],
                    collision=str(c.get_collision_enabled()),profile=str(c.get_collision_profile_name())))
        result[a.get_name()]=dict(path=a.get_path_name(),label=a.get_actor_label(),
            tags=[str(t) for t in a.tags],folder=str(a.get_folder_path()),
            location_cm=xyz(a.get_actor_location()),rotation_deg=xyz(a.get_actor_rotation()),
            scale=xyz(a.get_actor_scale3d()),center_m=[k/100 for k in xyz(center)],
            extent_m=[k/100 for k in xyz(extent)],components=components)
    return result


def mesh_info(mesh):
    box=mesh.get_bounding_box()
    info=dict(mesh=asset_path(mesh),local_min_cm=xyz(box.min),local_max_cm=xyz(box.max),
        slots=[dict(name=str(s.material_slot_name),material=asset_path(s.material_interface)) for s in mesh.static_materials])
    body=mesh.get_editor_property('body_setup')
    info['collision_trace']=str(body.get_editor_property('collision_trace_flag')) if body else None
    for name in ('lod_group','nanite_settings','complex_collision_mesh'):
        try:info[name]=str(mesh.get_editor_property(name))
        except Exception as exc:info[name]=dict(unavailable=str(exc))
    for name in ('get_lod_count','get_lod_screen_sizes','get_number_verts','get_simple_collision_count','get_convex_collision_count'):
        try:
            method=getattr(MESHES,name)
            value=method(mesh,0) if name=='get_number_verts' else method(mesh)
            info[name]=list(value) if name=='get_lod_screen_sizes' else value
        except Exception as exc:info[name]=dict(unavailable=str(exc))
    return info


def export(mesh,label):
    path=Path(CFG['exports'])/(label+'.fbx')
    assert not path.exists(),('Refuse to overwrite diagnostic export',str(path))
    task=u.AssetExportTask()
    task.object=mesh
    task.filename=str(path)
    task.automated=True
    task.prompt=False
    task.replace_identical=False
    task.exporter=u.StaticMeshExporterFBX()
    task.options=u.FbxExportOption()
    task.options.set_editor_property('ascii',False)
    assert u.Exporter.run_asset_export_task(task),str(path)
    return str(path)


def ground_sample(x,y):
    hit=u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),
        u.Vector(x*100,y*100,200),u.Vector(x*100,y*100,-300),
        u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,[],u.DrawDebugTrace.NONE,True)
    if not hit:return dict(xy_m=[x,y],hit=None)
    parts=hit.to_tuple()
    c=next((v for v in parts if isinstance(v,u.StaticMeshComponent)),None)
    if c is None:return dict(xy_m=[x,y],hit='non_static_mesh')
    face=parts[-3]
    material,section=c.get_material_from_collision_face_index(face) if face>=0 else (None,None)
    return dict(xy_m=[x,y],xyz_cm=xyz(parts[5]),normal=xyz(parts[6]),
        actor=c.get_owner().get_name(),mesh=asset_path(c.static_mesh),
        face=face,section=section,material=asset_path(material))


def main():
    expected='/Game/'+CFG['scene']+'/Maps/'+CFG['scene']
    assert EDITOR.get_editor_world().get_path_name().split('.')[0]==expected
    before=snapshot()
    rows=json.loads(Path(CFG['catalog']).read_text(encoding='utf8'))['targets']
    lookup={a.get_name():a for a in ACTORS.get_all_level_actors()}
    meshes={}
    targets=[]
    for row in rows:
        a=lookup[row['actor']]
        assert a.get_path_name()==row['actor_path'] and a.get_actor_label()==row['actor_label']
        item=dict(target_id=row['target_id'],category=row['category'],severity=row['severity'],actor=a.get_name(),meshes=[])
        for c in a.get_components_by_class(u.StaticMeshComponent):
            mesh=c.static_mesh
            if not mesh:continue
            key=asset_path(mesh)
            if key not in meshes:meshes[key]=mesh_info(mesh)
            item['meshes'].append(key)
        targets.append(item)
    exported=[]
    if CFG['scene']=='Airport' and CFG.get('line_siting'):
        # Exact material hits and full-height obstacle traces are retained.
        runway=[ground_sample(x,y) for y in range(-2000,1401,10) for x in range(-650,-549,5)]
        hardstand=[ground_sample(x,y) for y in range(1100,1401,10) for x in range(-250,451,10)]
        ground=runway+hardstand
        high=[]
        for y in range(-2000,1401,20):
            for x in (-630,-610,-590,-570):
                hit=u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),
                    u.Vector(x*100,y*100,8000),u.Vector(x*100,y*100,-300),
                    u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,[],u.DrawDebugTrace.NONE,True)
                if not hit:
                    high.append(dict(xy_m=[x,y],hit=None));continue
                parts=hit.to_tuple()
                c=next((v for v in parts if isinstance(v,u.StaticMeshComponent)),None)
                high.append(dict(xy_m=[x,y],xyz_cm=xyz(parts[5]),actor=c.get_owner().get_name() if c else None))
        (OUT/'line-siting-high-traces.json').write_text(json.dumps(high,indent=2),encoding='utf8')
    elif CFG['scene']=='Airport':
        # Intact source plus existing D2 controls are copied only for measurement.
        for target_id in ('Survey_Hangar_11','12-hangar-3955','13-hangar-4321'):
            row=next(r for r in rows if r['target_id']==target_id)
            mesh=lookup[row['actor']].static_mesh_component.static_mesh
            exported.append(dict(target_id=target_id,mesh=asset_path(mesh),file=export(mesh,target_id)))
        ground=[ground_sample(x,y) for y in range(-2600,2401,100) for x in range(-1000,1401,100)]
    else:
        ground=[]
        # Export each distinct vessel render mesh once. No new assets imported.
        unique={}
        for row in rows:
            if row['category']!='vessel':continue
            mesh=lookup[row['actor']].static_mesh_component.static_mesh
            unique.setdefault(asset_path(mesh),(mesh,row['target_id']))
        for key,(mesh,target_id) in unique.items():
            exported.append(dict(target_id=target_id,mesh=key,file=export(mesh,target_id)))
    assert snapshot()==before,'Read-only audit changed scene snapshot'
    report=dict(run_id=CFG['run_id'],pid=os.getpid(),timestamp=time.time(),scene=CFG['scene'],
        scene_actor_count=len(before),target_count=len(rows),targets=targets,meshes=meshes,
        ground_samples=ground,exports=exported,read_only=True,map_saved=False)
    (OUT/(CFG['scene']+'-snapshot.json')).write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/(CFG['scene']+'-audit.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    try:main()
    except Exception:
        (OUT/(CFG['scene']+'-error.json')).write_text(json.dumps(dict(run_id=CFG['run_id'],traceback=traceback.format_exc()),indent=2))
        raise
    finally:u.SystemLibrary.quit_editor()
