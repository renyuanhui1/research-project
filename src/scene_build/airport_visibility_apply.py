"""Isolated UE stages for the 22-aircraft visibility revision (no actor replacement).

Configuration and frozen pre-revision catalog live beside the staged script.
Inventory and verification never save. Apply assigns only the 22 specified meshes.
"""
import hashlib
import json
import math
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import unreal as u

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import research_roster as roster

CFG=json.loads((BASE/'visibility-config.json').read_text(encoding='utf8'))
OUT=Path(CFG['results'])
CATALOG=json.loads((BASE/'airport-before.json').read_text(encoding='utf8'))
DEST='/Game/Airport/AircraftVisibility'
ACTORS,EDITOR,LEVEL=roster.ACTORS,roster.EDITOR,roster.LEVEL


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))


def write(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def report(**data):
    return dict(run_id=CFG['run_id'],pid=os.getpid(),**data)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actors():
    return {a.get_name():a for a in ACTORS.get_all_level_actors()}


def snapshot():
    result={}
    for a in ACTORS.get_all_level_actors():
        comps=[]
        for cls in (u.StaticMeshComponent,u.SkeletalMeshComponent):
            for c in a.get_components_by_class(cls):
                mesh=c.static_mesh if cls==u.StaticMeshComponent else c.get_skinned_asset()
                comps.append(dict(name=c.get_name(),mesh=roster.stem(mesh) if mesh else None,
                    materials=[m.get_path_name() if m else None for m in c.get_materials()],
                    collision=str(c.get_collision_enabled()),profile=str(c.get_collision_profile_name())))
        center,extent=a.get_actor_bounds(False)
        result[a.get_name()]=dict(path=a.get_path_name(),label=a.get_actor_label(),tags=[str(t) for t in a.tags],
            folder=str(a.get_folder_path()),location=list(a.get_actor_location().to_tuple()),
            rotation=list(a.get_actor_rotation().to_tuple()),scale=list(a.get_actor_scale3d().to_tuple()),
            center_m=roster.vector_m(center),extent_m=roster.vector_m(extent),components=comps)
    return result


def same_scene(actual,expected):
    """Four editor-only billboards have RHI-dependent bounds, not geometry."""
    assert set(actual)==set(expected),'Unexpected actor identity difference'
    for name,reference in expected.items():
        current=actual[name]
        if name in ('SkyLight_0','PlayerStart_0','VolumetricCloud_8','SkyAtmosphere_0'):
            assert not current['components'] and not reference['components']
            current={k:v for k,v in current.items() if k not in ('center_m','extent_m')}
            reference={k:v for k,v in reference.items() if k not in ('center_m','extent_m')}
        if current!=reference:return False
    return True


def inventory():
    assert not (OUT/'scene-before.json').exists(), 'Revision baseline already exists'
    lookup=actors()
    details=[]
    for r in CATALOG['targets']:
        a=lookup[r['actor']]
        assert a.get_actor_label()==r['actor_label']
        if r['category']=='aircraft':
            mesh=a.static_mesh_component.static_mesh
            bounds=mesh.get_bounding_box()
            details.append(dict(target_id=r['target_id'],actor=r['actor'],mesh=roster.stem(mesh),
                local_min_cm=list(bounds.min.to_tuple()),local_max_cm=list(bounds.max.to_tuple()),
                slots=[dict(name=str(s.material_slot_name),material=s.material_interface.get_path_name() if s.material_interface else None)
                       for s in mesh.static_materials]))
    write('scene-before.json',snapshot())
    write('inventory.json',report(aircraft=details,read_only=True,map_saved=False))


def candidates():
    local=Path(CFG['local_source'])
    source_rows=json.loads((local/'local-aircraft-geometry.json').read_text(encoding='utf8'))
    recipes=json.loads((local/'fighter-materials.json').read_text(encoding='utf8'))
    original=json.loads((Path(CFG['original_source'])/'evidence.json').read_text(encoding='utf8'))
    # The original-family generator records a row per target, with a direct FBX
    # path and a stable original target identity. Never guess by output order.
    original_rows=original['variants'] if isinstance(original,dict) else original
    result=[]
    for row in CATALOG['targets']:
        if row['category']!='aircraft' or row['severity']=='D0':
            continue
        if row.get('source')=='local_textured_aircraft':
            source=next(r for r in source_rows if r['replacement']==row['target_id'])
            evidence=source['evidence']
            result.append(dict(target=row,name=source['replacement'],file=local/(source['replacement']+'.fbx'),
                recipes=recipes,evidence=evidence,original=False))
        else:
            source=next(r for r in original_rows if r['target_id']==row['target_id'])
            file=Path(CFG['original_source'])/source['fbx']
            result.append(dict(target=row,name=file.stem,file=file,evidence=source,original=True))
    assert len(result)==22 and len({r['target']['actor'] for r in result})==22
    return result


def import_mesh(row):
    name=row['name']
    path=DEST+'/'+name
    if u.EditorAssetLibrary.does_asset_exist(path):
        existing=u.load_asset(path)
        if u.EditorAssetLibrary.get_metadata_tag(existing,'VisibilityFBXSHA256')==digest(row['file']):
            return existing
    task=u.AssetImportTask()
    opts=u.FbxImportUI()
    opts.automated_import_should_detect_type=False
    opts.mesh_type_to_import=u.FBXImportType.FBXIT_STATIC_MESH
    opts.import_as_skeletal=opts.import_materials=opts.import_textures=False
    data=opts.static_mesh_import_data
    data.combine_meshes=True
    data.auto_generate_collision=False
    data.generate_lightmap_u_vs=False
    data.vertex_color_import_option=u.VertexColorImportOption.REPLACE
    task.filename=str(row['file'])
    task.destination_path=DEST
    task.destination_name=name
    task.options=opts
    task.automated=task.replace_existing=True
    task.save=False
    u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    mesh=u.load_asset(DEST+'/'+name)
    assert mesh
    for i,slot in enumerate(mesh.static_materials):
        key=str(slot.material_slot_name)
        if row['original']:
            paths=row['evidence']['material_slots']
            material=u.load_asset(paths[key])
            assert material,(name,key,paths)
        else:
            material=roster.airport_material(key,Path(CFG['local_source']),DEST,row['recipes'])
        mesh.set_material(i,material)
    mesh.get_editor_property('body_setup').set_editor_property('collision_trace_flag',u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    u.EditorAssetLibrary.set_metadata_tag(mesh,'VisibilityFBXSHA256',digest(row['file']))
    assert u.EditorAssetLibrary.save_loaded_asset(mesh,False)
    return mesh


def import_all():
    values=[]
    for row in candidates():
        mesh=import_mesh(row)
        values.append(dict(target_id=row['target']['target_id'],mesh=roster.stem(mesh),fbx_sha256=digest(row['file'])))
    write('import.json',report(assets=values,count=len(values),map_saved=False))


def ground_hit(x,y,ignored,start_z=16000):
    hit=u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),u.Vector(x,y,start_z),
        u.Vector(x,y,-1200),u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,ignored,u.DrawDebugTrace.NONE,True)
    if not hit:return None
    parts=hit.to_tuple()
    comp=next((v for v in parts if isinstance(v,u.StaticMeshComponent)),None)
    face=parts[-3]
    assert comp and isinstance(face,int) and face>=0
    mat,section=comp.get_material_from_collision_face_index(face)
    return dict(xyz_cm=list(parts[5].to_tuple()),material=mat.get_path_name() if mat else '',
        component=comp.get_path_name(),actor=comp.get_owner().get_name(),
        mesh=roster.stem(comp.static_mesh),face_index=face,section=section)


def surfaces():
    """Inspect revised footprints in memory; never save or relax acceptance."""
    assert snapshot()==read('scene-before.json')
    lookup=actors()
    ignored=[lookup[r['actor']] for r in CATALOG['targets'] if r['category']=='aircraft']
    rows=[]
    for row in candidates():
        if row['original']:continue
        actor=lookup[row['target']['actor']]
        actor.static_mesh_component.set_static_mesh(u.load_asset(DEST+'/'+row['name']))
        center,extent=actor.get_actor_bounds(False)
        samples=[]
        for ox in (-1,-.5,0,.5,1):
            for oy in (-1,-.5,0,.5,1):
                x,y=center.x+ox*(extent.x+200),center.y+oy*(extent.y+200)
                hit=ground_hit(x,y,ignored)
                entry=dict(offset=[ox,oy],hit=hit)
                if hit and 'boden_beton_' not in hit['material']:
                    entry['below']=ground_hit(x,y,ignored,hit['xyz_cm'][2]-.5)
                    entry['neighbours']=[ground_hit(x+dx,y+dy,ignored)
                        for dx,dy in ((100,0),(-100,0),(0,100),(0,-100),(200,0),(-200,0),(0,200),(0,-200))]
                samples.append(entry)
        rows.append(dict(target_id=row['target']['target_id'],samples=samples))
    write('surfaces.json',report(targets=rows,map_saved=False))


APRON_MARKING='/Game/Airport/Materials/MI_boden_main_fahrbahnmarkierung_gelb_0c72c7b1.MI_boden_main_fahrbahnmarkierung_gelb_0c72c7b1'


def concrete_samples(center,extent,ignored,target_id):
    audit=[]
    for ox in (-1,-.5,0,.5,1):
        for oy in (-1,-.5,0,.5,1):
            x,y=center.x+ox*(extent.x+200),center.y+oy*(extent.y+200)
            hit=ground_hit(x,y,ignored)
            assert hit,('Missing ground under revised aircraft',target_id,x,y)
            entry=dict(offset=[ox,oy],hit=hit,rule='direct_concrete')
            if 'boden_beton_' not in hit['material']:
                assert hit['material']==APRON_MARKING,('Non-apron material',target_id,hit)
                neighbours=[ground_hit(x+dx,y+dy,ignored)
                    for dx,dy in ((200,0),(-200,0),(0,200),(0,-200))]
                assert all(n and n['component']==hit['component'] and
                    abs(n['xyz_cm'][2]-hit['xyz_cm'][2])<2 and
                    ('boden_beton_' in n['material'] or n['material']==APRON_MARKING)
                    for n in neighbours),('Marking not on continuous apron',target_id,hit,neighbours)
                assert sum('boden_beton_' in n['material'] for n in neighbours)>=3,(
                    'Marking lacks surrounding concrete',target_id,hit,neighbours)
                entry.update(rule='coplanar_marking_surrounded_by_concrete',neighbours=neighbours,
                    neighbour_offset_cm=[[200,0],[-200,0],[0,200],[0,-200]])
            audit.append(entry)
    return audit


def validate(applied=False):
    lookup=actors()
    before=read('scene-before.json')
    current=snapshot()
    selected=candidates()
    mutable={r['target']['actor'] for r in selected}
    assert set(before)==set(current),'Unexpected actor addition/deletion'
    for name,old in before.items():
        now=current[name]
        if name not in mutable:
            assert now==old,('Unrelated/control changed',name)
        else:
            for k in ('path','label','tags','folder','location','rotation','scale'):
                assert now[k]==old[k],('Actor identity/placement changed',name,k)
    all_aircraft=[lookup[r['actor']] for r in CATALOG['targets'] if r['category']=='aircraft']
    output=[]
    for row in selected:
        truth=row['target']
        a=lookup[truth['actor']]
        comp=a.static_mesh_component
        mesh=comp.static_mesh
        assert roster.stem(mesh)==DEST+'/'+row['name']
        assert u.EditorAssetLibrary.get_metadata_tag(mesh,'VisibilityFBXSHA256')==digest(row['file'])
        # Inspect actual imported bounds, not only the exporter manifest/hash.
        if not row['original']:
            source_row=next(r for r in json.loads((Path(CFG['local_source'])/'local-aircraft-geometry.json').read_text(encoding='utf8')) if r['replacement']==row['name'])
            box=mesh.get_bounding_box()
            actual_dimensions=[(hi-lo)/100 for lo,hi in zip(box.min.to_tuple(),box.max.to_tuple())]
            assert all(abs(a-b)<.025 for a,b in zip(actual_dimensions,source_row['dimensions_m'])),(row['name'],actual_dimensions,source_row['dimensions_m'])
        if row['original']:
            box=mesh.get_bounding_box()
            expected_bounds=row['evidence']['output_bounds_ue_cm']
            assert all(abs(a-b)<.15 for a,b in zip(box.min.to_tuple(),expected_bounds['min'])),(row['name'],'local min',box.min,expected_bounds)
            assert all(abs(a-b)<.15 for a,b in zip(box.max.to_tuple(),expected_bounds['max'])),(row['name'],'local max',box.max,expected_bounds)
        for i,slot in enumerate(mesh.static_materials):
            if row['original']:
                expected=u.load_asset(row['evidence']['material_slots'][str(slot.material_slot_name)])
            else:
                recipe=row['recipes'][str(slot.material_slot_name)]
                key=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()[:12]
                expected=u.load_asset(DEST+'/M_Fighter_'+key)
            assert expected and comp.get_material(i)==expected,(row['name'],i,'Material mismatch')
        assert str(comp.get_collision_profile_name())=='BlockAll'
        assert comp.get_materials() and all(comp.get_materials())
        center,extent=a.get_actor_bounds(False)
        hit=roster.trace_down(EDITOR.get_editor_world(),a.get_actor_location().x/100,a.get_actor_location().y/100,all_aircraft)
        assert hit
        error=(center.z-extent.z)/100-hit[0]
        assert abs(error)<.12,(truth['target_id'],'ground',error)
        # Existing placement and apron stay intact; expanded bounds must not
        # touch other targets or ordinary scenery. Ignore huge ground meshes.
        for other in lookup.values():
            if other==a:
                continue
            c,e=other.get_actor_bounds(False)
            if e.z<=24 or max(e.x,e.y)>=19000:
                continue
            overlap=all(abs(x-y)<ex+ey for x,y,ex,ey in zip(center.to_tuple(),c.to_tuple(),extent.to_tuple(),e.to_tuple()))
            assert not overlap,('New bounds intersect scenery',truth['target_id'],other.get_name())
        footprint=concrete_samples(center,extent,all_aircraft,truth['target_id']) if not row['original'] else []
        textures=[]
        if not row['original']:
            for slot in mesh.static_materials:
                recipe=row['recipes'][str(slot.material_slot_name)]
                if 'airframe' in recipe.get('original_material','').lower():
                    for role in ('texture','normal','metallic_roughness'):
                        texture=u.load_asset(DEST+'/'+Path(recipe[role]).stem)
                        assert texture
                        if role!='texture':assert not texture.get_editor_property('srgb')
                        textures.append(texture.get_path_name())
            assert len(textures)==3
        evidence=row['evidence']
        local=evidence.get('inspection_local_m')
        assert local and len(local)==3
        # Source inspection coordinates are Blender metres. UE mirrors Y.
        aim=u.MathLibrary.transform_location(a.get_actor_transform(),u.Vector(local[0]*100,-local[1]*100,local[2]*100))
        revised=dict(truth,mesh_assets=[roster.stem(mesh)],center_m=roster.vector_m(center),
            bounds_extent_m=roster.vector_m(extent),geometry_evidence=evidence,
            damaged_parts=evidence['damaged_parts'],evidence=evidence['description'],
            inspection_point_m=roster.vector_m(aim),bottom_error_m=error,
            geometry_revision='aircraft_visibility_20261202',geometry_fbx_sha256=digest(row['file']),
            flight_validated=False,physical_validation=False,task_setup='pending',
            previous_task_setup=truth.get('task_setup'),visibility_validation='pending',
            concrete_surface_samples=footprint,
            observation_views=dict(overview=dict(eye_m=[center.x/100+35,center.y/100-35,center.z/100+30],aim_m=roster.vector_m(center)),
                detail=dict(eye_m=[aim.x/100+7,aim.y/100-7,aim.z/100+8],aim_m=roster.vector_m(aim))),
            generation_manifest=str(Path(CFG['original_source'] if row['original'] else CFG['local_source'])/('evidence.json' if row['original'] else 'local-aircraft-geometry.json')))
        if textures:revised['textures']=textures
        output.append(revised)
    updated={r['target_id']:r for r in output}
    targets=[updated.get(r['target_id'],r) for r in CATALOG['targets']]
    return dict(targets=targets,modified_aircraft=len(output),intact_aircraft_preserved=10,
        unchanged_actors=len(before)-len(mutable),scene_actor_count=len(current),total_targets=len(targets),
        category_counts=dict(Counter(r['category'] for r in targets)),map_saved=applied,
        flight_validated=False,physical_validation=False)


def apply():
    expected='scene-after.json' if (OUT/'apply.json').exists() else 'scene-before.json'
    actual,reference=snapshot(),read(expected)
    mutable={row['target']['actor'] for row in candidates()}
    assert set(actual)==set(reference)
    for name,old in reference.items():
        now=actual[name]
        if expected=='scene-after.json' and name in mutable:
            # Reimporting a referenced mesh updates only its derived bounds.
            now={k:v for k,v in now.items() if k not in ('center_m','extent_m')}
            old={k:v for k,v in old.items() if k not in ('center_m','extent_m')}
        assert now==old,('Map differs from previous verified snapshot',name)
    lookup=actors()
    for row in candidates():
        a=lookup[row['target']['actor']]
        a.modify()
        comp=a.static_mesh_component
        mesh=u.load_asset(DEST+'/'+row['name'])
        assert mesh
        comp.set_static_mesh(mesh)
        # Old Actor overrides would otherwise mask the revised material slots.
        comp.set_editor_property('override_materials',[])
    result=validate(applied=True)
    assert LEVEL.save_current_level()
    write('apply.json',report(**result))


def verify():
    previous=read('apply.json')
    assert previous['pid']!=os.getpid() and previous['run_id']!=CFG['run_id']
    write('verify.json',report(**validate(),cold_reopen=True))


def capture():
    phase='before' if CFG['mode']=='capture-before' else 'after'
    verified=CATALOG if phase=='before' else read('verify.json')
    expected_snapshot=read('scene-before.json' if phase=='before' else 'scene-after.json')
    actual_snapshot=snapshot()
    if not same_scene(actual_snapshot,expected_snapshot):
        write('capture-snapshot-difference.json',dict(actual=actual_snapshot,differences={
            name:dict(before=expected_snapshot.get(name),after=actual_snapshot.get(name))
            for name in set(actual_snapshot)|set(expected_snapshot)
            if actual_snapshot.get(name)!=expected_snapshot.get(name)}))
        raise AssertionError('Capture baseline differs; inspect capture-snapshot-difference.json')
    lookup=actors()
    root=OUT/('captures-'+phase)
    root.mkdir(exist_ok=True)
    jobs=[]
    for row in CATALOG['targets']:
        if row['category']!='aircraft': continue
        a=lookup[row['actor']]
        # Freeze aim at the pre-revision centre so larger damage bounds do not
        # silently reframe the after-image to make it look more prominent.
        aim=row['center_m']
        yaw=math.radians(a.get_actor_rotation().yaw)
        views=[('r45_a'+str(b),45,b,35) for b in (0,90,180,270)]
        views += [('r75_a0',75,0,35),('r75_a180',75,180,35),('nadir45',45,0,90)]
        for label,distance,bearing,elevation in views:
            az=yaw+math.radians(bearing)
            el=math.radians(elevation)
            offset=[distance*math.cos(el)*math.cos(az),distance*math.cos(el)*math.sin(az),distance*math.sin(el)]
            jobs.append(dict(file=row['collection_id']+'_'+label+'.png',target_id=row['target_id'],
                collection_id=row['collection_id'],severity=row['severity'],kind=label,
                range_m=distance,elevation_deg=elevation,bearing_deg=bearing,
                eye_m=[a+b for a,b in zip(aim,offset)],aim_m=aim))
    if (OUT/'capture-plan.json').exists():
        assert read('capture-plan.json')['views']==jobs,'Paired camera plan changed'
    else:
        write('capture-plan.json',report(views=jobs,resolution=[896,504],horizontal_fov_deg=90))
    camera=ACTORS.spawn_actor_from_class(u.CameraActor,u.Vector(0,0,10000),u.Rotator())
    component=camera.get_component_by_class(u.CameraComponent)
    assert component
    component.set_field_of_view(90.)
    component.set_editor_property('aspect_ratio',896/504)
    state=dict(index=0,phase='pose',stamp=time.monotonic(),previous=0,views=[])
    def tick(_dt):
        try:
            if time.monotonic()-state['stamp']<1.0:return
            job=jobs[state['index']]
            image=root/job['file']
            if state['phase']=='pose':
                eye=u.Vector(*(k*100 for k in job['eye_m']))
                aim=u.Vector(*(k*100 for k in job['aim_m']))
                rotation=u.MathLibrary.find_look_at_rotation(eye,aim)
                camera.set_actor_location(eye,False,True)
                camera.set_actor_rotation(rotation,False)
                EDITOR.set_level_viewport_camera_info(eye,rotation)
                state['phase']='capture'
            elif state['phase']=='capture':
                state['previous']=image.stat().st_mtime_ns if image.exists() else 0
                u.AutomationLibrary.take_high_res_screenshot(896,504,image.as_posix(),camera=camera,delay=.3)
                state['phase']='wait'
            elif image.exists() and image.stat().st_size>1000 and image.stat().st_mtime_ns>state['previous']:
                state['views'].append(job)
                state['index']+=1
                if state['index']==len(jobs):
                    ACTORS.destroy_actor(camera)
                    assert same_scene(snapshot(),expected_snapshot),'Capture mutated scene'
                    write(CFG['mode']+'.json',report(count=len(jobs),views=state['views'],resolution=[896,504],horizontal_fov_deg=90,map_saved=False))
                    u.unregister_slate_post_tick_callback(handle)
                    u.SystemLibrary.quit_editor()
                    return
                state['phase']='pose'
            elif time.monotonic()-state['stamp']>60:
                raise RuntimeError('Screenshot timeout: '+job['file'])
            else:return
            state['stamp']=time.monotonic()
        except Exception:
            write(CFG['mode']+'-error.json',report(traceback=traceback.format_exc()))
            ACTORS.destroy_actor(camera)
            u.unregister_slate_post_tick_callback(handle)
            u.SystemLibrary.quit_editor()
    handle=u.register_slate_post_tick_callback(tick)


if __name__=='__main__':
    try:
        mode=CFG['mode']
        if mode!='import':
            assert EDITOR.get_editor_world().get_path_name().split('.')[0]=='/Game/Airport/Maps/Airport'
            u.AutomationLibrary.finish_loading_before_screenshot()
        globals()['capture' if mode.startswith('capture') else 'import_all' if mode=='import' else mode]()
        if mode=='apply':write('scene-after.json',snapshot())
    except Exception:
        write(CFG['mode']+'-error.json',report(traceback=traceback.format_exc()))
        u.log_error(traceback.format_exc())
        u.SystemLibrary.quit_editor()
        raise
    else:
        if not mode.startswith('capture'):u.SystemLibrary.quit_editor()
