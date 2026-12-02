"""UE stages for isolated task-3 lines; the original 53 actors stay unchanged."""
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path
import unreal as u

BASE=Path(__file__).resolve().parent
CFG=json.loads((BASE/'lines-config.json').read_text(encoding='utf8'))
OUT=Path(CFG['results']);SOURCE=Path(CFG['source'])
DEST='/Game/Airport/LineInspection'+('/'+CFG['asset_revision'] if CFG.get('asset_revision') else '')
ACTORS=u.get_editor_subsystem(u.EditorActorSubsystem)
EDITOR=u.get_editor_subsystem(u.UnrealEditorSubsystem)
LEVEL=u.get_editor_subsystem(u.LevelEditorSubsystem)
MESHES=u.get_editor_subsystem(u.StaticMeshEditorSubsystem)
FOLDER='Airport/采集与抵近目标/沿线巡检目标'
HANGAR_MATERIALS=dict(zip(('RoofInner','Glass','MetalStructure','RoofOuter','Wall'),(
    '/Game/Airport/Materials/MI_flugzeughangar_gross_inside_dach_01_b8755ece',
    '/Game/Airport/Materials/MI_flugzeughangar_gross_inside_glass_03_d9f9a6e6',
    '/Game/Airport/Materials/MI_flugzeughangar_gross_inside_metal_03_073398af',
    '/Game/Airport/Materials/MI_flugzeughangar_gross_inside_metal_04_2b10b627',
    '/Game/Airport/Materials/MI_flugzeughangar_gross_inside_wellblech_8079b633')))
INTACT='/Game/Airport/Meshes/环境建筑/机库与仓库/SM_flugzeughangar_gross_inside_hangar_gross'


def read(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def write(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def report(**kw):return dict(run_id=CFG['run_id'],pid=os.getpid(),**kw)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def asset(a):return a.get_path_name().split('.')[0] if a else None


def snapshot():
    result={}
    for a in ACTORS.get_all_level_actors():
        center,extent=a.get_actor_bounds(False);components=[]
        for cls in (u.StaticMeshComponent,u.SkeletalMeshComponent):
            for c in a.get_components_by_class(cls):
                mesh=c.static_mesh if cls==u.StaticMeshComponent else c.get_skinned_asset()
                components.append(dict(name=c.get_name(),mesh=asset(mesh),materials=[asset(m) for m in c.get_materials()],
                    collision=str(c.get_collision_enabled()),profile=str(c.get_collision_profile_name())))
        result[a.get_name()]=dict(path=a.get_path_name(),label=a.get_actor_label(),tags=[str(t) for t in a.tags],
            folder=str(a.get_folder_path()),location=list(a.get_actor_location().to_tuple()),
            rotation=list(a.get_actor_rotation().to_tuple()),scale=list(a.get_actor_scale3d().to_tuple()),
            center_m=[k/100 for k in center.to_tuple()],extent_m=[k/100 for k in extent.to_tuple()],components=components)
    return result


def original_unchanged(current):
    before=read('scene-before.json')
    assert set(before)<=set(current)
    for name,ref in before.items():
        now=current[name]
        if name in ('SkyLight_0','PlayerStart_0','VolumetricCloud_8','SkyAtmosphere_0'):
            assert not now['components'] and not ref['components']
            now={k:v for k,v in now.items() if k not in ('center_m','extent_m')}
            ref={k:v for k,v in ref.items() if k not in ('center_m','extent_m')}
        assert now==ref,('Original actor changed',name)
    return set(current)-set(before)


def inventory():
    assert not (OUT/'scene-before.json').exists()
    state=snapshot();assert len(state)==7946
    catalog=json.loads((BASE/'airport-before-lines.json').read_text(encoding='utf8'))
    assert len(catalog['targets'])==53
    for r in catalog['targets']:assert state[r['actor']]['label']==r['actor_label']
    write('scene-before.json',state)
    # Record local UE interfaces and material expressions before choosing assets.
    material_paths=set(HANGAR_MATERIALS.values())|{
        '/Game/Airport/Materials/MI_boden_main_rollfeld_typ1_mittelstreifen_ffb0a970',
        '/Game/Airport/Materials/MI_boden_main_boden_beton_01_950f5b10'}
    materials=[]
    for path in sorted(material_paths):
        mat=u.load_asset(path);assert mat
        parent=mat
        while isinstance(parent,u.MaterialInstanceConstant):parent=parent.get_editor_property('parent')
        textures=u.MaterialEditingLibrary.get_used_textures(parent) if parent else []
        materials.append(dict(path=path,parent=asset(parent),textures=[asset(t) for t in textures]))
    apis={name:getattr(u.StaticMesh,name).__doc__ if hasattr(u.StaticMesh,name) else None for name in ('set_complex_collision_mesh','set_editor_property')}
    write('inventory.json',report(scene_actor_count=len(state),targets=53,materials=materials,api_docs=apis,map_saved=False))


def runway_material(name,base_color,texture):
    path=DEST+'/Materials/'+name
    if u.EditorAssetLibrary.does_asset_exist(path):return u.load_asset(path)
    mat=u.AssetToolsHelpers.get_asset_tools().create_asset(name,DEST+'/Materials',u.Material,u.MaterialFactoryNew())
    lib=u.MaterialEditingLibrary
    tex=lib.create_material_expression(mat,u.MaterialExpressionTextureSample)
    tex.texture=texture
    tint=lib.create_material_expression(mat,u.MaterialExpressionConstant3Vector)
    tint.constant=u.LinearColor(*base_color)
    mix=lib.create_material_expression(mat,u.MaterialExpressionMultiply)
    lib.connect_material_expressions(tex,'RGB',mix,'A');lib.connect_material_expressions(tint,'',mix,'B')
    lib.connect_material_property(mix,'',u.MaterialProperty.MP_BASE_COLOR)
    rough=lib.create_material_expression(mat,u.MaterialExpressionConstant);rough.r=.91
    lib.connect_material_property(rough,'',u.MaterialProperty.MP_ROUGHNESS)
    lib.recompile_material(mat)
    assert u.EditorAssetLibrary.save_loaded_asset(mat,False)
    return mat


def import_all():
    manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
    assert len(manifest['assets'])==6
    ground=u.load_asset('/Game/Airport/Materials/MI_boden_main_boden_beton_01_950f5b10')
    parameters=[];parent=ground
    while isinstance(parent,u.MaterialInstanceConstant):
        for value in parent.get_editor_property('texture_parameter_values'):
            parameters.append((str(value.parameter_info.name),value.parameter_value))
        parent=parent.get_editor_property('parent')
    write('surface-texture-parameters.json',dict(parameters=[dict(name=n,texture=asset(t)) for n,t in parameters]))
    texture=next((t for n,t in parameters if t and any(x in n.lower() for x in ('base','diff','albedo','main','color')) and not any(x in n.lower() for x in ('normal','rough','metal'))),None)
    assert texture,('No unambiguous base-color texture parameter',[(n,asset(t)) for n,t in parameters])
    metal_path=DEST+'/Materials/M_TornNeutralMetal'
    assert not u.EditorAssetLibrary.does_asset_exist(metal_path)
    metal=u.AssetToolsHelpers.get_asset_tools().create_asset('M_TornNeutralMetal',DEST+'/Materials',u.Material,u.MaterialFactoryNew())
    lib=u.MaterialEditingLibrary
    color=lib.create_material_expression(metal,u.MaterialExpressionConstant3Vector);color.constant=u.LinearColor(.27,.25,.22)
    lib.connect_material_property(color,'',u.MaterialProperty.MP_BASE_COLOR)
    for prop,value in ((u.MaterialProperty.MP_ROUGHNESS,.74),(u.MaterialProperty.MP_METALLIC,.62)):
        scalar=lib.create_material_expression(metal,u.MaterialExpressionConstant);scalar.r=value
        lib.connect_material_property(scalar,'',prop)
    lib.recompile_material(metal);assert u.EditorAssetLibrary.save_loaded_asset(metal,False)
    mats={
        'WeatheredAsphalt':runway_material('M_Runway_BrokenSkin',(.67,.65,.61),texture),
        'ExposedAggregate':runway_material('M_Runway_ExposedAggregate',(.31,.29,.25),texture),
        'ConcreteFragments':runway_material('M_Runway_ConcreteFragments',(.87,.84,.77),texture)}
    imported=[]
    for row in manifest['assets']:
        fbx=SOURCE/row['fbx'];assert sha(fbx)==row['fbx_sha256']
        path=DEST+'/'+row['name']
        assert not u.EditorAssetLibrary.does_asset_exist(path),('Asset already exists',path)
        options=u.FbxImportUI();options.automated_import_should_detect_type=False
        options.mesh_type_to_import=u.FBXImportType.FBXIT_STATIC_MESH
        options.import_as_skeletal=options.import_materials=options.import_textures=False
        data=options.static_mesh_import_data;data.combine_meshes=True;data.auto_generate_collision=False;data.generate_lightmap_u_vs=False
        task=u.AssetImportTask();task.filename=str(fbx);task.destination_path=DEST;task.destination_name=row['name']
        task.options=options;task.automated=True;task.replace_existing=False;task.save=False
        u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        mesh=u.load_asset(path);assert mesh
        for i,slot in enumerate(mesh.static_materials):
            name=str(slot.material_slot_name)
            material=(metal if name=='TornMetal' else u.load_asset(HANGAR_MATERIALS[name])) if row['kind']=='hangar' else mats[name]
            assert material;mesh.set_material(i,material)
        mesh.get_editor_property('body_setup').set_editor_property('collision_trace_flag',u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        box=mesh.get_bounding_box()
        expected_min=[row['local_min_m'][0]*100,-row['local_max_m'][1]*100,row['local_min_m'][2]*100]
        expected_max=[row['local_max_m'][0]*100,-row['local_min_m'][1]*100,row['local_max_m'][2]*100]
        assert max(abs(a-b) for a,b in zip(list(box.min.to_tuple())+list(box.max.to_tuple()),expected_min+expected_max))<.1
        u.EditorAssetLibrary.set_metadata_tag(mesh,'LineFBXSHA256',row['fbx_sha256'])
        assert u.EditorAssetLibrary.save_loaded_asset(mesh,False)
        imported.append(dict(name=row['name'],mesh=path,fbx_sha256=row['fbx_sha256']))
    write('import.json',report(assets=imported,map_saved=False))


def make_actor(mesh,name,location,scale=(1,1,1),intact=False):
    a=ACTORS.spawn_actor_from_class(u.StaticMeshActor,u.Vector(*(k*100 for k in location)),u.Rotator())
    a.set_actor_label(name);a.set_folder_path(FOLDER)
    a.tags=[u.Name('AirportLineInspection'),u.Name('LineAsset='+name)]
    a.set_actor_scale3d(u.Vector(*scale))
    c=a.static_mesh_component;c.set_static_mesh(mesh);c.set_collision_profile_name('BlockAll')
    if intact:
        for i,path in enumerate(HANGAR_MATERIALS.values()):c.set_material(i,u.load_asset(path))
    return a


def plans():
    return (
        ('Runway_D1_Main','沿线_跑道_001_轻损',[-605,-1145,0],(1,1,1)),
        ('Runway_D2_Main','沿线_跑道_001_重损',[-605,-1060,0],(1,1,1)),
        ('Runway_D1_Heldout','沿线_跑道_002_轻损',[-605,-220,0],(1,1,1)),
        ('Runway_D2_Heldout','沿线_跑道_002_重损',[-605,-165,0],(1,1,1)),
        ('Hangar_Line_Long','沿线_机库_001_长檐',[-170,1150,0],(.38,80/97.69249725341797,.48)),
        ('Hangar_Line_Gap_Damaged','沿线_机库_002_破损栋',[-170,1264,0],(.38,60/97.69249725341797,.48)),
        ('INTACT','沿线_机库_002_完好栋',[-170,1336,0],(.38,60/97.69249725341797,.48)),
        ('Hangar_Line_Long','沿线_机库_003_破损栋',[-175.31,1408.9444941959434,0],(.28,58/97.69249725341797,.48)))


def trace(x,y,start=80):
    hit=u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),u.Vector(x*100,y*100,start*100),u.Vector(x*100,y*100,-300),
        u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,[],u.DrawDebugTrace.NONE,True)
    if not hit:return None
    p=hit.to_tuple();c=next((v for v in p if isinstance(v,u.StaticMeshComponent)),None)
    material,section=c.get_material_from_collision_face_index(p[-3]) if c and p[-3]>=0 else (None,None)
    return dict(xyz_m=[q/100 for q in p[5].to_tuple()],actor=c.get_owner().get_name() if c else None,material=asset(material))


def siting():
    before=snapshot();assert before==read('scene-after.json')
    mesh=u.load_asset(DEST+'/Hangar_Line_Long');assert mesh
    box=mesh.get_bounding_box();scale=(.28,58/97.69249725341797,.48)
    location=(-175.31,1336+46.1349983215332*(60/97.69249725341797)+14+51.557498931884766*scale[1],0)
    low=[location[i]+box.min.to_tuple()[i]*scale[i]/100 for i in range(3)]
    high=[location[i]+box.max.to_tuple()[i]*scale[i]/100 for i in range(3)]
    overlaps=[]
    for name,row in before.items():
        if not row['components']:continue
        center,extent=row['center_m'],row['extent_m']
        if extent[2]<.4 or max(extent[:2])>500:continue
        if all(low[i]-(1 if i<2 else 0)<center[i]+extent[i] and high[i]+(1 if i<2 else 0)>center[i]-extent[i] for i in range(3)):
            overlaps.append(name)
    ground=[trace(low[0]+(high[0]-low[0])*i/4,low[1]+(high[1]-low[1])*j/4) for i in range(5) for j in range(5)]
    write('siting.json',report(location_m=location,scale=scale,min_m=low,max_m=high,overlaps=overlaps,ground_samples=ground,map_saved=False))
    assert not overlaps,('Third building overlaps existing scenery',overlaps)
    allowed=('boden_beton','rollfeld_fahrbahn_01')
    assert all(hit and abs(hit['xyz_m'][2])<.02 and any(token in (hit['material'] or '') for token in allowed) for hit in ground),'Third building needs flat verified hardstand'
    assert snapshot()==before


def validate():
    now=snapshot();new=original_unchanged(now);assert len(new)==8
    expected={p[1]:p for p in plans()};lookup={a.get_actor_label():a for a in ACTORS.get_all_level_actors() if a.get_name() in new}
    assert set(lookup)==set(expected)
    for label,a in lookup.items():
        name,_,location,scale=expected[label]
        assert max(abs(v-k*100) for v,k in zip(a.get_actor_location().to_tuple(),location))<.01
        assert max(abs(v-k) for v,k in zip(a.get_actor_scale3d().to_tuple(),scale))<1e-6
        assert str(a.get_folder_path())==FOLDER
        assert 'ResearchTarget' not in [str(t) for t in a.tags]
        c=a.static_mesh_component
        assert asset(c.static_mesh)==(INTACT if name=='INTACT' else DEST+'/'+name)
        assert str(c.get_collision_profile_name())=='BlockAll'
        assert all(m and 'WorldGrid' not in m.get_name() for m in c.get_materials())
        center,extent=a.get_actor_bounds(False)
        assert abs((center.z-extent.z)/100)<.011
        # Check the actual new footprint and a 1-metre separation from scenery.
        for other,ref in read('scene-before.json').items():
            if not ref['components']:continue
            oc,oe=ref['center_m'],ref['extent_m']
            if oe[2]<.4 or max(oe[:2])>500:continue
            if all(abs(center.to_tuple()[i]/100-oc[i])<extent.to_tuple()[i]/100+oe[i]+(1 if i<2 else 0) for i in range(3)):
                raise AssertionError(('New footprint overlaps original scenery',label,other))
    rays=[]
    for name,label,location,scale in plans():
        if name.startswith('Runway'):
            hit=trace(location[0],location[1]);assert hit and hit['actor']==lookup[label].get_name()
            assert .02<hit['xyz_m'][2]<.1
            rays.append(dict(label=label,center=hit))
    return dict(original_actor_count=7946,original_target_count=53,new_actor_count=8,total_actor_count=len(now),
        original_actors_unchanged=True,new_actors={label:a.get_name() for label,a in lookup.items()},surface_checks=rays,
        flight_validated=False,depth_sensor_validated=False)


def line_spec(origin,length,z,standoff=22):
    return dict(building_origin_ue_m=origin,axis_x_ue=[0,1,0],axis_y_ue=[-1,0,0],
        eave_y_offset_m=0,eave_z_ue_m=z,s_min_m=0,s_max_m=length,local_x_at_s0_m=0,
        flight_standoff_y_m=standoff,flight_z_ue_m=z+17,camera_pitch_deg=-38,
        cruise_speed_mps=2.5,sample_spacing_m=2.5,coverage_bin_m=.5,max_gsd_cm=3)


def metadata():
    manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
    by_name={r['name']:r for r in manifest['assets']};lines=[]
    measured=json.loads((SOURCE/'measured-eave-profiles.json').read_text(encoding='utf8'))
    assert measured['manifest_sha256']==sha(SOURCE/'manifest.json')
    profiles={r['name']:r for r in measured['assets']}
    for name,start,length,patches in (
        ('AIRPORT-RUNWAY-MAIN',[-605,-1200,0],200,(('Runway_D1_Main',55,'D1'),('Runway_D2_Main',140,'D2'))),
        ('AIRPORT-RUNWAY-HELDOUT',[-605,-250,0],120,(('Runway_D1_Heldout',30,'D1'),('Runway_D2_Heldout',85,'D2'))),
        ('AIRPORT-RUNWAY-INTACT',[-605,100,0],100,())):
        intervals=[];segments=[];last=0
        for mesh,s,severity in patches:
            row=by_name[mesh];a=s-row['local_max_m'][1];b=s-row['local_min_m'][1]
            if a>last:segments.append(dict(state='intact',s_start_m=last,s_end_m=a))
            segments.append(dict(state='damaged',severity=severity,s_start_m=a,s_end_m=b,asset=mesh,
                measured_height_range_m=[row['local_min_m'][2],row['local_max_m'][2]]))
            intervals.append([a,b]);last=b
        segments.append(dict(state='intact',s_start_m=last,s_end_m=length))
        lines.append(dict(line_id=name,surface_mode='ground',line_spec=line_spec(start,length,0,0),
            evaluation_gt=dict(segments=segments,damage_intervals_m=intervals),task_setup='pending'))
    for name,asset_name,cy,length,gap in (
        ('AIRPORT-EAVE-LONG','Hangar_Line_Long',1150,80,False),
        ('AIRPORT-EAVE-GAP','Hangar_Line_Gap_Damaged',1264,204,True)):
        row=by_name[asset_name];sy=row['actor_scale'][1]
        start=[-170+row['eave_local_x_blender_m']*.38,cy-row['reference_s0_blender_y_m']*sy,0]
        profile=profiles[asset_name];assert profile['fbx_sha256']==row['fbx_sha256']
        damage=profile['damage_intervals_m'];segments=json.loads(json.dumps(profile['segments']))
        if gap:
            segments.extend((dict(state='gap',s_start_m=60,s_end_m=72),dict(state='intact',s_start_m=72,s_end_m=132),dict(state='gap',s_start_m=132,s_end_m=146)))
            for segment in profiles['Hangar_Line_Long']['segments']:
                shifted=dict(segment,s_start_m=146+segment['s_start_m']*58/80,s_end_m=146+segment['s_end_m']*58/80)
                segments.append(shifted)
            damage=[[segment['s_start_m'],segment['s_end_m']] for segment in segments if segment['state']=='damaged']
        lines.append(dict(line_id=name,surface_mode='eave',line_spec=line_spec(start,length,row['eave_height_world_m']),
            evaluation_gt=dict(segments=segments,damage_intervals_m=damage),task_setup='pending',
            source_fbx_sha256=row['fbx_sha256'],design_intervals_m=row['damage_intervals_m'],
            interval_endpoint_resolution_m=profile['interval_endpoint_resolution_m'],truth_definition=profile['definition'],
            building_spans_m=([[0,60],[72,132],[146,204]] if gap else [[0,80]]),
            damaged_building_spans_m=([[0,60],[146,204]] if gap else [[0,80]]),
            intact_building_spans_m=([[72,132]] if gap else []),
            additional_scaled_source=(dict(asset='Hangar_Line_Long',fbx_sha256=by_name['Hangar_Line_Long']['fbx_sha256'],length_scale=58/80,width_scale=.28/.38) if gap else None)))
    controls=json.loads((OUT.parent/'existing-eave-profiles.json').read_text(encoding='utf8'))
    control=next(r for r in controls['lines'] if r['target_id']=='13-hangar-4321')
    control={k:v for k,v in control.items() if k!='samples'}
    control.update(surface_mode='eave',task_setup='pending',ue_collision_profile_validated=False)
    lines.append(control)
    return dict(scene='Airport',original_roster_count=53,independent_group=True,new_actor_count=8,lines=lines,
        new_line_count=5,readonly_existing_line_count=1,
        existing_control_intervals_status='offline_measured_pending_ue',flight_validated=False,depth_sensor_validated=False,
        rgb_resolution=[1920,1080],depth_resolution=[640,360],horizontal_fov_deg=90,
        nadir_20m_rgb_gsd_cm=40/1920*100,nadir_20m_depth_gsd_cm=40/640*100)


def extend():
    catalog=metadata();before=snapshot();assert before==read('scene-after.json')
    assert len(original_unchanged(before))==7
    site=read('siting.json');assert not site['overlaps']
    name,label,location,scale=plans()[-1]
    assert list(location)==site['location_m'] and list(scale)==site['scale']
    mesh=u.load_asset(DEST+'/'+name);assert mesh
    actor=make_actor(mesh,label,location,scale)
    result=validate();current=snapshot()
    for key,value in before.items():assert current[key]==value,('Extension changed existing object',key)
    assert set(current)-set(before)=={actor.get_name()}
    assert LEVEL.save_current_level()
    write('scene-after.json',current);write('line-catalog.json',catalog)
    write('apply.json',report(**result,map_saved=True,extension_only=True,preserved_previous_line_actors=7))
    write('extend.json',report(**result,map_saved=True,new_actor=actor.get_name()))


def apply():
    catalog=metadata()  # All required truth inputs must be valid before map save.
    current=snapshot();added=original_unchanged(current)
    if added:assert current==read('scene-after.json'),'Scene changed since prior line save'
    else:assert current==read('scene-before.json')
    lookup={a.get_actor_label():a for a in ACTORS.get_all_level_actors() if a.get_name() in added}
    if added:assert set(lookup)=={p[1] for p in plans()}
    for name,label,location,scale in plans():
        mesh=u.load_asset(INTACT if name=='INTACT' else DEST+'/'+name);assert mesh
        if label in lookup:
            a=lookup[label];a.modify();a.static_mesh_component.set_static_mesh(mesh)
            if name!='INTACT':a.static_mesh_component.set_editor_property('override_materials',[])
        else:make_actor(mesh,label,location,scale,intact=name=='INTACT')
    result=validate();assert LEVEL.save_current_level()
    write('scene-after.json',snapshot());write('line-catalog.json',catalog);write('apply.json',report(**result,map_saved=True))


def eave_sample_xy(origin,axis_x,axis_y,s,x,legacy=False):
    # New lines look outward toward -X; moving Blender x toward the interior
    # is the opposite of that outward axis. Existing control uses the +X eave.
    lateral=x-52 if legacy else -(x+53.1)*.38
    return [origin[i]+s*axis_x[i]+lateral*axis_y[i] for i in range(2)]


def geometry_audit():
    catalog=read('line-catalog.json');measurements=[];corridors=[]
    profiles=json.loads((SOURCE/'measured-eave-profiles.json').read_text(encoding='utf8'))
    sources={r['name']:r for r in json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))['assets']}
    for line in catalog['lines']:
        spec=line['line_spec'];origin=spec['building_origin_ue_m'];ex=spec['axis_x_ue'];ey=spec['axis_y_ue']
        if line['surface_mode']=='eave':
            legacy=line.get('readonly_existing',False)
            if legacy:
                profile=next(r for r in json.loads((OUT.parent/'existing-eave-profiles.json').read_text(encoding='utf8'))['lines'] if r['target_id']==line['target_id'])
                samples=profile['samples'];xs=(48.,50.,52.)
            else:
                name='Hangar_Line_Long' if line['line_id']=='AIRPORT-EAVE-LONG' else 'Hangar_Line_Gap_Damaged'
                profile=next(r for r in profiles['assets'] if r['name']==name);samples=profile['samples'];xs=(-50.,-44.,-36.)
            mismatch=[];actual=[]
            for sample in samples:
                s=sample['s_m'];hits=[];physical_mismatch=False
                for index,x in enumerate(xs):
                    wx,wy=eave_sample_xy(origin,ex,ey,s,x,legacy)
                    hit=trace(wx,wy)
                    z=hit['xyz_m'][2] if hit else None
                    if legacy:
                        missing=z is None or z<35.05826-.17633*x-1
                    else:
                        reference=sample['hits'][index];expected_z=reference['first_hit_z_world_m']
                        # No FBX hit can legitimately become a ground hit below
                        # the roof. Retained mesh surfaces must agree within 2cm.
                        if expected_z is not None:
                            physical_mismatch|=z is None or abs(z-expected_z)>.02
                        else:physical_mismatch|=z is not None and z>1
                        missing=reference['roof_cover_missing_or_displaced']
                    hits.append(dict(x_reference_m=x,first_hit=hit,roof_missing_or_displaced=missing))
                damaged=sum(h['roof_missing_or_displaced'] for h in hits)>=2
                expected=sample['missing_roof_majority'] if legacy else sample['damaged']
                if physical_mismatch or damaged!=expected:mismatch.append(s)
                actual.append(dict(s_m=s,damaged=damaged,hits=hits))
            measurements.append(dict(line_id=line['line_id'],sample_count=len(samples),mismatch_s_m=mismatch,samples=actual))
        # Finite collision-line lattice around the proposed corridor, not a
        # continuous swept-volume certificate or an actual flight test.
        standoffs=(16.,22.,28.) if line['surface_mode']=='eave' else (0.,)
        heights=(spec['flight_z_ue_m']-1,spec['flight_z_ue_m'],spec['flight_z_ue_m']+1)
        blocked=[];count=0
        for lateral in standoffs:
            for z in heights:
                start=u.Vector((origin[0]+lateral*ey[0])*100,(origin[1]+lateral*ey[1])*100,z*100)
                end=start+u.Vector(ex[0]*spec['s_max_m']*100,ex[1]*spec['s_max_m']*100,0)
                hit=u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),start,end,u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,[],u.DrawDebugTrace.NONE,True)
                count+=1
                if hit:blocked.append(dict(standoff_m=lateral,z_m=z,hit=str(hit)))
        corridors.append(dict(line_id=line['line_id'],horizontal_ray_count=count,blocked=blocked,flight_validated=False))
    # Verify the narrower third building using the same measured FBX at its
    # exact scaled coordinates, including physical supports and lifted sheets.
    third=plans()[-1];name,label,location,scale=third
    profile=next(row for row in profiles['assets'] if row['name']==name)
    source=sources[name];mismatch=[];samples=[]
    for sample in profile['samples']:
        local_s=sample['s_m']*58/80;y=source['reference_s0_blender_y_m']-sample['s_m']/source['actor_scale'][1]
        hits=[];bad=False
        for reference in sample['hits']:
            x=reference['x_blender_m'];hit=trace(location[0]+x*scale[0],location[1]-y*scale[1])
            z=hit['xyz_m'][2] if hit else None;expected=reference['first_hit_z_world_m']
            bad|=(z is None or abs(z-expected)>.02) if expected is not None else (z is not None and z>1)
            hits.append(hit)
        if bad:mismatch.append(local_s)
        samples.append(dict(s_m=146+local_s,hits=hits))
    measurements.append(dict(line_id='AIRPORT-EAVE-GAP-THIRD',sample_count=len(samples),mismatch_s_m=mismatch,samples=samples))
    # Gap must be open ground; a roof/wall here is not an intact control.
    gap_line=next(row for row in catalog['lines'] if row['line_id']=='AIRPORT-EAVE-GAP');origin=gap_line['line_spec']['building_origin_ue_m']
    gap_checks=[]
    for a,b in ((60,72),(132,146)):
        for s in (a+1,(a+b)/2,b-1):
            for x in (-188,-180,-172):
                hit=trace(x,origin[1]+s);assert hit and abs(hit['xyz_m'][2])<.02,('Gap not open ground',s,x,hit)
                gap_checks.append(dict(s_m=s,x_m=x,hit=hit))
    intact_checks=[]
    for s in (82,102,122):
        for x in (-188,-180,-172):
            hit=trace(x,origin[1]+s);assert hit and hit['actor']=='StaticMeshActor_7905' and hit['xyz_m'][2]>10,('Intact building missing',s,x,hit)
            intact_checks.append(dict(s_m=s,x_m=x,hit=hit))
    relief=[]
    for name,label,location,scale in plans():
        if not name.startswith('Runway'):continue
        row=sources[name];peak=[trace(location[0]+v[0],location[1]+v[1]) for v in ((0,0),(.7,0),(-.7,0),(0,1),(0,-1))]
        relief.append(dict(asset=name,fbx_sha256=row['fbx_sha256'],geometry_z_range_m=[row['local_min_m'][2],row['local_max_m'][2]],rays=peak))
    output=report(eaves=measurements,corridors=corridors,gap_checks=gap_checks,intact_checks=intact_checks,runway_relief=relief,flight_validated=False,depth_sensor_validated=False,map_saved=False)
    write('geometry-audit.json',output)
    assert all(not r['mismatch_s_m'] for r in measurements),'UE eave samples differ from measured FBX'
    # Existing control may have scenery in its corridor; report rather than
    # moving any old object to make that control pass.
    assert all(not r['blocked'] for r in corridors if not r['line_id'].startswith('AIRPORT-EXISTING')),'New-line sampled corridor blocked'
    return dict(eave_profiles_match=True,new_corridor_lattice_clear=True,existing_corridor_lattice_clear=not corridors[-1]['blocked'])


def verify():
    previous=read('apply.json');assert previous['run_id']!=CFG['run_id'] and previous['pid']!=os.getpid()
    assert snapshot()==read('scene-after.json')
    result=validate();result.update(geometry_audit())
    assert snapshot()==read('scene-after.json')
    write('verify.json',report(**result,cold_reopen=True,map_saved=False))


def capture():
    before=snapshot();added=original_unchanged(before)
    expected=read('scene-after.json')
    assert all(before[name]==expected[name] for name in added),'Line actor changed before capture'
    lookup={a.get_actor_label():a for a in ACTORS.get_all_level_actors()}
    jobs=[]
    for name,label,location,scale in plans():
        a=lookup[label];center,extent=a.get_actor_bounds(False)
        aim=[k/100 for k in center.to_tuple()]
        if name.startswith('Runway'):
            for height in (20,25):jobs.append(dict(file=name+'-nadir-'+str(height)+'.png',eye_m=[location[0],location[1],height],aim_m=[location[0],location[1],0]))
            jobs.append(dict(file=name+'-oblique.png',eye_m=[location[0]-17,location[1]-8,18],aim_m=[location[0],location[1],0]))
        else:
            jobs.append(dict(file=name+'-'+a.get_name()+'-overview.png',eye_m=[aim[0]-55,aim[1]-25,46],aim_m=aim))
    for line in read('line-catalog.json')['lines']:
        if line['surface_mode']!='eave':continue
        spec=line['line_spec'];origin=spec['building_origin_ue_m']
        positions=(10,22,29,44,60,66,95,138,160,165,170,180,188,201) if line['line_id']=='AIRPORT-EAVE-GAP' else (10,22,29,44,60,66,95)
        for s in positions:
            if s>spec['s_max_m']:continue
            ex=spec['axis_x_ue'];ey=spec['axis_y_ue']
            target=[origin[0]+s*ex[0],origin[1]+s*ex[1],spec['eave_z_ue_m']+1]
            jobs.append(dict(file=line['line_id']+'-s'+str(s)+'.png',eye_m=[target[0]+22*ey[0],target[1]+22*ey[1],target[2]+17],aim_m=target))
    assert len(jobs)==len({job['file'] for job in jobs}),'Duplicate capture filenames'
    images=OUT/'captures';images.mkdir(exist_ok=True)
    camera=ACTORS.spawn_actor_from_class(u.CameraActor,u.Vector(0,0,10000),u.Rotator())
    component=camera.get_component_by_class(u.CameraComponent);component.set_field_of_view(90.)
    component.set_editor_property('aspect_ratio',1920/1080)
    state=dict(index=0,phase='pose',stamp=time.monotonic())
    def tick(_dt):
        try:
            if time.monotonic()-state['stamp']<1:return
            job=jobs[state['index']];path=images/job['file']
            if state['phase']=='pose':
                eye=u.Vector(*(k*100 for k in job['eye_m']));aim=u.Vector(*(k*100 for k in job['aim_m']))
                rot=u.MathLibrary.find_look_at_rotation(eye,aim)
                camera.set_actor_location(eye,False,True);camera.set_actor_rotation(rot,False)
                EDITOR.set_level_viewport_camera_info(eye,rot);state['phase']='capture'
            elif state['phase']=='capture':
                state['previous']=path.stat().st_mtime_ns if path.exists() else 0
                u.AutomationLibrary.take_high_res_screenshot(1920,1080,path.as_posix(),camera=camera,delay=.3)
                state['phase']='wait'
            elif path.exists() and path.stat().st_size>1000 and path.stat().st_mtime_ns>state['previous']:
                state['index']+=1
                if state['index']==len(jobs):
                    ACTORS.destroy_actor(camera);after=snapshot();original_unchanged(after)
                    assert all(after[name]==before[name] for name in added),'Line actor changed during capture'
                    write('capture.json',report(count=len(jobs),unique_file_count=len({j['file'] for j in jobs}),views=jobs,resolution=[1920,1080],horizontal_fov_deg=90,map_saved=False,depth_sensor_validated=False))
                    u.unregister_slate_post_tick_callback(handle);u.SystemLibrary.quit_editor();return
                state['phase']='pose'
            elif time.monotonic()-state['stamp']>60:raise RuntimeError('Screenshot timeout '+job['file'])
            else:return
            state['stamp']=time.monotonic()
        except Exception:
            write('capture-error.json',report(traceback=traceback.format_exc()))
            ACTORS.destroy_actor(camera);u.unregister_slate_post_tick_callback(handle);u.SystemLibrary.quit_editor()
    handle=u.register_slate_post_tick_callback(tick)


if __name__=='__main__':
    try:globals()[CFG['mode'] if CFG['mode']!='import' else 'import_all']()
    except Exception:
        write(CFG['mode']+'-error.json',report(traceback=traceback.format_exc()))
        u.log_error(traceback.format_exc());u.SystemLibrary.quit_editor();raise
    else:
        if CFG['mode']!='capture':u.SystemLibrary.quit_editor()
