"""Import and cold-verify the independent 24-aircraft appearance display.

Run in UE on Airport with local-aircraft-config.json beside this script.
Modes: inventory, import, apply, verify. Only a dedicated editor may set quit.
"""
import hashlib
import json
import os
import shutil
import sys
import traceback
from collections import Counter
from pathlib import Path

import unreal as u

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import research_roster as roster

TAG = 'LocalAircraftAppearance24'
DEST = '/Game/Airport/LocalAircraftDamage'
FOLDER = 'Airport/飞机外观展示/八机型三档'
MODELS = ('f-22', 'f-16', 'a-10', 'mig-29', 'su-35', 'su-57', 'f-15', 'f-35')
STATES = ('D0', 'D1', 'D2')
CFG = json.loads((BASE/'local-aircraft-config.json').read_text(encoding='utf8'))
OUT = Path(CFG['results'])
OUT.mkdir(parents=True, exist_ok=True)
ACTORS, LEVEL, EDITOR = roster.ACTORS, roster.LEVEL, roster.EDITOR


def save_json(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')


def snapshot():
    result = {}
    for a in ACTORS.get_all_level_actors():
        if u.Name(TAG) in a.tags:
            continue
        row = dict(label=a.get_actor_label(), tags=[str(t) for t in a.tags],
                   folder=str(a.get_folder_path()),
                   location=list(a.get_actor_location().to_tuple()),
                   rotation=list(a.get_actor_rotation().to_tuple()),
                   scale=list(a.get_actor_scale3d().to_tuple()))
        if isinstance(a, u.StaticMeshActor):
            c = a.static_mesh_component
            row.update(mesh=roster.stem(c.static_mesh) if c.static_mesh else None,
                       materials=[m.get_path_name() if m else None for m in c.get_materials()])
        result[a.get_name()] = row
    return result


def obstacles():
    result = []
    for a in ACTORS.get_all_level_actors():
        if not isinstance(a, u.StaticMeshActor) or u.Name(TAG) in a.tags:
            continue
        c, e = a.get_actor_bounds(False)
        # Ground and scene-wide background geometry are handled by traces.
        if 24 < e.z < 19000 and max(e.x, e.y) < 19000:
            result.append((c.x/100, c.y/100, e.x/100, e.y/100, a.get_name()))
    return result


def placement():
    world = EDITOR.get_editor_world()
    blocks = obstacles()
    # Three adjacent columns are D0/D1/D2, eight rows are aircraft families.
    # Select the whole grid before spawning so traces cannot hit the display.
    for origin_y in range(80, 1450, 40):
        for origin_x in range(80, 1450, 40):
            sites = [(origin_x+i*34, origin_y+j*30) for j in range(8) for i in range(3)]
            if any(abs(x-cx)<15+ex and abs(y-cy)<13+ey
                   for x,y in sites for cx,cy,ex,ey,_ in blocks):
                continue
            positions = []
            for x,y in sites:
                hits = [roster.trace_down(world,x+dx,y+dy) for dx,dy in
                        ((0,0),(-12,-10),(12,-10),(-12,10),(12,10))]
                if any(h is None or '/地面/' not in h[1] for h in hits):
                    break
                heights = [h[0] for h in hits]
                if max(heights)-min(heights)>.10 or abs(heights[0])>.30:
                    break
                positions.append([x,y,heights[0]])
            if len(positions)==24:
                return positions
    raise RuntimeError('No unobstructed 24-aircraft display grid on airport ground')


def asset_signature(asset, file_hash, recipes):
    return hashlib.sha256(json.dumps(dict(fbx=file_hash,materials={str(s.material_slot_name):
        recipes[str(s.material_slot_name)] for s in asset.static_materials}),sort_keys=True).encode()).hexdigest()


def import_mesh(row, source, recipes):
    name = row['replacement']
    path = f'{DEST}/{name}'
    file_hash = hashlib.sha256((source/(name+'.fbx')).read_bytes()).hexdigest()
    mesh = u.load_asset(path) if u.EditorAssetLibrary.does_asset_exist(path) else None
    if mesh and u.EditorAssetLibrary.get_metadata_tag(mesh,'LocalAircraftSourceSHA256')==asset_signature(mesh,file_hash,recipes):
        return mesh
    task = u.AssetImportTask()
    opt = u.FbxImportUI()
    opt.automated_import_should_detect_type = False
    opt.mesh_type_to_import = u.FBXImportType.FBXIT_STATIC_MESH
    opt.import_materials = opt.import_textures = opt.import_as_skeletal = False
    data = opt.static_mesh_import_data
    data.combine_meshes = True
    data.auto_generate_collision = False
    data.generate_lightmap_u_vs = False
    data.vertex_color_import_option = u.VertexColorImportOption.REPLACE
    task.filename, task.destination_path = str(source/(name+'.fbx')), DEST
    task.options = opt
    task.automated = task.replace_existing = True
    task.save = False
    u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    mesh = u.load_asset(path)
    assert mesh is not None, path
    for i, slot in enumerate(mesh.static_materials):
        mesh.set_material(i, roster.airport_material(str(slot.material_slot_name), source, DEST, recipes))
    mesh.get_editor_property('body_setup').set_editor_property(
        'collision_trace_flag', u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    u.EditorAssetLibrary.set_metadata_tag(mesh,'LocalAircraftSourceSHA256',asset_signature(mesh,file_hash,recipes))
    assert u.EditorAssetLibrary.save_loaded_asset(mesh, False)
    return mesh


def verify(rows, recipes):
    actors = [a for a in ACTORS.get_all_level_actors() if u.Name(TAG) in a.tags]
    assert len(actors)==24, len(actors)
    by_label = {a.get_actor_label():a for a in actors}
    assert len(by_label)==24
    result = []
    for row in rows:
        name = row['replacement']
        a = by_label[name]
        mesh = a.static_mesh_component.static_mesh
        assert roster.stem(mesh)==f'{DEST}/{name}'
        fbx_hash=hashlib.sha256((Path(CFG['source'])/(name+'.fbx')).read_bytes()).hexdigest()
        expected_signature=asset_signature(mesh,fbx_hash,recipes)
        assert u.EditorAssetLibrary.get_metadata_tag(mesh,'LocalAircraftSourceSHA256')==expected_signature,name
        assert tuple(a.get_actor_scale3d().to_tuple())==(1,1,1)
        materials = a.static_mesh_component.get_materials()
        assert materials and all(materials), name
        textures, material_checks = [], []
        for i, slot in enumerate(mesh.static_materials):
            recipe = recipes[str(slot.material_slot_name)]
            digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
            expected = u.load_asset(f'{DEST}/M_Fighter_{digest[:12]}')
            assert expected is not None
            assert materials[i]==expected
            material_checks.append(dict(slot=str(slot.material_slot_name),asset=expected.get_path_name(),
                                        vertex_wear=bool(recipe.get('wear_vertex_attribute'))))
            if 'airframe' in recipe.get('original_material','').lower():
                for role in ('texture','normal','metallic_roughness'):
                    assert recipe.get(role), (name,role)
                    texture = u.load_asset(f"{DEST}/{Path(recipe[role]).stem}")
                    assert texture is not None
                    if role!='texture':
                        assert not texture.get_editor_property('srgb')
                    textures.append(texture.get_path_name())
                if row['severity']!='D0':
                    assert recipe.get('wear_vertex_attribute')=='DamageWear'
                    # Inspect the persisted graph; creating a material is forbidden here.
                    expressions = u.MaterialEditingLibrary.get_num_material_expressions(expected)
                    assert expressions>=10, (name,expressions)
        assert len(textures)>=3, name
        center, extent = a.get_actor_bounds(False)
        pos = a.get_actor_location()
        hit = roster.trace_down(EDITOR.get_editor_world(),pos.x/100,pos.y/100,actors)
        assert hit and '/地面/' in hit[1], (name,hit)
        bottom_error = (center.z-extent.z)/100-hit[0]
        assert abs(bottom_error)<.10, (name,bottom_error)
        result.append(dict(model=row['model'],severity=row['severity'],actor=a.get_name(),
                           actor_path=a.get_path_name(),
                           source_asset_signature=expected_signature,
                           label=name,mesh=roster.stem(mesh),xyz_m=roster.vector_m(pos),
                           center_m=roster.vector_m(center),extent_m=roster.vector_m(extent),
                           textures=textures,materials=material_checks,bottom_error_m=bottom_error))
    for i,a in enumerate(result):
        for b in result[i+1:]:
            assert any(abs(a['center_m'][j]-b['center_m'][j])>
                       a['extent_m'][j]+b['extent_m'][j]+2 for j in (0,1)), (a['label'],b['label'])
    before = json.loads((OUT/'scene-before-display.json').read_text(encoding='utf8'))
    assert snapshot()==before, 'Existing airport actors changed'
    assert Counter(r['severity'] for r in result)==dict(D0=8,D1=8,D2=8)
    return result


def main():
    if any(u.Name('LocalAircraftEvaluation24') in a.tags for a in ACTORS.get_all_level_actors()):
        raise RuntimeError('Aircraft are registered evaluation targets. Use evaluation-verify/capture; do not recreate the obsolete display.')
    mode = CFG['mode']
    if mode!='import':
        assert EDITOR.get_editor_world().get_path_name().split('.')[0]=='/Game/Airport/Maps/Airport'
    if mode=='inventory':
        ground=[]
        for a in ACTORS.get_all_level_actors():
            if isinstance(a,u.StaticMeshActor) and a.static_mesh_component.static_mesh:
                path=roster.stem(a.static_mesh_component.static_mesh)
                if '/地面/' in path:
                    c,e=a.get_actor_bounds(False)
                    ground.append(dict(name=a.get_name(),mesh=path,center=roster.vector_m(c),extent=roster.vector_m(e)))
        save_json('display-inventory.json',dict(ground=ground,obstacles=obstacles(),grid=placement()))
        return
    source=Path(CFG['source'])
    rows=json.loads((source/'local-aircraft-geometry.json').read_text())
    recipes=json.loads((source/'fighter-materials.json').read_text())
    if mode=='import':
        selected=CFG['models']
        subset=[r for r in rows if r['model'] in selected]
        assert {(r['model'],r['severity']) for r in subset}=={(m,g) for m in selected for g in STATES}
        imported=[roster.stem(import_mesh(r,source,recipes)) for r in subset]
        save_json('display-'+CFG['report_key']+'.json',dict(pid=os.getpid(),assets=imported,count=len(imported)))
        return
    assert len(rows)==24
    assert {(r['model'],r['severity']) for r in rows}=={(m,g) for m in MODELS for g in STATES}
    rows.sort(key=lambda r:(MODELS.index(r['model']),STATES.index(r['severity'])))
    if mode=='apply':
        project=Path(u.Paths.convert_relative_path_to_full(u.Paths.project_dir()))
        map_file=project/'Content/Airport/Maps/Airport.umap'
        backup=OUT/'Airport-before-display.umap'
        before_path=OUT/'scene-before-display.json'
        if not backup.exists():
            shutil.copy2(map_file,backup)
            save_json('map-backup.json',dict(sha256=hashlib.sha256(backup.read_bytes()).hexdigest()))
        if not before_path.exists():
            save_json('scene-before-display.json',snapshot())
        assert snapshot()==json.loads(before_path.read_text(encoding='utf8'))
        old={a.get_actor_label():a for a in ACTORS.get_all_level_actors() if u.Name(TAG) in a.tags}
        sites=json.loads((OUT/'display-inventory.json').read_text())['grid']
        for row,site in zip(rows,sites):
            mesh=import_mesh(row,source,recipes)
            a=old.get(row['replacement'])
            if a is None:
                a=ACTORS.spawn_actor_from_object(mesh,u.Vector(0,0,0),u.Rotator())
            a.set_actor_label(row['replacement'])
            a.tags=[u.Name(TAG),u.Name('AppearanceOnly')]
            a.set_folder_path(FOLDER+'/'+row['model']+'/'+row['severity'])
            a.static_mesh_component.set_static_mesh(mesh)
            a.set_actor_scale3d(u.Vector(1,1,1))
            a.set_actor_rotation(u.Rotator(),False)
            a.set_actor_location(u.Vector(site[0]*100,site[1]*100,site[2]*100),False,True)
        result=verify(rows,recipes)
        assert LEVEL.save_current_level()
    else:
        assert mode=='verify'
        applied=json.loads((OUT/'display-apply.json').read_text(encoding='utf8'))
        assert applied['pid']!=os.getpid(), 'Cold verification requires a new editor process'
        result=verify(rows,recipes)
    save_json('display-'+mode+'.json',dict(mode=mode,pid=os.getpid(),actors=result,
              count=24,original_scene_unchanged=True,cold_reopen=mode=='verify',appearance_only=True))
    u.log('LOCAL_AIRCRAFT_DISPLAY_OK '+mode+' 24')


if __name__=='__main__':
    try:
        if CFG['mode']!='import':
            u.AutomationLibrary.finish_loading_before_screenshot()
        main()
    except Exception:
        save_json('display-'+CFG.get('report_key',CFG['mode'])+'-error.json',dict(traceback=traceback.format_exc()))
        u.log_error(traceback.format_exc())
        if CFG.get('quit'):
            u.SystemLibrary.quit_editor()
        raise
    else:
        if CFG.get('quit'):
            u.SystemLibrary.quit_editor()
