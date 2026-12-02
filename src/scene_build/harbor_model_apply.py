"""UE5.2 harbor mesh refinement: inventory/apply/cold verify/GPU capture.

Driven by run_harbor_models_ue.py and its adjacent JSON config. Import may run
in separate batches on Entry before apply; verification never imports. All original
actors, labels, tags, folders and transforms are retained. Only the 22 damaged
research actors outside the two passage controls may change meshes. Original
mesh assets are never overwritten.
"""
import hashlib
import json
import math
import os
import time
import traceback
from collections import Counter
from pathlib import Path

import unreal as u

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / 'harbor-model-config.json').read_text(encoding='utf8'))
OUT = Path(CFG['results'])
SOURCE = Path(CFG['source'])
MAP = '/Game/CoastalHarbor/Maps/CoastalHarbor'
DEST = '/Game/CoastalHarbor/ModelRefinement'
TAG = 'ResearchTarget36'
# The checked-in/source FBX does not exactly match these installed collision
# controls. Keep their original UE assets; cosmetic changes must not affect entry.
PROTECTED_TARGETS = {'Building_095', 'Building_098'}
ACTORS = u.get_editor_subsystem(u.EditorActorSubsystem)
EDITOR = u.get_editor_subsystem(u.UnrealEditorSubsystem)
LEVEL = u.get_editor_subsystem(u.LevelEditorSubsystem)
ROWS = json.loads((BASE / 'harbor-model-truth.json').read_text(encoding='utf8'))['targets']
OUT.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    (OUT / path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')


def asset_path(asset):
    return asset.get_path_name().split('.')[0] if asset else None


def xyz(v):
    return [float(k) for k in (v.x, v.y, v.z)]


def transform(a):
    r = a.get_actor_rotation()
    return dict(location_cm=xyz(a.get_actor_location()),
                rotation_deg=dict(pitch=r.pitch, yaw=r.yaw, roll=r.roll),
                scale=xyz(a.get_actor_scale3d()))


def mesh_components(a):
    return [c for cls in (u.StaticMeshComponent, u.SkeletalMeshComponent)
            for c in a.get_components_by_class(cls)]


def component_record(c):
    mesh = c.static_mesh if isinstance(c, u.StaticMeshComponent) else c.get_skinned_asset()
    result = dict(name=c.get_name(), mesh=asset_path(mesh),
                  materials=[asset_path(m) for m in c.get_materials()],
                  collision_enabled=str(c.get_collision_enabled()),
                  collision_profile=str(c.get_collision_profile_name()))
    if isinstance(mesh, u.StaticMesh):
        box = mesh.get_bounding_box()
        body = mesh.get_editor_property('body_setup')
        result.update(slots=[dict(name=str(s.material_slot_name),
                                  material=asset_path(s.material_interface))
                             for s in mesh.static_materials],
                      local_bounds_cm=dict(min=xyz(box.min), max=xyz(box.max)),
                      collision_trace=str(body.get_editor_property('collision_trace_flag')) if body else None,
                      source_sha256=u.EditorAssetLibrary.get_metadata_tag(mesh, 'HarborRefinedSourceSHA256'))
    return result


def actor_record(a):
    center, extent = a.get_actor_bounds(False)
    return dict(actor=a.get_name(), actor_path=a.get_path_name(),
                label=a.get_actor_label(), tags=[str(t) for t in a.tags],
                folder=str(a.get_folder_path()), transform=transform(a),
                center_cm=xyz(center), dimensions_m=[k * .02 for k in xyz(extent)],
                components=[component_record(c) for c in mesh_components(a)])


def scene_snapshot():
    return {a.get_name(): actor_record(a) for a in ACTORS.get_all_level_actors()}


def target_actors():
    all_actors = ACTORS.get_all_level_actors()
    by_name = {a.get_name(): a for a in all_actors}
    found = {}
    for row in ROWS:
        actor = by_name.get(row['actor'])
        assert actor is not None, row['target_id']
        assert actor.get_actor_label() == row['actor_label'], row['target_id']
        assert actor.get_path_name() == row['actor_path'], row['target_id']
        assert TAG in {str(t) for t in actor.tags}, row['target_id']
        found[row['target_id']] = actor
    tagged = {a.get_name() for a in all_actors if TAG in {str(t) for t in a.tags}}
    assert tagged == {a.get_name() for a in found.values()} and len(found) == 36, tagged
    assert Counter((r['category'], r['severity']) for r in ROWS) == {
        (c, s): 4 for c in ('building', 'vessel', 'vehicle') for s in ('D0', 'D1', 'D2')}
    return found


def target_report(lookup):
    return [dict(target_id=r['target_id'], category=r['category'], severity=r['severity'],
                 **actor_record(lookup[r['target_id']])) for r in ROWS]


def manifest():
    rows = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
    assert isinstance(rows, list) and rows
    ids = [i for r in rows for i in r['target_ids']]
    damaged = {r['target_id'] for r in ROWS if r['severity'] != 'D0' and r['target_id'] not in PROTECTED_TARGETS}
    assert len(ids) == len(set(ids)) == 22 and set(ids) == damaged, ids
    assert len({r['name'] for r in rows}) == len(rows)
    for row in rows:
        assert row['name'].startswith('HarborRefined_') and '/' not in row['name'] and '\\' not in row['name']
        assert (SOURCE / (row['name'] + '.fbx')).is_file(), row['name']
        assert row['source_asset'].startswith('/Game/CoastalHarbor/'), row
    return rows


def material_source(row):
    source = row.get('material_source') or row['source_asset']
    assert isinstance(source, str) and source.startswith('/Game/CoastalHarbor/'), source
    original = u.load_asset(source)
    assert isinstance(original, u.StaticMesh), source
    return {str(s.material_slot_name): s.material_interface for s in original.static_materials}


def extra_material(slot, create):
    reuse = {'RoofRemnant': 'Roof', 'BrokenTimber': 'Timber'}
    if slot in reuse:
        return u.load_asset('/Game/CoastalHarbor/Materials/M_' + reuse[slot])
    recipes = {'MetalEdge': ((.32, .33, .30), .55, .63),
               'InnerLiner': ((.14, .145, .12), .15, .8)}
    if slot not in recipes:
        return u.load_asset('/Game/CoastalHarbor/Materials/M_' + slot)
    name = 'M_HarborRefined_' + slot
    path = DEST + '/Materials/' + name
    if u.EditorAssetLibrary.does_asset_exist(path):
        return u.load_asset(path)
    assert create, 'Missing persisted material ' + path
    color, metallic, roughness = recipes[slot]
    mat = u.AssetToolsHelpers.get_asset_tools().create_asset(
        name, DEST + '/Materials', u.Material, u.MaterialFactoryNew())
    graph = u.MaterialEditingLibrary
    node = graph.create_material_expression(mat, u.MaterialExpressionConstant3Vector, -350, 0)
    node.set_editor_property('constant', u.LinearColor(*color, 1))
    graph.connect_material_property(node, '', u.MaterialProperty.MP_BASE_COLOR)
    for y, value, prop in ((200, metallic, u.MaterialProperty.MP_METALLIC),
                           (350, roughness, u.MaterialProperty.MP_ROUGHNESS)):
        node = graph.create_material_expression(mat, u.MaterialExpressionConstant, -350, y)
        node.set_editor_property('r', value)
        graph.connect_material_property(node, '', prop)
    graph.recompile_material(mat)
    assert u.EditorAssetLibrary.save_loaded_asset(mat, False)
    return mat


def resolved_materials(row, mesh, create):
    originals = material_source(row)
    result = []
    for slot in mesh.static_materials:
        key = str(slot.material_slot_name)
        mat = originals.get(key) or extra_material(key, create)
        assert mat is not None, (row['name'], key, sorted(originals))
        result.append(mat)
    return result


def import_mesh(row):
    name = row['name']
    path = DEST + '/' + name
    source_file = SOURCE / (name + '.fbx')
    digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    mesh = u.load_asset(path) if u.EditorAssetLibrary.does_asset_exist(path) else None
    if mesh is None or u.EditorAssetLibrary.get_metadata_tag(mesh, 'HarborRefinedSourceSHA256') != digest:
        task = u.AssetImportTask()
        opt = u.FbxImportUI()
        opt.automated_import_should_detect_type = False
        opt.mesh_type_to_import = u.FBXImportType.FBXIT_STATIC_MESH
        opt.import_materials = opt.import_textures = opt.import_as_skeletal = False
        data = opt.static_mesh_import_data
        data.combine_meshes = True
        data.auto_generate_collision = False
        data.generate_lightmap_u_vs = False
        # These are original Color attributes, not a universal damage-mask channel.
        data.vertex_color_import_option = u.VertexColorImportOption.REPLACE
        task.filename, task.destination_path, task.destination_name = str(source_file), DEST, name
        task.options = opt
        task.automated = task.replace_existing = True
        task.save = False
        u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        mesh = u.load_asset(path)
        assert isinstance(mesh, u.StaticMesh), path
    for i, mat in enumerate(resolved_materials(row, mesh, True)):
        mesh.set_material(i, mat)
    mesh.get_editor_property('body_setup').set_editor_property(
        'collision_trace_flag', u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
    u.EditorAssetLibrary.set_metadata_tag(mesh, 'HarborRefinedSourceSHA256', digest)
    assert u.EditorAssetLibrary.save_loaded_asset(mesh, False)
    return mesh


def compare_scene(before, after, rows):
    assert set(before) == set(after), 'Scene actor identities changed'
    mutable = {r['actor'] for r in ROWS if r['severity'] != 'D0' and r['target_id'] not in PROTECTED_TARGETS}
    expected = {target: DEST + '/' + r['name'] for r in rows for target in r['target_ids']}
    ids_by_actor = {r['actor']: r['target_id'] for r in ROWS}
    for name, original in before.items():
        current = after[name]
        if name not in mutable:
            if current != original:
                save_json('snapshot-difference.json', dict(actor=name, before=original, after=current))
            assert current == original, 'Unrelated/D0 actor changed: ' + name
            continue
        for key in ('actor', 'actor_path', 'label', 'tags', 'folder', 'transform'):
            assert current[key] == original[key], (name, key, original[key], current[key])
        assert len(current['components']) == len(original['components']) == 1, name
        c, old = current['components'][0], original['components'][0]
        assert c['name'] == old['name'] and c['mesh'] == expected[ids_by_actor[name]], name
        for key in ('collision_enabled', 'collision_profile'):
            assert c[key] == old[key], (name, key)
        assert all(c['materials']), name
        assert 'USE_COMPLEX_AS_SIMPLE' in c['collision_trace'], (name, c['collision_trace'])
        ratios = [v / old_v for v, old_v in zip(current['dimensions_m'], original['dimensions_m']) if old_v > .01]
        assert all(.75 <= r <= 1.25 for r in ratios), (name, 'dimensions changed >25%', ratios)
    return dict(scene_actor_count=len(after), unchanged_other_actors=len(after) - len(mutable),
                original_actor_identities_retained=True, original_transforms_tags_labels_folders_retained=True,
                d0_unchanged=12, damaged_meshes_replaced=len(mutable),
                original_passage_controls_retained=sorted(PROTECTED_TARGETS))


def planned_views(lookup):
    views = []
    for row in ROWS:
        a = lookup[row['target_id']]
        center, extent = a.get_actor_bounds(False)
        yaw = math.radians(a.get_actor_rotation().yaw)
        forward, right = u.Vector(math.cos(yaw), math.sin(yaw), 0), u.Vector(-math.sin(yaw), math.cos(yaw), 0)
        radius = max(extent.x, extent.y, extent.z)
        # Eye/aim are world positions calculated once from each original local frame.
        # World-up prevents rolled vehicles from putting the camera underground.
        eye = center + forward * (radius * 1.55) + right * (radius * 1.8) + u.Vector(0, 0, radius * 1.7)
        views.append(dict(key=row['target_id'] + '_overview', target_id=row['target_id'],
                          kind='overview', eye_cm=xyz(eye), aim_cm=xyz(center)))
        if row['severity'] == 'D0':
            continue
        aim = center
        distance = max(230, radius * 1.35)
        if row['target_id'] in ('Building_071', 'Building_085'):
            box = a.static_mesh_component.static_mesh.get_bounding_box()
            scale = a.get_actor_scale3d()
            aim = a.get_actor_location() + forward * (box.max.x * scale.x * .65) + right * (box.max.y * scale.y * .91)
            aim += u.Vector(0, 0, (box.max.z - box.min.z) * scale.z * .30)
            distance = max(450, radius * .85)
        elif row['category'] == 'building':
            aim = center + u.Vector(0, 0, extent.z * .48)
            distance = max(650, radius * 1.15)
        elif row['category'] == 'vehicle':
            aim = center + u.Vector(0, 0, extent.z * .18)
            distance = max(240, radius * 1.2)
        eye = aim + forward * (distance * .62) + right * (distance * .90) + u.Vector(0, 0, distance * .92)
        views.append(dict(key=row['target_id'] + '_detail', target_id=row['target_id'],
                          kind='detail', eye_cm=xyz(eye), aim_cm=xyz(aim)))
    assert len(views) == 60
    return views


def evidence(mode, **extra):
    return dict(mode=mode, run_id=CFG['run_id'], pid=os.getpid(), map=MAP,
                timestamp=time.time(), **extra)


def validate_meshes(rows, lookup=None):
    for row in rows:
        mesh = u.load_asset(DEST + '/' + row['name'])
        assert mesh is not None, row['name']
        digest = hashlib.sha256((SOURCE / (row['name'] + '.fbx')).read_bytes()).hexdigest()
        assert u.EditorAssetLibrary.get_metadata_tag(mesh, 'HarborRefinedSourceSHA256') == digest, row['name']
        expected = resolved_materials(row, mesh, False)
        assert [s.material_interface for s in mesh.static_materials] == expected, row['name']
        assert mesh.get_editor_property('asset_import_data').get_editor_property(
            'vertex_color_import_option') == u.VertexColorImportOption.REPLACE, row['name']
        if lookup is not None:
            for target in row['target_ids']:
                comp = lookup[target].static_mesh_component
                assert comp.static_mesh == mesh and list(comp.get_materials()) == expected, target


def main():
    mode = CFG['mode']
    if mode == 'import':
        rows = manifest()
        if CFG.get('assets'):
            selected = set(CFG['assets'])
            rows = [row for row in rows if row['name'] in selected]
            assert {row['name'] for row in rows} == selected, 'Unknown --assets name'
        imported = [asset_path(import_mesh(row)) for row in rows]
        validate_meshes(rows)
        save_json(CFG['report_key'] + '.json', evidence(mode, count=len(imported), assets=imported))
        return
    assert EDITOR.get_editor_world().get_path_name().split('.')[0] == MAP
    lookup = target_actors()
    if mode == 'inventory':
        before = scene_snapshot()
        snapshot_file = OUT / 'harbor-scene-before.json'
        if snapshot_file.exists():
            assert before == json.loads(snapshot_file.read_text(encoding='utf8')), 'Original inventory is immutable'
        else:
            save_json('harbor-scene-before.json', before)
        if not (OUT / 'harbor-capture-views.json').exists():
            save_json('harbor-capture-views.json', planned_views(lookup))
        save_json('harbor-inventory.json', evidence(mode, count=36, actors=target_report(lookup),
                  scene_actor_count=len(before), read_only=True))
        return
    if mode == 'capture':
        start_capture(lookup)
        return
    rows = manifest()
    before = json.loads((OUT / 'harbor-scene-before.json').read_text(encoding='utf8'))
    if mode == 'apply':
        assert scene_snapshot() == before, 'Saved scene no longer equals pre-refinement inventory'
        # Check every current source before importing or mutating any actor.
        for row in rows:
            for target in row['target_ids']:
                current = lookup[target].static_mesh_component.static_mesh
                assert asset_path(current) == row['source_asset'], (target, asset_path(current), row['source_asset'])
        # Large FBXs are imported in separate Entry-world batches, never mid-map mutation.
        validate_meshes(rows)
        meshes = {row['name']: u.load_asset(DEST + '/' + row['name']) for row in rows}
        for row in rows:
            mesh = meshes[row['name']]
            for target in row['target_ids']:
                comp = lookup[target].static_mesh_component
                # Old overrides refer to slot indices, so discard only on replaced components.
                comp.set_editor_property('override_materials', [])
                comp.set_static_mesh(mesh)
        validate_meshes(rows, lookup)
        checks = compare_scene(before, scene_snapshot(), rows)
        assert LEVEL.save_current_level(), 'Map save failed'
    else:
        assert mode == 'verify'
        applied = json.loads((OUT / 'harbor-apply.json').read_text(encoding='utf8'))
        assert applied['pid'] != os.getpid() and applied['run_id'] != CFG['run_id'], 'Independent cold process required'
        validate_meshes(rows, lookup)
        checks = compare_scene(before, scene_snapshot(), rows)
    save_json('harbor-' + mode + '.json', evidence(mode, count=36, actors=target_report(lookup),
              cold_reopen=mode == 'verify', checks=checks))


# Capture uses the same proven viewport screenshot/tick callback as local aircraft.
# No camera actor is spawned, no level asset is saved in this mode.
def start_capture(lookup):
    global JOBS, INDEX, PHASE, SINCE, PREVIOUS_STAMP, CAPTURE_OUT, CAPTURED, CALLBACK
    views = json.loads((OUT / 'harbor-capture-views.json').read_text(encoding='utf8'))
    selected = CFG.get('targets')
    if selected:
        views = [r for r in views if r['target_id'] in selected]
    if CFG.get('representatives'):
        chosen = {'Building_071', 'Building_095', 'Building_098', 'Building_100',
                  'Vessel_002', 'Vessel_035', 'Vessel_034', 'Vessel_032',
                  'Vehicle_002', 'Vehicle_092', 'Vehicle_071', 'Vehicle_090'}
        views = [r for r in views if r['target_id'] in chosen and r['kind'] == 'detail']
    assert views
    JOBS, INDEX, PHASE, CAPTURED = views, 0, 'pose', []
    CAPTURE_OUT = OUT / ('capture-' + CFG['phase'])
    CAPTURE_OUT.mkdir(exist_ok=True)
    SINCE, PREVIOUS_STAMP = time.monotonic(), 0
    u.AutomationLibrary.finish_loading_before_screenshot()
    CALLBACK = u.register_slate_post_tick_callback(capture_tick)


def capture_tick(_dt):
    global INDEX, PHASE, SINCE, PREVIOUS_STAMP
    try:
        elapsed = time.monotonic() - SINCE
        if elapsed < (2.5 if PHASE == 'pose' else 1.5):
            return
        job = JOBS[INDEX]
        file = CAPTURE_OUT / (job['key'] + '.png')
        if PHASE == 'pose':
            eye, aim = u.Vector(*job['eye_cm']), u.Vector(*job['aim_cm'])
            EDITOR.set_level_viewport_camera_info(eye, u.MathLibrary.find_look_at_rotation(eye, aim))
            PHASE = 'capture'
        elif PHASE == 'capture':
            PREVIOUS_STAMP = file.stat().st_mtime_ns if file.exists() else 0
            u.AutomationLibrary.take_high_res_screenshot(1200, 800, file.as_posix(), delay=.3)
            PHASE = 'wait'
        elif file.exists() and file.stat().st_size > 1000 and file.stat().st_mtime_ns > PREVIOUS_STAMP:
            CAPTURED.append(dict(**job, file=file.name, bytes=file.stat().st_size))
            INDEX += 1
            if INDEX == len(JOBS):
                save_json(CFG['report_key'] + '.json', evidence('capture', phase=CFG['phase'],
                          count=len(CAPTURED), views=CAPTURED, read_only=True))
                u.unregister_slate_post_tick_callback(CALLBACK)
                u.SystemLibrary.quit_editor()
                return
            PHASE = 'pose'
        elif elapsed > 45:
            raise RuntimeError('Screenshot did not produce fresh output: ' + job['key'])
        else:
            return
        SINCE = time.monotonic()
    except Exception:
        report_error()
        u.unregister_slate_post_tick_callback(CALLBACK)
        u.SystemLibrary.quit_editor()


def report_error():
    save_json(CFG['report_key'] + '-error.json', evidence(CFG['mode'], traceback=traceback.format_exc()))
    u.log_error(traceback.format_exc())


if __name__ == '__main__':
    try:
        if CFG['mode'] != 'capture':
            u.AutomationLibrary.finish_loading_before_screenshot()
        main()
    except Exception:
        report_error()
        u.SystemLibrary.quit_editor()
        raise
    else:
        if CFG['mode'] != 'capture':
            u.SystemLibrary.quit_editor()
