"""Replace seven obsolete airport aircraft with 24 distributed evaluation targets.

Run through run_local_aircraft_ue.py evaluation-{inventory,apply,verify,capture}.
Inventory is read-only. Apply edits only explicitly inventoried actors and saves once.
"""
import ast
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

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import research_roster as roster

CFG = json.loads((BASE / 'local-aircraft-config.json').read_text(encoding='utf8'))
OUT = Path(CFG['results'])
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = Path(CFG['source'])
TRUTH = json.loads((BASE / 'airport-evaluation-input.json').read_text(encoding='utf8'))
DISPLAY = json.loads((BASE / 'airport-display-input.json').read_text(encoding='utf8'))
ROWS = json.loads((SOURCE / 'local-aircraft-geometry.json').read_text(encoding='utf8'))
RECIPES = json.loads((SOURCE / 'fighter-materials.json').read_text(encoding='utf8'))
MODELS = ('f-22', 'f-16', 'a-10', 'mig-29', 'su-35', 'su-57', 'f-15', 'f-35')
STATES = ('D0', 'D1', 'D2')
OBSOLETE = {f'Survey_Aircraft_{n:02}' for n in range(9, 16)}
TAG = 'ResearchTarget'
LOCAL_TAG = 'LocalAircraftEvaluation24'
FOLDER = 'Airport/采集与抵近目标/评测目标'
ACTORS, EDITOR, LEVEL = roster.ACTORS, roster.EDITOR, roster.LEVEL

# Candidate anchors stay in the already used airport task district. Nearest clear
# sites are selected by geometry/ground traces, not a damage-grade-specific rule.
ZONES = (
    ('south_apron', '南侧停机坪', (450, 140), 90),
    ('central_apron', '中部停机坪', (310, 620), 180),
    ('west_apron', '西侧停机坪', (300, 380), 90),
    ('central_service', '中部作业区', (330, 850), 0),
    ('east_apron', '东侧停机坪', (1030, 660), 180),
    ('northeast_apron', '东北停机坪', (1060, 820), -90),
    ('north_apron', '北侧机库外坪', (780, 1070), 0),
    ('northwest_apron', '西北机库外坪', (240, 1210), 90),
)


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf8'))


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def header(**fields):
    return dict(run_id=CFG['run_id'], pid=os.getpid(), **fields)


def names():
    return {a.get_name(): a for a in ACTORS.get_all_level_actors()}


def snapshot_actor_components(a):
    result = []
    for cls in (u.StaticMeshComponent, u.SkeletalMeshComponent):
        for c in a.get_components_by_class(cls):
            mesh = c.static_mesh if cls == u.StaticMeshComponent else c.get_skinned_asset()
            result.append(dict(name=c.get_name(), mesh=roster.stem(mesh) if mesh else None,
                               materials=[m.get_path_name() if m else None for m in c.get_materials()],
                               collision=str(c.get_collision_enabled()), profile=str(c.get_collision_profile_name())))
    return result


def snapshot():
    result = {}
    for a in ACTORS.get_all_level_actors():
        comps = snapshot_actor_components(a)
        center, extent = a.get_actor_bounds(False)
        result[a.get_name()] = dict(path=a.get_path_name(), label=a.get_actor_label(),
            tags=[str(t) for t in a.tags], folder=str(a.get_folder_path()),
            location=list(a.get_actor_location().to_tuple()), rotation=list(a.get_actor_rotation().to_tuple()),
            scale=list(a.get_actor_scale3d().to_tuple()), center_m=roster.vector_m(center),
            extent_m=roster.vector_m(extent), components=comps)
    return result


def identities():
    by_name = names()
    old = [r for r in TRUTH['targets'] if r['target_id'] in OBSOLETE]
    retained = [r for r in TRUTH['targets'] if r['target_id'] not in OBSOLETE]
    assert len(old) == 7 and len(retained) == 29
    assert all(r['assembly'] == [r['actor']] for r in old)
    removed = {r['actor'] for r in old}
    local = {r['actor'] for r in DISPLAY['actors']}
    assert len(local) == 24 and not local & removed
    for r in old:
        a = by_name[r['actor']]
        assert a.get_actor_label() == r['target_id']
        assert roster.stem(a.static_mesh_component.static_mesh) == r['mesh_assets'][0]
    for r in DISPLAY['actors']:
        a = by_name[r['actor']]
        assert a.get_actor_label() == r['label']
        assert roster.stem(a.static_mesh_component.static_mesh) == r['mesh']
        assert u.Name('LocalAircraftAppearance24') in a.tags
    assert {a.get_name() for a in by_name.values() if u.Name('ResearchTarget36') in a.tags} == {r['actor'] for r in TRUTH['targets']}
    return old, retained, removed, local


def boxes(excluded):
    result = []
    for a in ACTORS.get_all_level_actors():
        if a.get_name() in excluded:
            continue
        c, e = a.get_actor_bounds(False)
        # Exclude flat ground/decals and whole-map geometry, but include skeletal
        # aircraft and vehicles as well as static scenery. Ground traces below
        # reject roofs/grass cannot be identified from mesh name alone.
        if e.z > 24 and max(e.x, e.y) < 19000:
            result.append((c.x / 100, c.y / 100, e.x / 100, e.y / 100, a.get_name()))
    return result


def clear_box(x, y, ex, ey, blocks, clearance=10):
    return all(abs(x-cx) > ex+bx+clearance or abs(y-cy) > ey+by+clearance
               for cx, cy, bx, by, _ in blocks)


def plan(migration=False):
    if migration:
        previous = read('evaluation-plan.json')
        removed, local = set(), set(previous['local_actors'])
    else:
        _, _, removed, local = identities()
    ignored = [names()[n] for n in removed | local]
    blocks = boxes(removed | local)
    world = EDITOR.get_editor_world()
    sites = []
    # Every zone has one of each grade; each family has its three states in
    # zones separated by at least two zone indexes, never adjacent columns.
    by_pair = {(r['model'], r['severity']): r for r in ROWS}
    candidates = [(dx, dy) for dx in range(-140, 141, 20) for dy in range(-140, 141, 20)]
    candidates.sort(key=lambda p: (p[0]**2+p[1]**2, p[1], p[0]))
    for zone_index, (key, label, anchor, yaw) in enumerate(ZONES):
        for j in range(3):
            grade = STATES[(j + zone_index) % 3]
            model = MODELS[(zone_index + 3 * STATES.index(grade)) % 8]
            row = by_pair[model, grade]
            sx, sy, _ = row['dimensions_m']
            theta = math.radians(yaw)
            ex = (abs(math.cos(theta))*sx+abs(math.sin(theta))*sy) / 2
            ey = (abs(math.sin(theta))*sx+abs(math.cos(theta))*sy) / 2
            # Irregular parking positions: no grade-to-distance or grid mapping.
            preferred = (anchor[0] + ((zone_index*17+j*41) % 67)-33,
                         anchor[1] + ((zone_index*29+j*53) % 71)-35)
            for dx, dy in candidates:
                x, y = preferred[0]+dx, preferred[1]+dy
                if not clear_box(x, y, ex, ey, blocks, 12):
                    continue
                hits = [roster.trace_down(world, x+ox, y+oy, ignored) for ox, oy in
                        ((0, 0), (-ex, -ey), (ex, -ey), (-ex, ey), (ex, ey), (0, -ey), (0, ey), (-ex, 0), (ex, 0))]
                if any(h is None or '/地面/' not in h[1] for h in hits):
                    continue
                elevations = [h[0] for h in hits]
                if max(elevations)-min(elevations) > .10 or abs(elevations[0]) > .30:
                    continue
                # The airport ground mesh contains grass/runway as well as apron.
                # Require concrete material over a 5x5 footprint plus 2m margin.
                surface_samples = [surface_at(x+ox*(ex+2), y+oy*(ey+2), ignored)
                                   for ox in (-1,-.5,0,.5,1) for oy in (-1,-.5,0,.5,1)]
                if not all(s and 'boden_beton_' in s.get('surface_material','') for s in surface_samples):
                    continue
                sites.append(dict(target_id=row['replacement'], model=model, severity=grade,
                                  actor=next(r['actor'] for r in DISPLAY['actors'] if r['label']==row['replacement']),
                                  zone=key, zone_label=label, xyz_m=[x, y, elevations[0]], yaw_deg=yaw,
                                  extent_xy_m=[ex, ey], support_mesh=hits[0][1], support_height_range_m=max(elevations)-min(elevations),
                                  concrete_surface_samples=[s['surface_material'] for s in surface_samples]))
                blocks.append((x, y, ex+8, ey+8, row['replacement']))
                break
            else:
                raise RuntimeError('No clear apron site: ' + row['replacement'] + ' in ' + key)
    assert len(sites) == 24 and len({r['target_id'] for r in sites}) == 24
    assert {(r['model'], r['severity']) for r in sites} == set(by_pair)
    for m in MODELS:
        points = [r['xyz_m'] for r in sites if r['model']==m]
        assert min(math.dist(a[:2], b[:2]) for i,a in enumerate(points) for b in points[i+1:]) > 150, m
    return sites


def surface_at(x, y, ignored):
    hit = u.SystemLibrary.line_trace_single(EDITOR.get_editor_world(),u.Vector(x*100,y*100,16000),
        u.Vector(x*100,y*100,-1200),u.TraceTypeQuery.TRACE_TYPE_QUERY1,True,ignored,u.DrawDebugTrace.NONE,True)
    if not hit:
        return None
    parts = hit.to_tuple()
    comp = next((part for part in parts if isinstance(part,u.StaticMeshComponent)),None)
    result = dict(x=x,y=y,z_m=parts[5].z/100,hit_fields=[str(v) for v in parts],mesh=roster.stem(comp.static_mesh) if comp and comp.static_mesh else None)
    if comp:
        result['materials']=[m.get_path_name() if m else None for m in comp.get_materials()]
        # HitResult ends with face index followed by trace start and end.
        face = parts[-3]
        result['face_index']=face
        if isinstance(face,int) and face>=0:
            material, section=comp.get_material_from_collision_face_index(face)
            result.update(surface_material=material.get_path_name() if material else None,section=section)
    return result


def surfaces():
    p=read('evaluation-plan.json')
    ignored=[names()[n] for n in p['local_actors']]
    points=[s['xyz_m'][:2] for s in p['sites']]
    points += [[x,y] for x in (200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,1000,1050,1100)
               for y in (100,200,300,400,500,600,700,800,900,1000,1100,1200)]
    write('evaluation-surfaces.json',header(samples=[surface_at(x,y,ignored) for x,y in points],map_saved=False))


def inventory():
    assert not (OUT/'scene-before-evaluation.json').exists(), 'Baseline already exists; use existing plan'
    old, retained, removed, local = identities()
    before = snapshot()
    sites = plan()
    assert snapshot() == before
    write('scene-before-evaluation.json', before)
    write('evaluation-plan.json', header(sites=sites, deleted_target_ids=sorted(OBSOLETE),
          removed_actors=sorted(removed), local_actors=sorted(local), retained_targets=retained,
          scene_actor_count=len(before), target_count=53, original_truth=TRUTH))
    write('evaluation-inventory.json', header(planned_targets=24, deleted_targets=7, total_targets=53,
                                            sites=sites, read_only=True))


def damage_point(a, row):
    tree = ast.parse((BASE/'airport_local_aircraft.py').read_text(encoding='utf8'))
    layout = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id=='LAYOUT' for t in n.targets))
    dx, dy, _, _, _ = layout[row['model']][0]
    sx, sy, _ = row['dimensions_m']
    z = row['evidence'].get('local_skin_heights_m', [row['dimensions_m'][2]*.5])[0]
    local = u.Vector(dx*sx*100, -dy*sy*100, z*100)
    return u.MathLibrary.transform_location(a.get_actor_transform(), local)


def material_check(a, row):
    mesh = a.static_mesh_component.static_mesh
    assert roster.stem(mesh) == '/Game/Airport/LocalAircraftDamage/' + row['replacement']
    expected = hashlib.sha256(json.dumps(dict(fbx=hashlib.sha256((SOURCE/(row['replacement']+'.fbx')).read_bytes()).hexdigest(),
        materials={str(s.material_slot_name): RECIPES[str(s.material_slot_name)] for s in mesh.static_materials}), sort_keys=True).encode()).hexdigest()
    assert u.EditorAssetLibrary.get_metadata_tag(mesh,'LocalAircraftSourceSHA256') == expected
    mats = a.static_mesh_component.get_materials()
    textures = []
    for i, slot in enumerate(mesh.static_materials):
        recipe = RECIPES[str(slot.material_slot_name)]
        digest = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
        assert mats[i] and mats[i].get_path_name().split('.')[0] == '/Game/Airport/LocalAircraftDamage/M_Fighter_' + digest[:12]
        if 'airframe' in recipe.get('original_material', '').lower():
            for role in ('texture', 'normal', 'metallic_roughness'):
                texture = u.load_asset('/Game/Airport/LocalAircraftDamage/' + Path(recipe[role]).stem)
                assert texture
                if role != 'texture':
                    assert not texture.get_editor_property('srgb')
                textures.append(texture.get_path_name())
    assert len(textures) >= 3
    return textures


def compare_unrelated(before, after, plan_row):
    removed = set(plan_row['removed_actors'])
    retained = {a for r in plan_row['retained_targets'] for a in r['assembly']}
    local = set(plan_row['local_actors'])
    assert set(after) == set(before)-removed, 'Unexpected added/deleted actors'
    for name, original in before.items():
        if name in removed or name in local:
            continue
        actual = after[name]
        if name in retained:
            original = {k:v for k,v in original.items() if k not in ('tags', 'folder', 'label')}
            actual = {k:v for k,v in actual.items() if k not in ('tags', 'folder', 'label')}
        assert actual == original, ('Unrelated actor changed', name)
    return len(set(before)-removed-local-retained)


def check():
    p = read('evaluation-plan.json')
    by_name = names()
    before = read('scene-before-evaluation.json')
    unchanged = compare_unrelated(before, snapshot(), p)
    assert all(name not in by_name for name in p['removed_actors'])
    assert not any(u.Name('LocalAircraftAppearance24') in a.tags or u.Name('AppearanceOnly') in a.tags
                   or u.Name('ResearchTarget36') in a.tags for a in by_name.values())
    rows = {r['replacement']: r for r in ROWS}
    new = []
    local_actors = [by_name[n] for n in p['local_actors']]
    blocks = boxes(set(p['local_actors']))
    for site in p['sites']:
        a = by_name[site['actor']]
        row = rows[site['target_id']]
        assert a.get_actor_label() == p.get('naming',{}).get(a.get_name(),site['target_id'])
        assert {str(t) for t in a.tags} == {TAG, LOCAL_TAG, 'Inspection'}
        assert str(a.get_folder_path()) == FOLDER + '/飞机/' + site['zone_label']
        assert tuple(a.get_actor_scale3d().to_tuple()) == (1,1,1)
        assert abs(a.get_actor_rotation().yaw - site['yaw_deg']) < .001
        assert math.dist(roster.vector_m(a.get_actor_location()), site['xyz_m']) < .001
        textures = material_check(a, row)
        current_components = snapshot_actor_components(a)
        assert current_components == before[a.get_name()]['components'], ('Local mesh/material/collision changed', a.get_name())
        c,e = a.get_actor_bounds(False)
        pos = a.get_actor_location()
        support = roster.trace_down(EDITOR.get_editor_world(), pos.x/100, pos.y/100, local_actors)
        assert support and '/地面/' in support[1]
        bottom_error = (c.z-e.z)/100-support[0]
        assert abs(bottom_error)<.10, (site['target_id'], bottom_error)
        assert clear_box(c.x/100,c.y/100,e.x/100,e.y/100,blocks,8), ('Scenery clearance',site['target_id'])
        if p.get('naming'):
            surfaces = [surface_at(c.x/100+ox*(e.x/100+2),c.y/100+oy*(e.y/100+2),local_actors)
                        for ox in (-1,-.5,0,.5,1) for oy in (-1,-.5,0,.5,1)]
            assert all(s and 'boden_beton_' in s.get('surface_material','') for s in surfaces), ('Non-apron surface',site['target_id'])
        aim = damage_point(a,row) if row['severity']!='D0' else c
        size = max(e.x,e.y)
        eye = c + u.Vector(size*1.6,-size*1.9,size*1.8)
        # Rotate the local inspection offset explicitly through actor yaw.
        angle = math.radians(site['yaw_deg'])
        offset = u.Vector(450*math.cos(angle)+400*math.sin(angle),450*math.sin(angle)-400*math.cos(angle),550)
        detail_eye = aim + offset
        new.append(dict(target_id=site['target_id'], category='aircraft', severity=site['severity'],
            damage_severity={'D0':'intact','D1':'minor','D2':'severe'}[site['severity']],
            model=site['model'], appearance_family='local_'+site['model'].replace('-','_'),
            actor=a.get_name(), actor_path=a.get_path_name(), actor_label=a.get_actor_label(), assembly=[a.get_name()],
            mesh_assets=[roster.stem(a.static_mesh_component.static_mesh)], xyz_m=roster.vector_m(pos),
            center_m=roster.vector_m(c), bounds_extent_m=roster.vector_m(e), heading_deg=site['yaw_deg'],
            source='local_textured_aircraft', source_sha256=row['source_sha256'], zone=site['zone'],
            zone_label=site['zone_label'], textures=textures, bottom_error_m=bottom_error,
            damaged_parts=[] if site['severity']=='D0' else ['上表面蒙皮'],
            evidence=('外壳、主翼与尾翼外形完整。' if site['severity']=='D0' else
                      '上表面蒙皮局部压凹并有小撕口和相连翘边，机体主体连续。' if site['severity']=='D1' else
                      '上表面多处蒙皮撕裂、压皱和较大破口，保留附着翻边及内衬。'),
            task='part_recheck', task_setup='pending',
            evaluation_registered=True, physical_validation=False, flight_validated=False,
            geometry_evidence=row['evidence'], generation_manifest=str(SOURCE/'local-aircraft-geometry.json'),
            embedded_attribution=row.get('embedded_attribution', {}),
            inspection_point_m=roster.vector_m(aim),
            observation_views=dict(overview=dict(eye_m=roster.vector_m(eye), aim_m=roster.vector_m(c)),
                                   detail=dict(eye_m=roster.vector_m(detail_eye), aim_m=roster.vector_m(aim)))))
    retained_rows = []
    for row in p['retained_targets']:
        a=by_name[row['actor']]
        r=dict(row,actor_label=a.get_actor_label())
        if p.get('naming'):
            assert a.get_actor_label()==p['naming'][a.get_name()]
            r['collection_id']=p['naming'][a.get_name()]
            r['assembly_labels']={n:by_name[n].get_actor_label() for n in r['assembly']}
            assert all(by_name[n].get_actor_label()==p['naming'][n] for n in r['assembly'])
        retained_rows.append(r)
    for r in new:
        if p.get('naming'):
            r['collection_id']=r['actor_label']
    all_rows = retained_rows + new
    tagged = {a.get_name() for a in by_name.values() if u.Name(TAG) in a.tags}
    assert tagged == {r['actor'] for r in all_rows} and len(tagged)==53
    assert Counter(r['severity'] for r in new) == {'D0':8,'D1':8,'D2':8}
    for r in p['retained_targets']:
        lead = by_name[r['actor']]
        assert u.Name(TAG) in lead.tags
        for member in r['assembly']:
            assert str(by_name[member].get_folder_path()) == FOLDER + '/' + roster.FOLDERS[r['category']]
    for i,a in enumerate(new):
        for b in new[i+1:]:
            assert any(abs(a['center_m'][j]-b['center_m'][j]) > a['bounds_extent_m'][j]+b['bounds_extent_m'][j]+12 for j in (0,1))
    return dict(actors=new, targets=all_rows, total_targets=53, new_aircraft=24, deleted_aircraft=7,
                unchanged_other_actors=unchanged, scene_actor_count=len(by_name),
                category_counts=dict(Counter(r['category'] for r in all_rows)),
                severity_counts=dict(Counter(r['severity'] for r in all_rows)),
                original_target_geometry_preserved=True, appearance_only=False, flight_validated=False)


def apply():
    p = read('evaluation-plan.json')
    assert snapshot() == read('scene-before-evaluation.json'), 'Map changed since inventory'
    old, retained, removed, local = identities()
    by_name = names()
    for r in old:
        assert ACTORS.destroy_actor(by_name[r['actor']]), r['actor']
    for r in retained:
        a = by_name[r['actor']]
        a.modify()
        tags = [t for t in a.tags if str(t) != 'ResearchTarget36']
        a.tags = tags + [u.Name(TAG)]
        for member in r['assembly']:
            by_name[member].set_folder_path(FOLDER + '/' + roster.FOLDERS[r['category']])
    for site in p['sites']:
        a = by_name[site['actor']]
        a.modify()
        a.tags = [u.Name(TAG),u.Name(LOCAL_TAG),u.Name('Inspection')]
        a.set_folder_path(FOLDER + '/飞机/' + site['zone_label'])
        a.set_actor_rotation(u.Rotator(pitch=0,yaw=site['yaw_deg'],roll=0),False)
        a.set_actor_location(u.Vector(*(k*100 for k in site['xyz_m'])),False,True)
    result = check()
    assert LEVEL.save_current_level()
    write('evaluation-apply.json',header(**result,map_saved=True))
    u.log('AIRPORT_EVALUATION_APPLY_OK 53')


def normalize():
    p=read('evaluation-plan.json')
    assert not p.get('naming'), 'Normalization already applied; run evaluation-verify'
    by_name=names()
    before=snapshot()
    sites=plan(migration=True)
    rows=p['retained_targets']+[dict(target_id=s['target_id'],category='aircraft',actor=s['actor'],assembly=[s['actor']]) for s in sites]
    naming={}
    for category in ('aircraft','hangar','tower'):
        category_rows=[r for r in rows if r['category']==category]
        for i,r in enumerate(category_rows,1):
            label='采集_'+roster.FOLDERS[category]+'_'+f'{i:03}'
            for j,name in enumerate(r['assembly']):
                naming[name]=label if j==0 else label+f'_组件{j:02}'
    assert len(set(naming.values()))==len(naming)
    assert not any(a.get_actor_label() in set(naming.values()) and a.get_name() not in naming for a in by_name.values())
    write('scene-before-normalize.json',before)
    write('evaluation-plan-before-normalize.json',p)
    write('evaluation-verify-before-normalize.json',read('evaluation-verify.json'))
    p.update(sites=sites,naming=naming,naming_convention='采集_类别_三位序号; 配套构件追加_组件两位序号')
    for site in sites:
        a=by_name[site['actor']]
        a.modify()
        a.set_actor_rotation(u.Rotator(pitch=0,yaw=site['yaw_deg'],roll=0),False)
        a.set_actor_location(u.Vector(*(v*100 for v in site['xyz_m'])),False,True)
    for name,label in naming.items():
        by_name[name].modify()
        by_name[name].set_actor_label(label)
    write('evaluation-plan.json',p)
    try:
        result=check()
        assert LEVEL.save_current_level()
    except Exception:
        write('evaluation-plan.json',read('evaluation-plan-before-normalize.json'))
        raise
    write('evaluation-normalize.json',header(**result,map_saved=True,named_actors=len(naming)))


def verify():
    applied = read('evaluation-normalize.json') if (OUT/'evaluation-normalize.json').exists() else read('evaluation-apply.json')
    assert applied['pid'] != os.getpid() and applied['run_id'] != CFG['run_id']
    write('evaluation-verify.json',header(**check(),cold_reopen=True,map_saved=False))
    u.log('AIRPORT_EVALUATION_VERIFY_OK 53')


def capture():
    report = read('evaluation-verify.json')
    root = OUT/'captures'
    root.mkdir(exist_ok=True)
    jobs = []
    for key,label,anchor,yaw in ZONES:
        rows = [r for r in report['actors'] if r['zone']==key]
        aim = [sum(r['center_m'][j] for r in rows)/len(rows) for j in range(3)]
        jobs.append(dict(file=key+'.png', kind='zone', zone=key, eye_m=[aim[0]+100,aim[1]-150,aim[2]+190],aim_m=aim))
    for r in report['actors']:
        for kind, view in r['observation_views'].items():
            if kind=='detail' and r['severity']=='D0':
                continue
            jobs.append(dict(file=r['target_id']+'_'+kind+'.png', target_id=r['target_id'],kind=kind,**view))
    state = dict(index=0,phase='pose',stamp=time.monotonic(),previous=0,views=[])
    def tick(_dt):
        try:
            if time.monotonic()-state['stamp']<2:
                return
            job=jobs[state['index']]
            image=root/job['file']
            if state['phase']=='pose':
                eye=u.Vector(*(v*100 for v in job['eye_m']))
                aim=u.Vector(*(v*100 for v in job['aim_m']))
                EDITOR.set_level_viewport_camera_info(eye,u.MathLibrary.find_look_at_rotation(eye,aim))
                state['phase']='capture'
            elif state['phase']=='capture':
                state['previous']=image.stat().st_mtime_ns if image.exists() else 0
                u.AutomationLibrary.take_high_res_screenshot(1200,800,image.as_posix(),delay=.3)
                state['phase']='wait'
            elif image.exists() and image.stat().st_size>1000 and image.stat().st_mtime_ns>state['previous']:
                state['views'].append(job)
                state['index']+=1
                if state['index']==len(jobs):
                    write('evaluation-capture.json',header(count=len(jobs),views=state['views'],map_saved=False))
                    u.unregister_slate_post_tick_callback(handle)
                    u.SystemLibrary.quit_editor()
                    return
                state['phase']='pose'
            elif time.monotonic()-state['stamp']>45:
                raise RuntimeError('Capture timeout: '+job['file'])
            else:
                return
            state['stamp']=time.monotonic()
        except Exception:
            write('evaluation-capture-error.json',header(traceback=traceback.format_exc()))
            u.log_error(traceback.format_exc())
            u.unregister_slate_post_tick_callback(handle)
            u.SystemLibrary.quit_editor()
    handle=u.register_slate_post_tick_callback(tick)


if __name__ == '__main__':
    try:
        assert EDITOR.get_editor_world().get_path_name().split('.')[0] == '/Game/Airport/Maps/Airport'
        assert len(ROWS)==24 and len({r['replacement'] for r in ROWS})==24
        u.AutomationLibrary.finish_loading_before_screenshot()
        mode=CFG['mode'].removeprefix('evaluation-')
        globals()[mode]()
    except Exception:
        write(CFG['mode']+'-error.json',header(traceback=traceback.format_exc()))
        u.log_error(traceback.format_exc())
        u.SystemLibrary.quit_editor()
        raise
    else:
        if mode!='capture':
            u.SystemLibrary.quit_editor()
