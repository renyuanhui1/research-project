"""Read-only-source Blender build for the six original Airport damaged aircraft.

Run with Blender --factory-startup --disable-autoexec --background --python
this_file.py -- --mode inspect|build|verify --output D:/.../original-library.
Input FBX files are copied before import: embedded-image extraction must never
write alongside the original assets. No Unreal/map/actor operation is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SOURCE_ROOT = Path('D:/Program Files/Epic Games/Project_5.2/project_520/Content/Airport/model/飞机')
FAMILIES = ('AircraftA', 'AircraftB')
VARIANTS = (
    ('AircraftA', 'Wing', 'D2', '02-aircraft-a-wing-curl', '主翼'),
    ('AircraftA', 'Nose', 'D1', '03-aircraft-a-nose-damage', '机鼻侧壳'),
    ('AircraftA', 'Tail', 'D1', '04-aircraft-a-horizontal-tail', '水平尾翼'),
    ('AircraftB', 'Wing', 'D2', '06-aircraft-b-folded-wing', '主翼'),
    ('AircraftB', 'Cockpit', 'D1', '07-aircraft-b-collapsed-cockpit', '座舱外壳'),
    ('AircraftB', 'Tail', 'D2', '08-aircraft-b-tail-back', '垂尾和机背'),
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = 'METRIC'
    bpy.context.scene.unit_settings.scale_length = 1.0


def points(objects):
    return [obj.matrix_world @ vertex.co for obj in objects for vertex in obj.data.vertices]


def bounds(objects):
    coords = points(objects)
    lower = [min(v[i] for v in coords) for i in range(3)]
    upper = [max(v[i] for v in coords) for i in range(3)]
    return {'min': lower, 'max': upper, 'size': [b-a for a, b in zip(lower, upper)]}


def input_copy(output, family):
    source = SOURCE_ROOT / family / f'{family}_Intact.fbx'
    dest = output / 'input' / family / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256(source)
    if dest.exists():
        assert sha256(dest) == digest, f'Input copy differs: {dest}'
    else:
        shutil.copy2(source, dest)
    return source, dest, digest


def load_input(output, family):
    reset()
    source, copied, digest = input_copy(output, family)
    bpy.ops.import_scene.fbx(filepath=str(copied), use_custom_normals=True)
    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    assert objects
    return source, digest, objects


def uv_digest(mesh):
    h = hashlib.sha256()
    for layer in mesh.uv_layers:
        h.update(layer.name.encode())
        values = np.empty(len(mesh.loops)*2, dtype=np.float32)
        layer.data.foreach_get('uv', values)
        h.update(values.tobytes())
    return h.hexdigest()


def mesh_info(obj):
    mesh = obj.data
    return {
        'name': obj.name, 'vertices': len(mesh.vertices), 'faces': len(mesh.polygons),
        'uv_layers': [l.name for l in mesh.uv_layers], 'uv_sha256': uv_digest(mesh),
        'material_slots': [s.material.name if s.material else None for s in obj.material_slots],
        'matrix_world': [list(r) for r in obj.matrix_world],
        'bounds_blender_m': bounds([obj]),
    }


def render(objects, path, view='oblique', aim=None, zoom=1.0):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.studiolight_rotate_z = 0.35
    shading.color_type = 'TEXTURE'
    shading.show_shadows = True
    shading.show_cavity = True
    shading.cavity_type = 'BOTH'
    shading.curvature_ridge_factor = 1.3
    shading.curvature_valley_factor = 1.1
    shading.show_specular_highlight = True
    shading.background_type = 'WORLD'
    scene.world = bpy.data.worlds.new('PreviewWorld')
    scene.world.color = (0.075, 0.09, 0.11)
    box = bounds(objects)
    center = Vector([(a+b)/2 for a, b in zip(box['min'], box['max'])])
    radius = max(box['size'])
    direction = Vector((0, 0, 1)) if view == 'top' else Vector((1.1, -1.45, 1.2))
    camera_data = bpy.data.cameras.new('InspectionCamera')
    camera = bpy.data.objects.new('InspectionCamera', camera_data)
    scene.collection.objects.link(camera)
    target = Vector(aim) if aim else center
    camera.location = target + direction.normalized() * radius * 2.2
    camera.rotation_euler = (target-camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera_data.type = 'ORTHO'
    camera_data.ortho_scale = radius * 1.42 / zoom
    camera_data.clip_start = 0.0001
    camera_data.clip_end = radius * 10
    scene.camera = camera
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(camera, do_unlink=True)


def inspect(output):
    report = {}
    for family in FAMILIES:
        source, digest, objects = load_input(output, family)
        report[family] = {
            'source': str(source), 'source_sha256': digest,
            'objects': [mesh_info(o) for o in objects],
            'images': [{'name': im.name, 'filepath': im.filepath,
                        'size': list(im.size), 'packed': bool(im.packed_file)}
                       for im in bpy.data.images],
        }
        for view in ('top', 'oblique'):
            render(objects, output/f'{family}_source_{view}.png', view)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(output/f'{family}_source.blend'))
        assert sha256(source) == digest
        dump(output/'source-inspection.json', report)
    print('SOURCE_INSPECTION_DONE', flush=True)


def smooth(a, b, values):
    t = np.clip((values-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def arrays(mesh, matrix):
    vertices = np.empty(len(mesh.vertices)*3, dtype=np.float32)
    mesh.vertices.foreach_get('co', vertices)
    vertices = vertices.reshape(-1, 3)
    m = np.array(matrix, dtype=np.float64)
    world = vertices @ m[:3, :3].T + m[:3, 3]
    assert all(len(p.vertices) == 3 for p in mesh.polygons)
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', indices)
    uv = {}
    for layer in mesh.uv_layers:
        values = np.empty(len(mesh.loops)*2, dtype=np.float32)
        layer.data.foreach_get('uv', values)
        uv[layer.name] = values.reshape(-1, 3, 2)
    return vertices, world, indices.reshape(-1, 3), uv


def damage_coordinates(original, family, part):
    """Continuous analytic displacement, never per-vertex random noise."""
    p = original.copy()
    x, y, z = original.T
    if part == 'Wing':
        root = .195 if family == 'AircraftA' else .175
        influence = smooth(root-.010, root+.048, x)
        wing_height = smooth(.105, .146, z) if family == 'AircraftA' else smooth(.090, .125, z)
        influence *= smooth(-.17, -.09, y) * (1-smooth(.245, .29, y))*wing_height
        angle = influence * math.radians(103 if family == 'AircraftA' else 124)
        pivot_z = .159 if family == 'AircraftA' else .136
        dx, dz = x-root, z-pivot_z
        p[:, 0] = root + np.cos(angle)*dx - np.sin(angle)*dz
        p[:, 2] = pivot_z + np.sin(angle)*dx + np.cos(angle)*dz
        p[:, 1] += influence*(.028 if family == 'AircraftA' else -.044)
        # Coherent localized buckling in the attached hinge band.
        crease = np.exp(-((x-root-.018)/.038)**2)
        crease *= smooth(-.16, -.07, y)*(1-smooth(.22, .26, y))*wing_height
        p[:, 2] += .010*crease*np.sin((y+.07)*63)
        focus = (root+.020, .128, pivot_z)
        morphology = 'large_attached_wing_fold_with_torn_hinge_and_visible_inner_web'
        fold = 103 if family == 'AircraftA' else 124
    elif part == 'Nose':
        r = ((x-.015)/.064)**2+((y+.548)/.115)**2
        weight = np.exp(-r*1.25)*smooth(.115, .155, z)
        p[:, 2] -= .064*weight
        p[:, 0] -= .032*weight
        p[:, 1] += .025*weight
        p[:, 2] += .009*np.exp(-r)*np.sin((y+.55)*80)*smooth(.12, .16, z)
        focus = (.025, -.558, .165)
        morphology = 'localized_nose_skin_crush_open_tear_attached_curled_skin_and_liner'
        fold = None
    elif part == 'Cockpit':
        r = ((x-.007)/.066)**2+((y+.425)/.130)**2
        weight = np.exp(-r*1.25)*smooth(.140, .185, z)
        p[:, 2] -= .072*weight
        p[:, 0] += .025*weight
        p[:, 1] += .027*weight
        p[:, 2] += .009*np.exp(-r)*np.sin((y+.42)*85)*smooth(.14, .18, z)
        focus = (.010, -.435, .190)
        morphology = 'localized_cockpit_shell_collapse_with_attached_cracked_rim_and_recess'
        fold = None
    elif family == 'AircraftA':
        root = .065
        # Affect the attached horizontal panel from near its root, not just
        # the narrow tip. Height mask preserves the nearby upright fin.
        w = smooth(root, .125, x)*smooth(.255, .305, y)*(1-smooth(.155,.180,z))
        angle = 1.43*w
        dx, dz = x-root, z-.136
        p[:, 0] = root+np.cos(angle)*dx-np.sin(angle)*dz
        p[:, 2] = .136+np.sin(angle)*dx+np.cos(angle)*dz
        p[:, 1] += .030*w*np.sin((x-root)*13)
        focus = (.150, .365, .136)
        morphology = 'broad_attached_horizontal_tail_fold_with_torn_upper_skin_and_preserved_vertical_fin'
        fold = math.degrees(1.43)
    else:
        # Entire rear section bends together, while the right fin buckles farther.
        w = smooth(.13, .33, y)
        angle = -.65*w
        dy, dz = y-.17, z-.135
        p[:, 1] = .17+np.cos(angle)*dy-np.sin(angle)*dz
        p[:, 2] = .135+np.sin(angle)*dy+np.cos(angle)*dz
        p[:, 0] += .050*w
        fin = smooth(.065, .125, x)*smooth(.17, .215, z)*smooth(.19, .28, y)
        alpha = -.94*fin
        ddx, ddz = p[:, 0]-.125, p[:, 2]-.14
        p[:, 0] = .125+np.cos(alpha)*ddx-np.sin(alpha)*ddz
        p[:, 2] = .14+np.sin(alpha)*ddx+np.cos(alpha)*ddz
        focus = (.075, .225, .152)
        morphology = 'continuous_rear_fuselage_buckle_and_large_attached_vertical_tail_fold'
        fold = -37.2
    return p, focus, morphology, fold


def patch_spec(family, part):
    if part == 'Wing':
        return (.213 if family == 'AircraftA' else .194, .118, .020, .093, .161 if family == 'AircraftA' else .137, .0035, .008)
    if part == 'Nose':
        return (.012, -.540, .034, .080, .155, .021, .017)
    if part == 'Cockpit':
        return (.010, -.422, .032, .085, .172, .028, .018)
    if family == 'AircraftA':
        return (.145, .365, .055, .043, .136, .0030, .008)
    return (.075, .235, .052, .060, .154, .030, .022)


def simple_material(name, color, metallic):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    node = mat.node_tree.nodes.get('Principled BSDF')
    node.inputs['Base Color'].default_value = (*color, 1)
    node.inputs['Metallic'].default_value = metallic
    node.inputs['Roughness'].default_value = .67
    return mat


def build_mesh(obj, family, part, grade):
    old = obj.data
    local, original, faces, uv = arrays(old, obj.matrix_world)
    displaced, focus, morphology, fold_angle = damage_coordinates(original, family, part)
    cx, cy, rx, ry, height, depth, peel = patch_spec(family, part)
    center = original[faces].mean(axis=1)
    u, v = (center[:, 0]-cx)/rx, (center[:, 1]-cy)/ry
    theta = np.arctan2(v, u)
    contour = 1+.17*np.sin(3*theta+.8)+.09*np.sin(7*theta+1.2)
    radius = np.hypot(u, v)/contour
    # Select only the upper sheet; the lower surface and structural bridge remain.
    if part == 'Wing':
        surface = center[:, 2] > height-.0020
    elif part == 'Tail' and family == 'AircraftA':
        surface = center[:, 2] > height-.0004
    elif part == 'Tail' and family == 'AircraftB':
        surface = (center[:, 2] > height-.004) & (center[:, 2] < .180)
    else:
        surface = center[:, 2] > height-.004
    remove = (radius < .91) & surface
    assert 40 < int(remove.sum()) < len(faces)*.08, f'Bad opening {remove.sum()}'
    kept = faces[~remove]
    # Broad peel remains part of the original connected sheet, not pasted flakes.
    vx, vy, vz = original.T
    vu, vv = (vx-cx)/rx, (vy-cy)/ry
    vr = np.hypot(vu, vv)/(1+.17*np.sin(3*np.arctan2(vv, vu)+.8)+.09*np.sin(7*np.arctan2(vv, vu)+1.2))
    rim = np.exp(-((vr-1.0)/.40)**2)*smooth(height-.005, height+.002, vz)
    if part == 'Tail' and family == 'AircraftB':
        rim *= 1-smooth(.174, .183, vz)
    taper = .25+.75*smooth(-.6, .5, vv)
    displaced[:, 2] += peel*rim*taper
    displaced[:, 0] += .004*rim*np.sin(vv*2.4)
    # Preserve ground contact without shifting pivot or baking Actor transforms.
    displaced[:, 2] = np.maximum(displaced[:, 2], original[:, 2].min())
    moved = np.linalg.norm(displaced-original, axis=1)
    # Cut boundary is derived from removed faces and bridged into the recess.
    removed_faces = faces[remove]
    directed_edges = np.concatenate((removed_faces[:, [0, 1]], removed_faces[:, [1, 2]], removed_faces[:, [2, 0]]))
    unique, first, counts = np.unique(np.sort(directed_edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = directed_edges[first[counts == 1]]
    ids = np.unique(removed_faces)
    # Recess the actual fine source patch rather than triangulating to a center.
    # Vertexwise offsets are bounded, retain both real boundary and source UVs,
    # and are connected to the outer skin by the cut's boundary edges.
    id_to_ring = np.full(len(original), -1, dtype=np.int32)
    id_to_ring[ids] = np.arange(len(ids), dtype=np.int32)
    # Offset along the deformed skin normal, including upright folded wings.
    # Thin edge thickness transitions into a deeper curved recess, not tall walls.
    removed_normals = np.cross(displaced[removed_faces[:, 1]]-displaced[removed_faces[:, 0]],
                               displaced[removed_faces[:, 2]]-displaced[removed_faces[:, 0]])
    accumulated = np.zeros_like(displaced)
    for corner in range(3):
        np.add.at(accumulated, removed_faces[:, corner], removed_normals)
    normals = accumulated[ids]
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-15
    normals[good] /= lengths[good, None]
    normals[~good] = (0, 0, 1)
    edge_thickness = min(.0009, depth*.20)
    profile = smooth(0, .82, np.clip(.91-vr[ids], 0, 1))
    depths = edge_thickness+(depth-edge_thickness)*profile
    boundary_ids = np.unique(boundary)
    depths[np.isin(ids, boundary_ids)] = edge_thickness
    inner = displaced[ids]-normals*depths[:, None]
    start = len(displaced)
    extras = []
    extra_slots = []
    for a, b in boundary:
        ia, ib = start+int(id_to_ring[a]), start+int(id_to_ring[b])
        extras.extend(((int(a), int(b), ib), (int(a), ib, ia)))
        extra_slots.extend((1, 1))
    liner_faces = start+id_to_ring[removed_faces]
    extras.extend(liner_faces.tolist())
    extra_slots.extend([2]*len(liner_faces))
    world = np.concatenate((displaced, inner))
    inverse = np.array(obj.matrix_world.inverted(), dtype=np.float64)
    output_local = (world@inverse[:3, :3].T+inverse[:3, 3]).astype(np.float32)
    all_faces = np.concatenate((kept, np.asarray(extras, dtype=np.int32)))
    mesh = bpy.data.meshes.new(f'{family}_{part}_{grade}_Geometry')
    mesh.vertices.add(len(world))
    mesh.vertices.foreach_set('co', output_local.ravel())
    mesh.loops.add(len(all_faces)*3)
    mesh.loops.foreach_set('vertex_index', all_faces.ravel())
    mesh.polygons.add(len(all_faces))
    mesh.polygons.foreach_set('loop_start', np.arange(len(all_faces), dtype=np.int32)*3)
    mesh.polygons.foreach_set('loop_total', np.full(len(all_faces), 3, dtype=np.int32))
    mesh.polygons.foreach_set('use_smooth', np.ones(len(all_faces), dtype=bool))
    slots = np.concatenate((np.zeros(len(kept), dtype=np.int32), np.asarray(extra_slots, dtype=np.int32)))
    mesh.polygons.foreach_set('material_index', slots)
    mesh.polygons.foreach_set('use_smooth', np.concatenate((np.ones(len(kept), dtype=bool), np.zeros(len(boundary)*2, dtype=bool), np.ones(len(liner_faces), dtype=bool))))
    original_body = old.materials[0]
    original_body.name = 'Material'
    mesh.materials.append(original_body)
    mesh.materials.append(simple_material('Torn_Edge_Metal', (.32, .30, .26), .72))
    mesh.materials.append(simple_material('Damaged_Interior', (.070, .085, .075), .32))
    optional_slot = ('Surface_Scuff' if family == 'AircraftA' and grade == 'D1'
                     else 'Fractured_Canopy' if part == 'Cockpit'
                     else 'Fuselage_Scuff' if family == 'AircraftB' and part == 'Tail' else None)
    if optional_slot:
        scuff = original_body.copy()
        scuff.name = optional_slot
        mesh.materials.append(scuff)
        ring = (radius[~remove] > .93) & (radius[~remove] < 1.15) & surface[~remove]
        kept_slots = slots[:len(kept)]
        kept_slots[ring] = 3
        mesh.polygons.foreach_set('material_index', slots)
    retained_uv = {}
    for name, values in uv.items():
        target = mesh.uv_layers.new(name=name)
        # Exact source UVs for every surviving source triangle.
        result = np.concatenate((values[~remove].reshape(-1, 2), np.zeros((len(extras)*3, 2), dtype=np.float32)))
        target.data.foreach_set('uv', result.ravel())
        actual = np.empty(len(mesh.loops)*2, dtype=np.float32)
        target.data.foreach_get('uv', actual)
        assert np.array_equal(actual[:len(kept)*6], values[~remove].ravel())
        retained_uv[name] = hashlib.sha256(values[~remove].tobytes()).hexdigest()
    mesh.update()
    # Verify generated faces stay local; never bridge distant ring samples.
    new_triangles = world[np.asarray(extras, dtype=np.int32)]
    new_edge_max = max(float(np.max(np.linalg.norm(new_triangles[:, a]-new_triangles[:, b], axis=1))) for a, b in ((0, 1), (1, 2), (2, 0)))
    assert new_edge_max < .065, f'Long generated edge: {new_edge_max}'
    assert np.isfinite(world).all()
    obj.data = mesh
    bpy.data.meshes.remove(old)
    nearest = int(np.argmin(np.linalg.norm(original-np.asarray(focus), axis=1)))
    focus = displaced[nearest].tolist()
    return {
        'morphology': morphology, 'fold_angle_deg': fold_angle,
        'source_vertices': len(original), 'source_faces': len(faces),
        'modified_vertices': int((moved > 1e-6).sum()),
        'maximum_displacement_blender_m': float(moved.max()),
        'removed_faces': int(remove.sum()), 'boundary_edges': len(boundary),
        'attached_rim_faces': len(boundary)*2, 'inner_web_faces': len(liner_faces),
        'liner_method': 'exact_removed_surface_topology_recessed_without_boundary_projection_or_center_fan',
        'liner_depth_blender_m': depth,
        'new_edge_max_length_blender_m': new_edge_max,
        'edge_thickness_blender_m': edge_thickness,
        'liner_offset_follows_deformed_surface_normal': True,
        'inner_offset_max_length_blender_m': float(np.max(np.linalg.norm(inner-displaced[ids], axis=1))),
        'boundary_count_from_actual_removed_topology': len(boundary),
        'no_new_disconnected_piece': True,
        'new_vertices': len(world)-len(original), 'output_faces': len(all_faces),
        'retained_body_uv_exact': True, 'retained_uv_sha256': retained_uv,
        'inspection_local_point_blender_m': focus,
        'inspection_local_point_ue_cm': [focus[0]*100, -focus[1]*100, focus[2]*100],
        'all_coordinates_finite': True,
        'source_object_matrix_preserved': True,
        'damage_description_is_visual_not_structural_simulation': True,
    }


def source_blend(output, family):
    bpy.ops.wm.open_mainfile(filepath=str(output/f'{family}_source.blend'), use_scripts=False)
    bpy.context.preferences.filepaths.save_version = 0
    return [o for o in bpy.context.scene.objects if o.type == 'MESH']


def texture_manifest(objects, output, family):
    images = []
    directory = output/'textures'/family
    directory.mkdir(parents=True, exist_ok=True)
    for image in bpy.data.images:
        if not image.packed_file:
            continue
        filename = directory/image.name
        if not filename.exists():
            filename.write_bytes(image.packed_file.data)
        image.filepath = str(filename)
        images.append({'name': image.name, 'file': str(filename), 'sha256': sha256(filename), 'size': list(image.size)})
    return images


def export_fbx(obj, filename):
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.fbx(filepath=str(filename), use_selection=True,
        object_types={'MESH'}, global_scale=1.0, apply_unit_scale=True,
        apply_scale_options='FBX_SCALE_NONE', use_space_transform=True,
        bake_space_transform=False, mesh_smooth_type='FACE',
        use_mesh_modifiers=False, add_leaf_bones=False,
        axis_forward='-Z', axis_up='Y', path_mode='COPY', embed_textures=True)


def build(output, only=None):
    records = []
    evidence_path = output/'evidence.json'
    previous = json.loads(evidence_path.read_text(encoding='utf-8')) if evidence_path.exists() else {}
    existing = {r['asset_name']: r for r in previous.get('variants', [])}
    for family, part, grade, target_id, label in VARIANTS:
        name = f'{family}_{part}_Damaged'
        if only and name not in only:
            continue
        print('BUILD_START', name, flush=True)
        source, _, source_hash = input_copy(output, family)
        objects = source_blend(output, family)
        assert len(objects) == 1
        obj = objects[0]
        original_bounds = bounds(objects)
        obj.name = name
        obj.hide_render = False
        record = build_mesh(obj, family, part, grade)
        textures = texture_manifest(objects, output, family)
        folder = output/name
        folder.mkdir(parents=True, exist_ok=True)
        fbx = folder/f'{name}.fbx'
        blend = folder/f'{name}.blend'
        export_fbx(obj, fbx)
        bpy.ops.file.pack_all()
        bpy.context.scene.render.engine = 'BLENDER_WORKBENCH'
        bpy.context.scene.render.filepath = str(folder/f'{name}_oblique.png')
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        for view in ('top', 'oblique'):
            render(objects, folder/f'{name}_{view}.png', view)
        render(objects, folder/f'{name}_detail.png', 'oblique', record['inspection_local_point_blender_m'], 3.5)
        box = bounds(objects)
        description = {
            ('AircraftA', 'Wing'): '一侧主翼大段向上卷折，翼根蒙皮撕开但主翼仍相连，撕口露出金属折边与内层。',
            ('AircraftA', 'Nose'): '机鼻侧上壳局部压溃并撕开，保留相连翘边及凹入内衬，机身主体连续。',
            ('AircraftA', 'Tail'): '一侧水平尾翼从近根部连续上折并伴随宽幅蒙皮撕口，折起尾翼仍与机身相连，垂尾、机身及主翼保留。',
            ('AircraftB', 'Wing'): '一侧主翼大段折叠，翼根出现相连撕裂折边和内部凹入结构，另一侧主翼保持完整。',
            ('AircraftB', 'Cockpit'): '座舱外壳局部明显压陷与开裂，凹陷边缘仍附着，机身外形和主翼连续。',
            ('AircraftB', 'Tail'): '后机身与尾段整体折弯，一侧垂尾大幅翻折并伴随机背蒙皮撕裂，受损结构仍连着主体。',
        }[(family, part)]
        slot_names = [s.material.name for s in obj.material_slots]
        material_paths = {slot: f'/Game/Airport/model/飞机/{family}/Materials/{family+"_Body" if slot == "Material" else slot}.{family+"_Body" if slot == "Material" else slot}' for slot in slot_names}
        record.update({
            'asset_name': name, 'target_id': target_id, 'severity': grade,
            'damaged_parts': [label], 'description': description,
            'inspection_local_m': record['inspection_local_point_blender_m'],
            'inspection_coordinate_note': 'Blender world/model-local metres after original Rx90 object matrix; Actor scale20 NOT baked',
            'part_label': label, 'source_fbx': str(source), 'source_sha256': source_hash,
            'fbx': f'{name}/{name}.fbx', 'fbx_absolute': str(fbx), 'fbx_sha256': sha256(fbx),
            'blend': str(blend), 'blend_sha256': sha256(blend),
            'source_bounds_blender_m': original_bounds, 'output_bounds_blender_m': box,
            'output_bounds_ue_cm': {'min': [box['min'][0]*100, -box['max'][1]*100, box['min'][2]*100],
                                    'max': [box['max'][0]*100, -box['min'][1]*100, box['max'][2]*100]},
            'material_slot_order': slot_names, 'material_slots': material_paths,
            'textures': textures,
            'actor_scale_not_baked': [20, 20, 20], 'object_origin_blender_m': list(obj.location),
            'render_engine': 'BLENDER_WORKBENCH', 'source_unchanged': sha256(source) == source_hash,
            'ue_import_verified': False, 'physical_validation': False,
        })
        assert record['source_unchanged']
        dump(folder/'evidence.json', record)
        existing[name] = record
        dump(evidence_path, {'purpose': 'six original airport aircraft geometry visibility improvements',
                            'coordinate_convention': 'Blender world metres, UE local cm uses [x,-y,z]*100; actor scale20 not baked',
                            'd0_modified': False, 'variants': list(existing.values())})
        records.append(record)
        print('BUILD_DONE', name, flush=True)
    return records


def verify(output):
    evidence_path = output/'evidence.json'
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    for record in evidence['variants']:
        reset()
        fbx = output/record['fbx']
        # Verification reads the generated file, never the source asset.
        assert sha256(fbx) == record['fbx_sha256']
        bpy.ops.import_scene.fbx(filepath=str(fbx), use_custom_normals=True)
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
        assert len(objects) == 1
        obj = objects[0]
        mesh = obj.data
        coords = np.empty(len(mesh.vertices)*3, dtype=np.float32)
        mesh.vertices.foreach_get('co', coords)
        assert np.isfinite(coords).all()
        assert mesh.uv_layers
        for layer in mesh.uv_layers:
            values = np.empty(len(mesh.loops)*2, dtype=np.float32)
            layer.data.foreach_get('uv', values)
            assert np.isfinite(values).all()
        observed = bounds(objects)
        expected = record['output_bounds_blender_m']
        delta = max(abs(observed[k][i]-expected[k][i]) for k in ('min', 'max') for i in range(3))
        assert delta < 2e-6, f'Roundtrip scale/orientation failed: {delta}'
        assert len(mesh.polygons) == record['output_faces']
        slots = [s.material.name for s in obj.material_slots]
        assert slots == record['material_slot_order']
        source_unchanged = sha256(record['source_fbx']) == record['source_sha256']
        assert source_unchanged
        record['fbx_roundtrip_validation'] = {
            'passed': True, 'bounds_max_error_m': delta,
            'finite_coordinates_and_uv': True, 'face_count_preserved': True,
            'uv_layers': [l.name for l in mesh.uv_layers],
            'material_slots_preserved': slots,
            'source_unchanged': source_unchanged,
        }
        dump(fbx.parent/'evidence.json', record)
        print('VERIFY_DONE', record['asset_name'], flush=True)
    dump(evidence_path, evidence)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('inspect', 'build', 'verify'), default='inspect')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'inspect':
        inspect(args.output)
    elif args.mode == 'build':
        build(args.output, args.only)
    else:
        verify(args.output)


if __name__ == '__main__':
    main()
