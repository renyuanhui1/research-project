"""Build editable static appearance samples from the eight user-provided GLBs.

Windows Blender 5.0: -b --factory-startup --disable-autoexec --python SCRIPT -- SOURCE OUT [SLUG ...]
D0/D1/D2 are synthetic visual labels, not airworthiness or structural predictions.
Input GLBs are never modified. This script does not import assets into Unreal.
"""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

MODELS = ('f-22', 'f-16', 'a-10', 'mig-29', 'su-35', 'su-57', 'f-15', 'f-35')
STATES = ('D0', 'D1', 'D2')
# Normalized art-direction locations, not real aircraft failure locations.
# Each family has a different asymmetrical patch layout and loading direction.
LAYOUT = {
    'f-22': ((-.018, -.060, .083, .068, .3), (-.082, .122, .054, .054, 2.1), (.067, -.124, .040, .039, 4.2)),
    'f-16': ((-.055, -.038, .077, .060, 1.3), (.080, .065, .046, .048, 3.1)),
    'a-10': ((-.018, -.200, .040, .036, 2.3), (-.035, .225, .038, .034, 4.1)),
    'mig-29': ((.010, .058, .085, .066, 3.3), (-.105, -.094, .056, .046, 1.1)),
    'su-35': ((.015, -.054, .091, .068, 4.3), (-.085, .089, .055, .051, 2.1)),
    'su-57': ((-.040, .060, .089, .066, 5.3), (.095, -.075, .048, .052, .1)),
    'f-15': ((-.045, -.061, .086, .062, .8), (.095, .075, .045, .045, 2.7)),
    'f-35': ((-.005, .053, .080, .065, 2.8), (-.105, -.080, .042, .041, 4.7)),
}


def limits(points):
    return (Vector([min(p[i] for p in points) for i in range(3)]),
            Vector([max(p[i] for p in points) for i in range(3)]))


def read_glb(path):
    with path.open('rb') as f:
        magic, version, length = struct.unpack('<III', f.read(12))
        assert magic == 0x46546c67 and version == 2 and length == path.stat().st_size
        n, kind = struct.unpack('<II', f.read(8))
        assert kind == 0x4e4f534a
        doc = json.loads(f.read(n))
        n, kind = struct.unpack('<II', f.read(8))
        assert kind == 0x004e4942
        binary = f.read(n)
    return doc, binary


def material_recipes(obj, doc, binary, name, out):
    by_name = {m['name']: m for m in doc['materials']}
    recipes, images = {}, {}

    def texture(info, role):
        image_index = doc['textures'][info['index']]['source']
        image = doc['images'][image_index]
        assert 'uri' not in image, 'Stage external images explicitly'
        if image_index in images:
            return images[image_index]
        view = doc['bufferViews'][image['bufferView']]
        ext = '.png' if image['mimeType'] == 'image/png' else '.jpg'
        filename = name + '_' + role + ext
        start = view.get('byteOffset', 0)
        (out / filename).write_bytes(binary[start:start + view['byteLength']])
        images[image_index] = filename
        return filename

    for i, mat in enumerate(obj.data.materials):
        original = by_name[mat.name]
        key = f'{name}_M{i:02}'
        pbr = original.get('pbrMetallicRoughness', {})
        color = pbr.get('baseColorFactor', [1, 1, 1, 1])
        recipe = dict(color=color, metallic=pbr.get('metallicFactor', 1),
                      roughness=pbr.get('roughnessFactor', 1),
                      two_sided=original.get('doubleSided', False), original_material=mat.name)
        for source, role, dest in ((pbr.get('baseColorTexture'), 'Color', 'texture'),
                                   (pbr.get('metallicRoughnessTexture'), 'MR', 'metallic_roughness'),
                                   (original.get('normalTexture'), 'Normal', 'normal')):
            if source:
                recipe[dest] = texture(source, role)
        if recipe.get('normal'):
            recipe['normal_green_flip'] = True
        if original.get('alphaMode') == 'BLEND':
            recipe['opacity'] = color[3]
        mat.name = key
        recipes[key] = recipe
    return recipes


def metal_material(obj, name, recipes):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    color = [.16, .17, .18, 1]
    bsdf = mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Metallic'].default_value = .38
    bsdf.inputs['Roughness'].default_value = .76
    recipes[name] = dict(color=color, metallic=.38, roughness=.76, two_sided=True)
    obj.data.materials.append(mat)
    return len(obj.data.materials)-1


def patch_radius(p, patch):
    x, y, rx, ry, phase = patch
    u, v = (p.x-x)/rx, (p.y-y)/ry
    a = math.atan2(v, u)
    # Broad unequal lobes and short irregularities, no regular sawtooth seam.
    contour = torn_contour(a, phase)
    return math.hypot(u, v)/contour


def torn_contour(angle, phase):
    """Unequal lobes with a few narrow tears instead of a smooth oval cutout."""
    contour = 1+.15*math.sin(angle*3+phase)+.075*math.sin(angle*7+1.7+phase)
    for center, length, width in ((.8+phase*.21,.31,.065),
                                  (3.3+phase*.13,.20,.09),
                                  (5.2-phase*.12,.14,.055)):
        d = math.atan2(math.sin(angle-center),math.cos(angle-center))
        contour += length*math.exp(-(d/width)**2)
    return contour


def refine(bm, patches, shells):
    for _ in range(3):
        edges = [e for e in bm.edges if e.calc_length() > .095
                 and any(f.material_index in shells for f in e.link_faces)
                 and any(min(patch_radius(v.co, p) for p in patches) < 1.85 for v in e.verts)]
        if not edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=2, use_grid_fill=True)
    bm.normal_update()


def crease_height(x, y, points, width, height):
    """Art-directed tapered fold along a bent line, never a force prediction."""
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    best, progress, start = float('inf'), 0, 0
    total = sum(lengths)
    for a, b, length in zip(points, points[1:], lengths):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = max(0, min(1, ((x-a[0])*dx+(y-a[1])*dy)/(length*length)))
        distance = math.hypot(x-a[0]-dx*t, y-a[1]-dy*t)
        if distance < best:
            best, progress = distance, (start+t*length)/total
        start += length
    width *= 1-.55*progress
    taper = min(1, progress/.12)*(1-progress)**.8
    return height*taper*max(0, 1-(best/width)**1.3)**1.5


def surface_tree(bm, shells):
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    return BVHTree.FromPolygons([v.co for v in bm.verts],
        [[v.index for v in f.verts] for f in bm.faces if f.material_index in shells],
        all_triangles=False)


def skin_z(tree, x, y, ceiling):
    point, _normal, _index, _distance = tree.ray_cast(Vector((x,y,ceiling)), Vector((0,0,-1)))
    return point.z if point is not None else None


def cavity_lining(obj, openings, original_skin, ceiling, grade, recipes):
    """Generic curved backing and unequal supports; not real aircraft internals."""
    mat = bpy.data.materials.new(obj.name+'_InnerLiner')
    mat.use_nodes = True
    color = [.18,.19,.18,1]
    pbr = mat.node_tree.nodes['Principled BSDF']
    pbr.inputs['Base Color'].default_value = color
    pbr.inputs['Metallic'].default_value = .32
    pbr.inputs['Roughness'].default_value = .66
    recipes[mat.name] = dict(color=color, metallic=.32, roughness=.66, two_sided=True)
    slot = len(obj.data.materials)
    obj.data.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    faces_added = 0
    for k, (x,y,rx,ry,phase) in enumerate(openings):
        depth = .46 if grade == 'D1' else .48
        grid, steps = {}, 28
        for i in range(steps+1):
            for j in range(steps+1):
                px, py = x+rx*(i/steps*2-1)*1.18, y+ry*(j/steps*2-1)*1.18
                if patch_radius(Vector((px,py,0)), (x,y,rx,ry,phase)) > 1.12:
                    continue
                z = skin_z(original_skin,px,py,ceiling)
                if z is not None:
                    # Small unequal depressions avoid a perfectly flat dark insert.
                    z -= depth+.018*math.sin(i*.43+phase)*math.sin(j*.27)
                    grid[i,j] = bm.verts.new((px,py,z))
        for i in range(steps):
            for j in range(steps):
                keys = ((i,j),(i+1,j),(i+1,j+1),(i,j+1))
                if all(key in grid for key in keys):
                    face = bm.faces.new([grid[key] for key in keys])
                    face.material_index = slot
                    faces_added += 1
        # Generic low channels add visible depth, without a uniform cage pattern.
        for t in (() if grade == 'D1' else (-.38,.21)):
            verts = []
            for j in range(17):
                py = y+ry*(j/16*2-1)*1.25
                px = x+rx*t+.06*(py-y)
                if patch_radius(Vector((px,py,0)), (x,y,rx,ry,phase)) > 1.04:
                    continue
                z = skin_z(original_skin,px,py,ceiling)
                if z is None:
                    break
                for dx,dz in ((-.026,0),(-.026,.065),(.026,.065),(.026,0)):
                    verts.append(bm.verts.new((px+dx,py,z-depth+dz)))
            for j in range(len(verts)//4-1):
                for side in range(3):
                    face = bm.faces.new((verts[j*4+side],verts[(j+1)*4+side],
                                         verts[(j+1)*4+side+1],verts[j*4+side+1]))
                    face.material_index = slot
                    faces_added += 1
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    return faces_added


def damaged_skin(obj, size, slug, grade, recipes):
    patches = [(x*size.x, y*size.y, rx*size.x, ry*size.y, phase)
               for x, y, rx, ry, phase in LAYOUT[slug]]
    if grade == 'D1':
        # A smaller local defect, not a miniature version of extensive rupture.
        x, y, rx, ry, phase = patches[0]
        patches = [(x, y, rx*.65, ry*.65, phase)]
    shells = {i for i, mat in enumerate(obj.data.materials)
              if 'airframe' in recipes.get(mat.name, {}).get('original_material', '').lower()}
    assert shells, (slug, 'Cannot identify exterior skin')
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    refine(bm, patches, shells)
    # Derive top-skin height locally for each family. Do not assume a fraction
    # of total height (tails and canopy otherwise distort the estimate).
    roofs = []
    for patch in patches:
        heights = sorted(f.calc_center_median().z for f in bm.faces
                         if f.material_index in shells and patch_radius(f.calc_center_median(), patch) < 1.1)
        assert len(heights) > 20, (slug, 'Patch misses shell', patch)
        roofs.append(heights[int(.82*(len(heights)-1))])
    evidence = dict(morphology='local_dent_with_small_tear_and_attached_skin' if grade == 'D1'
                    else 'asymmetric_rupture_crushed_skin_and_attached_peels',
                    patches=len(patches), physical_validation=False)
    removed, boundary = [], []
    opening_patches = patches
    if grade == 'D1':
        x,y,rx,ry,phase = patches[0]
        # A narrow local tear inside a wider dent. The surrounding assembly
        # remains continuous, unlike the extensive D2 shell removal.
        opening_patches = [(x+rx*.10,y-ry*.08,rx*.52,ry*.28,phase)]
        refine(bm, opening_patches, shells)
    original_skin = surface_tree(bm, shells)
    ceiling = max(v.co.z for v in bm.verts)+1
    if grade in ('D1','D2'):
        for f in bm.faces:
            if f.material_index not in shells:
                continue
            p = f.calc_center_median()
            k = min(range(len(opening_patches)), key=lambda i: patch_radius(p, opening_patches[i]))
            if patch_radius(p, opening_patches[k]) < .90 and p.z > roofs[k]-.30:
                removed.append(f)
        assert len(removed) > (8 if grade=='D1' else 40), (slug, grade, 'No visible open skin', len(removed))
        bordering = {e for f in removed for e in f.edges}
        bmesh.ops.delete(bm, geom=removed, context='FACES')
        boundary = [e for e in bordering if e.is_valid and e.is_boundary]
        for v in {v for e in boundary for v in e.verts}:
            k = min(range(len(opening_patches)), key=lambda i: patch_radius(v.co, opening_patches[i]))
            x, y, rx, ry, phase = opening_patches[k]
            a = math.atan2((v.co.y-y)/ry, (v.co.x-x)/rx)
            contour = .9*torn_contour(a,phase)
            v.co.x, v.co.y = x+rx*contour*math.cos(a), y+ry*contour*math.sin(a)
    moved = 0
    for v in bm.verts:
        if not any(f.material_index in shells for f in v.link_faces):
            continue
        p = v.co.copy()
        k = min(range(len(patches)), key=lambda i: patch_radius(p, patches[i]))
        patch = patches[k]
        r = patch_radius(p, patch)
        if r > 1.8 or p.z < roofs[k]-.38:
            continue
        x, y, rx, ry, phase = patch
        a = math.atan2((p.y-y)/ry, (p.x-x)/rx)
        # Offset the depression from the opening; short bent folds taper away.
        u, w = (p.x-x)/rx, (p.y-y)/ry
        amplitude = .19 if grade == 'D1' else .26
        basin = math.exp(-(((u+.36)/.95)**2+((w-.12)/.80)**2)*2)
        falloff = max(0, 1-(r/1.8)**4)
        relief = -amplitude*basin
        for j, (angle, length, height) in enumerate(((.35,1.50,.105),(1.9,1.24,.075),
                                                    (3.65,1.48,.09),(5.1,1.12,.06))):
            angle += phase*.18
            points = [(math.cos(angle)*.68, math.sin(angle)*.68),
                      (math.cos(angle+.10)*1.03, math.sin(angle+.10)*1.03),
                      (math.cos(angle-.08)*length, math.sin(angle-.08)*length)]
            relief += crease_height(u,w,points,.12 if j%2 else .16,
                                    height*(1 if grade=='D1' else 1.5))
        v.co.z += relief*falloff
        if grade == 'D1':
            dent = math.exp(-(r/.75)**4)
            buckle = math.exp(-((r-.9)/.25)**2)
            v.co.z += -.16*dent+.045*buckle*math.sin(a*3+phase)
        else:
            crushed = math.exp(-((r-1.1)/.32)**2)
            curl = math.exp(-((r-.91)/.20)**2)
            v.co.z += crushed*(-.11+.07*math.sin(a*4+phase))
            v.co.z += curl*(.045+.13*math.sin(a*2.6+phase))
            v.co.x += curl*.045*math.cos(a)*math.sin(a*3+phase)
            v.co.y += curl*.045*math.sin(a)*math.sin(a*3+phase)
        moved += 1
    assert moved > 25, (slug, grade, moved)
    slot = metal_material(obj, obj.name+'_ExposedEdge', recipes)
    if boundary:
        # A narrow rim provides thickness; it is not a giant solid wall.
        extruded = bmesh.ops.extrude_edge_only(bm, edges=boundary)['geom']
        for e in extruded:
            if isinstance(e, bmesh.types.BMVert):
                e.co.z -= .026
            elif isinstance(e, bmesh.types.BMFace):
                e.material_index = slot
    evidence.update(removed_faces=len(removed), boundary_edges=len(boundary), modified_vertices=moved,
                    local_skin_heights_m=roofs)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    if grade == 'D2':
        evidence['peels'] = peel_skin(obj, patches, roofs, shells, slot)
        evidence['attached_skin_flaps'] = attached_flaps(obj, patches, shells, slot)
    elif grade == 'D1':
        evidence['attached_skin_flaps'] = attached_flaps(obj, opening_patches, shells, slot, scale=.38)
        evidence['opening_span_m'] = [opening_patches[0][2]*2,opening_patches[0][3]*2]
    evidence['inner_lining_faces'] = cavity_lining(obj, opening_patches, original_skin,
                                                  ceiling, grade, recipes)
    evidence['wear_vertices'] = surface_wear(obj, patches, roofs, shells, grade, recipes)
    # Persist each asset's own checkpoint in its editable Blender file.
    obj['damage_evidence_json'] = json.dumps(evidence)
    obj['damage_patches_json'] = json.dumps(patches)
    return evidence


def peel_skin(obj, patches, roofs, shells, edge_slot):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    count = 0
    for k, patch in enumerate(patches):
        x, y, rx, ry, phase = patch
        for j, angle in enumerate((.5+phase*.17, 2.7+phase*.21)):
            nx, ny = math.cos(angle), math.sin(angle)
            anchor = Vector((x+rx*1.02*nx, y+ry*1.02*ny, roofs[k]))
            width = .23+.08*((j+k)%3)
            length = .30+.13*((2*j+k)%3)
            # Long axis points into retained skin from the rim.
            for v in bm.verts:
                if not any(f.material_index in shells for f in v.link_faces):
                    continue
                p = v.co
                dx, dy = p.x-anchor.x, p.y-anchor.y
                along, across = dx*nx+dy*ny, -dx*ny+dy*nx
                if not (0 < along < length and abs(across) < width and p.z > roofs[k]-.25):
                    continue
                t = 1-along/length
                lateral = max(0, 1-(across/width)**2)
                p.z += .22*t*t*lateral
                p.x -= .07*nx*t*t*lateral
                p.y -= .07*ny*t*t*lateral
                count += 1
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    return count


def attached_flaps(obj, patches, shells, edge_slot, scale=1):
    """Extrude connected shell edges into a few curled, unequal skin strips.

    The strips inherit their base edge and UVs. Broad angular sectors keep them
    coherent rather than generating one random triangle at every mesh vertex.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    count = 0
    for patch_index, patch in enumerate(patches):
        x, y, rx, ry, phase = patch
        for sector_index, center_angle in enumerate((.65+phase*.15, 3.65+phase*.11)):
            edges = []
            for edge in bm.edges:
                slots = {f.material_index for f in edge.link_faces}
                if not (slots & shells and edge_slot in slots):
                    continue
                p = (edge.verts[0].co+edge.verts[1].co)*.5
                nearest = min(range(len(patches)), key=lambda k: patch_radius(p, patches[k]))
                if nearest != patch_index or not .65 < patch_radius(p, patch) < 1.16:
                    continue
                angle = math.atan2((p.y-y)/ry, (p.x-x)/rx)
                delta = math.atan2(math.sin(angle-center_angle), math.cos(angle-center_angle))
                if abs(delta) < .34:
                    edges.append(edge)
            if not edges:
                continue
            # Three rings produce an arched, tapering strip, attached at its base.
            chain = edges
            length = scale*(.32+.10*((patch_index+sector_index)%3))
            for ring in range(3):
                extruded = bmesh.ops.extrude_edge_only(bm, edges=chain)['geom']
                new_vertices = [e for e in extruded if isinstance(e, bmesh.types.BMVert)]
                for v in new_vertices:
                    dx, dy = x-v.co.x, y-v.co.y
                    norm = max(.001, math.hypot(dx,dy))
                    inward = length*(.45,.37,.18)[ring]
                    v.co.x += inward*dx/norm
                    v.co.y += inward*dy/norm
                    # Raise, then curl down; sector ends taper to the shell.
                    a = math.atan2((v.co.y-y)/ry, (v.co.x-x)/rx)
                    delta = math.atan2(math.sin(a-center_angle),math.cos(a-center_angle))
                    taper = max(.05, math.cos(min(math.pi/2,abs(delta)/.38*math.pi/2)))
                    v.co.z += scale*(.13,.10,-.07)[ring]*taper
                new_set = set(new_vertices)
                chain = [e for e in extruded if isinstance(e,bmesh.types.BMEdge)
                         and all(v in new_set for v in e.verts)]
                if not chain:
                    break
            count += 1
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    return count


def surface_wear(obj, patches, roofs, shells, grade, recipes):
    """Localized rubbed coating in a vertex mask, preserving original base maps."""
    mesh = obj.data
    layer = mesh.color_attributes.new(name='DamageWear',type='FLOAT_COLOR',domain='POINT')
    used = {v for p in mesh.polygons if p.material_index in shells for v in p.vertices}
    count = 0
    for v in mesh.vertices:
        weight = 0
        if v.index in used:
            k = min(range(len(patches)),key=lambda k:patch_radius(v.co,patches[k]))
            r = patch_radius(v.co,patches[k])
            if v.co.z > roofs[k]-.4:
                band = math.exp(-((r-(1.01 if grade=='D2' else .74))/.20)**2)
                # Broken-up scuffs follow the damaged band, not the whole aircraft.
                noise = .5+.27*math.sin(v.co.x*61+v.co.y*17)+.23*math.sin(v.co.y*83-v.co.x*29)
                weight = max(0,min(1,band*max(0,(noise-.34)/.66)))
        layer.data[v.index].color = (weight,weight,weight,1)
        count += weight > .1
    for index in shells:
        mat = mesh.materials[index]
        nodes,links = mat.node_tree.nodes,mat.node_tree.links
        pbr = next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
        color = pbr.inputs['Base Color']
        source = color.links[0].from_socket if color.is_linked else None
        attr = nodes.new('ShaderNodeVertexColor')
        attr.layer_name = 'DamageWear'
        mix = nodes.new('ShaderNodeMixRGB')
        mix.blend_type = 'MIX'
        links.new(attr.outputs['Color'],mix.inputs[0])
        if source:
            links.new(source,mix.inputs[1])
        else:
            mix.inputs[1].default_value = color.default_value
        mix.inputs[2].default_value = (.19,.17,.14,1)
        links.new(mix.outputs[0],color)
        recipes[mat.name]['wear_vertex_attribute'] = 'DamageWear'
        recipes[mat.name]['wear_color'] = [.19,.17,.14,1]
    return count


def render_sample(obj, size, out):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1200, 900
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new('ReviewWorld')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.47, .55, .65, 1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .65
    scene.view_settings.view_transform = 'AgX'
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.035))
    ground = bpy.context.object
    mat = bpy.data.materials.new('NeutralReviewGround')
    mat.use_nodes = True
    pbr = mat.node_tree.nodes['Principled BSDF']
    pbr.inputs['Base Color'].default_value = (.14, .15, .16, 1)
    pbr.inputs['Roughness'].default_value = .8
    ground.data.materials.append(mat)
    light = bpy.data.lights.new('ReviewKey', 'AREA')
    light.energy, light.size = 3500, 14
    lamp = bpy.data.objects.new('ReviewKey', light)
    scene.collection.objects.link(lamp)
    lamp.location = (3, 0, 16)
    cam = bpy.data.objects.new('ReviewCamera', bpy.data.cameras.new('ReviewCamera'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens = 48
    span = max(size.x, size.y)
    patches = json.loads(obj.get('damage_patches_json', '[]'))
    if patches:
        px, py, rx, ry, _phase = patches[0]
        aim = Vector((px,py,size.z*.29))
        sign = 1 if py > 0 else -1
        distance = max(3.4, max(rx,ry)*4.2)
        eye = aim+Vector((distance*.62,sign*distance*.7,distance*.85))
    else:
        eye, aim = (span*.33,span*-.42,span*.42),(0,0,size.z*.29)
    for view, eye, aim in (
        ('overview', (span*.98, span*-1.05, span*.92), (0, 0, size.z*.4)),
        ('top', (0, -.01, span*1.7), (0, 0, 1)),
        ('detail', eye, aim),
    ):
        cam.location = eye
        cam.rotation_euler = (Vector(aim)-cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = str(out/(obj.name+'_'+view+'.png'))
        bpy.ops.render.render(write_still=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out/(obj.name+'.blend')))


def build(source, out, selected=None):
    out.mkdir(parents=True, exist_ok=True)
    material_path = out/'fighter-materials.json'
    record_path = out/'local-aircraft-geometry.json'
    all_recipes = json.loads(material_path.read_text()) if material_path.exists() else {}
    records = json.loads(record_path.read_text()) if record_path.exists() else []
    requested = selected or MODELS
    generator_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert requested and all(slug in MODELS for slug in requested), requested
    print('REQUESTED_MODELS', json.dumps(list(requested)), flush=True)
    for slug in requested:
        for grade in STATES:
            name = 'Local_'+slug.replace('-', '_')+'_'+grade
            complete = next((r for r in records if r['replacement']==name),None)
            outputs = [out/(name+ext) for ext in ('.blend','.fbx','_overview.png','_top.png','_detail.png')]
            if (complete and complete.get('generator_sha256') == generator_sha256
                    and all(p.exists() and p.stat().st_size > 1000 for p in outputs)):
                print('CHECKPOINT_SKIP',name,flush=True)
                continue
            records = [r for r in records if r['replacement'] != name]
            path = source/(slug+'.glb')
            doc, binary = read_glb(path)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(path))
            parts = [o for o in bpy.context.scene.objects if o.type == 'MESH']
            transforms = {o: Matrix.Scale(.1, 4)@o.matrix_world for o in parts}
            bpy.ops.object.select_all(action='DESELECT')
            for o in parts:
                o.parent = None
                o.matrix_world = Matrix.Identity(4)
                o.data = o.data.copy()
                o.data.transform(transforms[o])
                o.select_set(True)
            bpy.context.view_layer.objects.active = parts[0]
            bpy.ops.object.join()
            obj = bpy.context.view_layer.objects.active
            obj.name = name
            low, high = limits([v.co for v in obj.data.vertices])
            size = high-low
            assert 14 < size.x < 24 and 8 < size.y < 19, (slug, size)
            pivot = Vector(((low.x+high.x)/2, (low.y+high.y)/2, low.z))
            obj.data.transform(Matrix.Translation(-pivot))
            recipes = material_recipes(obj, doc, binary, name, out)
            evidence = {} if grade == 'D0' else damaged_skin(obj, size, slug, grade, recipes)
            obj.data.update()
            assert obj.data.uv_layers
            low, high = limits([v.co for v in obj.data.vertices])
            assert abs(low.z) < .04, (slug, low.z)
            # The active object must remain the aircraft when exporting.
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.export_scene.fbx(filepath=str(out/(name+'.fbx')), use_selection=True,
                axis_forward='-Y', axis_up='Z', object_types={'MESH'}, bake_anim=False,
                mesh_smooth_type='FACE', add_leaf_bones=False)
            all_recipes.update(recipes)
            records.append(dict(model=slug, severity=grade, replacement=name, evidence=evidence,
                generator_sha256=generator_sha256,
                dimensions_m=list(high-low), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                embedded_attribution=doc.get('asset', {}).get('extras', {}), imported_into_ue=False,
                appearance_approved=False))
            render_sample(obj, size, out)
            for destination, data in ((material_path,all_recipes),(record_path,records)):
                temporary = destination.with_suffix('.tmp')
                temporary.write_text(json.dumps(data,indent=2),encoding='utf8')
                temporary.replace(destination)
            print('CHECKPOINT_COMPLETE',name,flush=True)


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--')+1:]
    build(Path(args[0]), Path(args[1]), selected=args[2:] or None)
