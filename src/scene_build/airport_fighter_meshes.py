"""Build grounded fighter display meshes for airport visual damage assessment.

Blender 3.6: --python airport_fighter_meshes.py -- ASSET_DIRECTORY OUTPUT_DIRECTORY
Decode the three Tevy GLBs with unpack_harbor_library.cjs before importing.
"""
import json
import math
import re
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

MODELS = (
    ("FighterDeltaClean", "tevy", "delta-fighter", "intact", 0),
    ("FighterMultiroleClean", "vinish", "multirole-fighter", "intact", 0),
    ("FighterVtolClean", "vinish", "vtol-jump-jet", "intact", 0),
    ("FighterVintageLight", "tevy", "vintage-prop-fighter", "outer_panel", 1),
    ("FighterSweptLight", "vinish", "swept-wing-jet-1950s", "outer_panel", -1),
    ("FighterStealthHeavy", "tevy", "stealth-fighter", "break", -1),
    ("FighterSwingHeavy", "vinish", "swing-wing-fighter-bomber", "break", 1),
)


def limits(vertices):
    return (Vector([min(v[i] for v in vertices) for i in range(3)]),
            Vector([max(v[i] for v in vertices) for i in range(3)]))


def detached_store(obj):
    pattern = re.compile(r"\b(?:missile|rocket|bomb|ordnance|hardpoint|pylon|drop tank)s?\b", re.I)
    while obj:
        if pattern.search(re.sub(r"[_-]", " ", obj.name)):
            return True
        obj = obj.parent
    return False


def import_airframe(source):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and not detached_store(o)]
    assert parts, source
    # glTF has nose +Z and Y up. Blender's glTF importer maps +Z to -Y.
    rotation = Matrix.Rotation(math.pi / 2, 4, "Z")
    transforms = {o: rotation @ o.matrix_world for o in parts}
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.parent = None
        part.matrix_world = Matrix.Identity(4)
        part.data = part.data.copy()
        part.data.transform(transforms[part])
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    points = [v.co for v in obj.data.vertices]
    low, high = limits(points)
    pivot = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z))
    obj.data.transform(Matrix.Translation(-pivot))
    return obj


def save_image(image, file):
    image.filepath_raw = str(file)
    image.file_format = "PNG"
    image.save()


def materials(obj, name, output):
    result = {}
    images = {}
    for i, material in enumerate(obj.data.materials):
        material.name = key = f"{name}_M{i:02}"
        pbr = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if pbr is None:
            result[key] = dict(color=list(material.diffuse_color), metallic=0.0, roughness=.55)
            continue
        color = pbr.inputs["Base Color"]
        settings = dict(color=list(color.default_value),
                        metallic=float(pbr.inputs["Metallic"].default_value),
                        roughness=float(pbr.inputs["Roughness"].default_value))
        transmission = float(pbr.inputs["Transmission"].default_value)
        alpha = float(pbr.inputs["Alpha"].default_value)
        if transmission > .25 or alpha < .95:
            settings["opacity"] = min(.52, max(.23, alpha * (1 - .66 * transmission)))
            settings["color"] = [min(.27, x * .32) for x in settings["color"][:3]] + [1]
        color_node = color.links[0].from_node if color.is_linked else None
        if color_node and color_node.type == "TEX_IMAGE" and color_node.image:
            img = color_node.image
            image_name = images.setdefault(img.name, f"{key}_Color.png")
            if not (output / image_name).exists():
                save_image(img, output / image_name)
            settings["texture"] = image_name
        normal = pbr.inputs["Normal"]
        normal_node = normal.links[0].from_node if normal.is_linked else None
        if normal_node and normal_node.type == "NORMAL_MAP" and normal_node.inputs["Color"].is_linked:
            tex = normal_node.inputs["Color"].links[0].from_node
            if tex.type == "TEX_IMAGE" and tex.image:
                image_name = images.setdefault(tex.image.name, f"{key}_Normal.png")
                if not (output / image_name).exists():
                    save_image(tex.image, output / image_name)
                settings["normal"] = image_name
        result[key] = settings
    return result


def cut_plane(bm, point, normal):
    return bmesh.ops.bisect_plane(
        bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=point,
        plane_no=normal, dist=.00004,
    )


def outer_panel(obj, size, side):
    """A crease in one outer wing panel, with uninterrupted wing span."""
    depth = min(.38, size.y * .039)
    width = size.y / 2
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for v in (.70, .77, .84, .91):
        cut_plane(bm, (0, side * width * v, 0), (0, side, 0))
    moved = 0
    for vert in bm.verts:
        x, y, z = vert.co
        wing = side * y / width
        if wing < .66:
            continue
        # The small dent is nested inside a broader crease at the edge of the panel.
        rise = max(0, (wing - .69) / .31)
        wrinkle = math.exp(-((wing - .83) / .09) ** 2) * (
            .19 * math.sin(x * 6.3) - .13 * math.sin(x * 10.1 + .8) - .23
        )
        vert.co.z += depth * (.88 * rise ** 1.25 + wrinkle)
        vert.co.x -= depth * rise ** 2 * (.42 + .32 * math.sin(z * 7))
        moved += 1
    assert moved > 12
    bm.to_mesh(obj.data)
    bm.free()
    return {"modified_vertices": moved, "nominal_fold_depth_m": round(depth, 3),
            "wing_side_local_y": side}


def folded_fragment_vertices(a, b, height, side, thickness):
    return [
        (a.x, a.y, a.z), (b.x, b.y, b.z),
        (b.x - thickness, b.y + side * .15, b.z - height * .21),
        ((b.x + a.x) / 2 + thickness, (b.y + a.y) / 2 + side * .24,
         (b.z + a.z) / 2 - height),
        (a.x + thickness, a.y + side * .12, a.z - height * .34),
    ]


def join_tear_details(obj, edge, side, key, specs):
    """Fabricate visible generic torn skin and rib remnants at the edit boundary."""
    ordered = sorted(edge, key=lambda p: p.x)
    if ordered[-1].x - ordered[0].x < .7:
        raise ValueError("Broken wing edge has insufficient chord")
    bright = f"{key}_CutMetal"
    dark = f"{key}_InnerMetal"
    specs[bright] = dict(color=[.25, .263, .27, 1], metallic=.62, roughness=.55)
    specs[dark] = dict(color=[.062, .068, .066, 1], metallic=.30, roughness=.73)
    vertices, faces, slots = [], [], []
    extent = ordered[-1].x - ordered[0].x

    def patch(points, slot):
        start = len(vertices)
        vertices.extend(points)
        faces.append(tuple(range(start, start + len(points))))
        slots.append(slot)

    for i, t in enumerate((.19, .35, .53, .72, .83)):
        x = ordered[0].x + t * extent
        nearby = sorted(ordered, key=lambda p: abs(p.x - x))[:12]
        high, low = max(nearby, key=lambda p: p.z), min(nearby, key=lambda p: p.z)
        if not .09 < high.z - low.z < .53:
            low = high - Vector((0, 0, .17 + .025 * (i % 3)))
        stem = .16 + .065 * (i % 3)
        shift = Vector((-.035, side * stem, -.05 + .035 * (i % 2)))
        half = Vector((.035 + .006 * (i % 2), 0, .008))
        lo_outer, hi_outer = low + shift, high + shift * .69
        # Exposed ribs have thickness and staggered lengths.
        rib = [low - half, high - half, hi_outer - half, lo_outer - half,
               low + half, high + half, hi_outer + half, lo_outer + half]
        for panel in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (3, 2, 6, 7)):
            patch([rib[k] for k in panel], 1)
        if i in (0, 2, 3):
            wider = .13 + .06 * (i % 3)
            a = high - Vector((wider, 0, 0))
            b = high + Vector((wider * 1.15, 0, .018))
            skin = folded_fragment_vertices(a, b, .16 + .07 * i, side, .028)
            # A seam down the flap keeps it from reading like a sheet without thickness.
            patch([skin[k] for k in (0, 1, 4)], 0)
            patch([skin[k] for k in (1, 2, 3, 4)], 0)
            patch([(x, y, z - .018) for x, y, z in reversed(skin)], 1)

    mesh = bpy.data.meshes.new(key + "_BreakDetails")
    mesh.from_pydata(vertices, [], faces)
    for name in (bright, dark):
        mesh.materials.append(bpy.data.materials.new(name))
    for poly, slot in zip(mesh.polygons, slots):
        poly.material_index = slot
    fragments = bpy.data.objects.new(key + "_BreakDetails", mesh)
    bpy.context.collection.objects.link(fragments)
    fragments.select_set(True)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.join()


def break_wing(obj, size, side, key, specs):
    """Remove the outboard span and buckle the remaining skin along an uneven tear."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    half_span = size.y / 2
    is_stealth = key == "FighterStealthHeavy"
    cut_y = half_span * (.50 if is_stealth else .56)
    slope = -.16 if is_stealth else .125
    normal = Vector((slope, side, .015))
    point = Vector((-.055 * size.x, side * cut_y, .36 * size.z))

    # Insert several short-chord edges before creating the main opening,
    # so the original wing's long triangles do not dictate a straight seam.
    for factor in (-.31, -.25, -.19, -.13, -.07, -.01, .055, .12, .19):
        cut_plane(bm, (factor * size.x, 0, 0), (1, 0, 0))
    cut = cut_plane(bm, point, normal)
    cut_verts = {
        v for v in cut["geom_cut"]
        if isinstance(v, bmesh.types.BMVert) and
        -.35 * size.x < v.co.x < .28 * size.x and v.co.z > .18 * size.z
    }
    # Ignore the fuselage, landing gear and tail. Only the principal wing
    # outside the slanted edge is absent.
    removed = []
    for face in bm.faces:
        center = face.calc_center_median()
        if (-.35 * size.x < center.x < .28 * size.x and center.z > .18 * size.z
                and side * center.y > .36 * half_span
                and normal.dot(center - point) > .00022):
            removed.append(face)
    assert len(cut_verts) > 10 and len(removed) > 20, (key, len(cut_verts), len(removed))
    removed_count = len(removed)
    bmesh.ops.delete(bm, geom=removed, context="FACES")
    rng = .14 if is_stealth else .19
    for vert in bm.verts:
        x, y, z = vert.co
        if not -.36 * size.x < x < .28 * size.x or z < .17 * size.z:
            continue
        distance = normal.dot(vert.co - point)
        if side * y < .31 * half_span or abs(distance) > .95:
            continue
        weight = max(0.0, 1 - abs(distance) / .95)
        if vert in cut_verts:
            irregular = rng * (.64 * math.sin(x * 7.6 + .4) + .36 * math.sin(x * 13.9 + 2.8 * z))
            vert.co.y += side * irregular
        sign = 1 if is_stealth else -1
        vert.co.z += sign * weight ** 1.45 * (
            (.29 if is_stealth else .46) + .12 * math.sin(x * 3.2 + z * 7.0)
        )
        vert.co.x -= weight * (.05 if is_stealth else .23)
    edge = [v.co.copy() for v in cut_verts if v.is_valid]
    bm.to_mesh(obj.data)
    bm.free()
    join_tear_details(obj, edge, side, key, specs)
    return {"removed_faces": removed_count, "irregular_cut_boundary_vertices": len(edge),
            "nominal_fracture_offset_m": round(cut_y, 3), "wing_side_local_y": side,
            "visible_rib_remnants": 5}


def build(source, output):
    all_materials, summary = {}, {}
    for name, vendor, slug, damage, side in MODELS:
        path = source / vendor / (f"{slug}/model.gltf" if vendor == "tevy" else f"{slug}.glb")
        obj = import_airframe(path)
        obj.name = name
        base_low, base_high = limits([v.co for v in obj.data.vertices])
        size = base_high - base_low
        specs = materials(obj, name, output)
        evidence = {}
        if damage == "outer_panel":
            evidence = outer_panel(obj, size, side)
        elif damage == "break":
            evidence = break_wing(obj, size, side, name, specs)
        obj.data.update()
        final_low, final_high = limits([v.co for v in obj.data.vertices])
        assert abs(final_low.z) < .04 and 8 < size.x < 22 and 7 < size.y < 19, (name, size)
        bpy.ops.export_scene.fbx(
            filepath=str(output / (name + ".fbx")), use_selection=True,
            axis_forward="-Y", axis_up="Z", object_types={"MESH"}, bake_anim=False,
            mesh_smooth_type="FACE", add_leaf_bones=False,
        )
        all_materials.update(specs)
        summary[name] = dict(source=slug, morphology=damage, before_span_m=[round(q, 4) for q in size],
                             after_span_m=[round(q, 4) for q in final_high - final_low], evidence=evidence)
    (output / "fighter-materials.json").write_text(json.dumps(all_materials, indent=2))
    (output / "fighter-geometry.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    stage, destination = map(Path, sys.argv[sys.argv.index("--") + 1:])
    destination.mkdir(parents=True, exist_ok=True)
    build(stage, destination)
