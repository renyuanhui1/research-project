"""Create C172P static visual variants from the FlightGear AC3D exterior.

Blender: --python c172_roster_meshes.py -- c172-common.ac output_directory
The original model and textures are from the c172p team (GPL-2.0).
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy

IMAGE_SLOTS = {"fuselage.png": "Fuselage", "wing.png": "Wing", "tail.png": "Tail",
               "prop.png": "Propeller", "lights.png": "Lights", "glass-alpha.png": "Glass"}
HIDDEN = {"hotspots", "interior", "panel_up", "tiedowns",
          "propeller.fast", "propellercowlplugs"}


def read_exterior(file):
    points, faces, attributes = [], [], []
    lines = iter(file.read_text(encoding="utf8").splitlines())
    assert next(lines) == "AC3Db"
    for line in lines:
        if line == "OBJECT world":
            break

    def read_node(object_line, excluded=False):
        assert object_line.startswith("OBJECT ")
        name = texture = ""
        vertices, surfaces = [], []
        for line in lines:
            key, _, value = line.partition(" ")
            if key == "name":
                name = value.strip('"').lower()
            elif key == "texture":
                texture = value.strip('"')
            elif key == "data":
                next(lines)
            elif key == "numvert":
                vertices = [tuple(map(float, next(lines).split())) for _ in range(int(value))]
            elif key == "numsurf":
                for _ in range(int(value)):
                    flags = int(next(lines).split()[1], 16)
                    next(lines)  # AC3D material index, the exported material is texture-based.
                    size = int(next(lines).split()[1])
                    refs = [next(lines).split() for _ in range(size)]
                    if flags & 0x0F == 0 and size >= 3:
                        surfaces.append(([(int(v), float(s), float(t)) for v, s, t in refs], flags))
            elif key == "kids":
                n = int(value)
                break
            elif key in ("rot", "loc"):
                raise ValueError("The pinned AC3D source is expected to have baked transforms.")
        skip = excluded or name in HIDDEN
        if not skip and vertices and surfaces and texture in IMAGE_SLOTS:
            start = len(points)
            points.extend((-x, z, y) for x, y, z in vertices)
            for refs, flags in surfaces:
                faces.append([start + v for v, _, _ in refs])
                attributes.append((IMAGE_SLOTS[texture], [(s, t) for _, s, t in refs], bool(flags & 0x10)))
        for _ in range(n):
            read_node(next(lines), skip)

    read_node("OBJECT world")
    assert len(points) > 12000 and len(faces) > 12000, (len(points), len(faces))
    bottom = min(z for _, _, z in points)
    cx = (min(x for x, _, _ in points) + max(x for x, _, _ in points)) / 2
    return [(x - cx, y, z - bottom) for x, y, z in points], faces, attributes


def export_variant(source, out, name, grade):
    points, faces, attributes = source
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    uv = mesh.uv_layers.new(name="PaintUV")
    materials = {}
    for poly, (key, coords, smooth) in zip(mesh.polygons, attributes):
        if key not in materials:
            materials[key] = len(mesh.materials)
            mesh.materials.append(bpy.data.materials.get("C172_" + key) or bpy.data.materials.new("C172_" + key))
        poly.material_index = materials[key]
        poly.use_smooth = smooth
        for loop, coord in zip(poly.loop_indices, coords):
            uv.data[loop].uv = coord

    if grade == "D1":
        for v in mesh.vertices:
            x, y, z = v.co
            if y > 4.15 and z > 1.30:
                bend = min(1.0, (y - 4.15) / 1.47)
                v.co.z += .43 * bend ** 1.5 * (1 + .21 * math.sin(5 * x))
                v.co.x -= .12 * bend ** 2
    elif grade == "D2":
        bm = bmesh.new()
        bm.from_mesh(mesh)
        cut = bmesh.ops.bisect_plane(
            bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=(0, -2.67, 0),
            plane_no=(0, 1, 0), dist=.00001, clear_inner=True,
        )
        ends = [v for v in cut["geom_cut"] if isinstance(v, bmesh.types.BMVert)]
        assert ends
        for v in ends:
            v.co.y += .095 * math.sin(19 * v.co.x + 6 * v.co.z)
            v.co.z -= .07 * math.cos(17 * v.co.x)
        bm.to_mesh(mesh)
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.export_scene.fbx(filepath=str(out / (name + ".fbx")), use_selection=True,
                             axis_forward="-Y", axis_up="Z", bake_anim=False, mesh_smooth_type="FACE")
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)


if __name__ == "__main__":
    file, directory = map(Path, sys.argv[sys.argv.index("--") + 1:])
    directory.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = read_exterior(file)
    for grade, name in (("D0", "C172Intact"), ("D1", "C172BentTip"), ("D2", "C172BrokenWing")):
        export_variant(scene, directory, name, grade)
