"""Export visible major damage for the balanced CoastalHarbor roster.

Run Blender with --python this_file -- output_directory CoastalHarbor/library.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
from harbor_meshes import OUT, building

LIBRARY = Path(sys.argv[sys.argv.index("--") + 2])


def load_mesh(family):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    name = family.replace("-", "_")
    bpy.ops.import_scene.fbx(filepath=str(LIBRARY / family / (name + ".fbx")))
    (obj,) = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    return obj


def export_mesh(obj, name):
    obj.name = name
    obj.data.update()
    bpy.ops.export_scene.fbx(
        filepath=str(OUT / (name + ".fbx")), use_selection=True,
        axis_forward="-Y", axis_up="Z", bake_anim=False, mesh_smooth_type="FACE",
    )


def split_hull(family, name, seam_fraction, swivel):
    obj = load_mesh(family)
    mesh = obj.data
    xmin, xmax = min(v.co.x for v in mesh.vertices), max(v.co.x for v in mesh.vertices)
    length = xmax - xmin
    beam = max(v.co.y for v in mesh.vertices) - min(v.co.y for v in mesh.vertices)
    seam = xmin + length * seam_fraction
    gap = length * .045
    bm = bmesh.new()
    bm.from_mesh(mesh)
    for x in (seam - gap / 2, seam + gap / 2):
        bmesh.ops.bisect_plane(
            bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=(x, 0, 0),
            plane_no=(1, 0, 0), dist=.00001,
        )
    remove = [f for f in bm.faces if abs(f.calc_center_median().x - seam) < gap * .49]
    if not remove:
        raise RuntimeError(f"No shell faces cut for {name}")
    bmesh.ops.delete(bm, geom=remove, context="FACES")
    turn = Euler((0, 0, math.radians(swivel))).to_matrix()
    anchor = Vector((seam, 0, 0))
    for vert in bm.verts:
        x, y, z = vert.co
        near_cut = max(0.0, 1 - abs(x - seam) / (gap * 2))
        vert.co.x += near_cut * gap * .18 * math.sin(24 * y / beam + 3 * z)
        if x > seam:
            vert.co = anchor + turn @ (vert.co - anchor) + Vector((gap * .55, beam * .07, 0))
    bm.to_mesh(mesh)
    bm.free()
    export_mesh(obj, name)


def crushed_structure(family, name, floor, strike, width, depression):
    obj = load_mesh(family)
    mesh = obj.data
    xmin, xmax = min(v.co.x for v in mesh.vertices), max(v.co.x for v in mesh.vertices)
    ymax = max(abs(v.co.y) for v in mesh.vertices)
    zmax = max(v.co.z for v in mesh.vertices)
    for vert in mesh.vertices:
        x, y, z = vert.co
        u = (x - xmin) / (xmax - xmin)
        weight = math.exp(-((u - strike) / width) ** 4)
        rise = max(0, z - zmax * floor)
        if rise:
            vert.co.z -= rise * weight * depression * (.59 + .41 * (y / ymax + 1) / 2)
            vert.co.y += rise * weight * .23
    export_mesh(obj, name)


def crushed_vehicle(family, name, impact):
    obj = load_mesh(family)
    mesh = obj.data
    xmin, xmax = min(v.co.x for v in mesh.vertices), max(v.co.x for v in mesh.vertices)
    length = xmax - xmin
    half_width = max(abs(v.co.y) for v in mesh.vertices)
    height = max(v.co.z for v in mesh.vertices)
    center = xmin + impact * length
    fracture_x = (center - .115 * length, center + .095 * length)
    fracture_y = -.12 * half_width
    fracture_z = .79 * height
    bm = bmesh.new()
    bm.from_mesh(mesh)
    planes = [(0, x) for x in (*fracture_x, center - .18 * length, center + .16 * length)]
    planes += [(1, fracture_y), (1, half_width * .32), (2, fracture_z)]
    rim = set()
    for axis, value in planes:
        point, normal = Vector((0, 0, 0)), Vector((0, 0, 0))
        point[axis], normal[axis] = value, 1
        cut = bmesh.ops.bisect_plane(
            bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=point,
            plane_no=normal, dist=.00001,
        )
        if (axis == 0 and value in fracture_x) or axis == 1 and value == fracture_y:
            rim.update(v for v in cut["geom_cut"] if isinstance(v, bmesh.types.BMVert))
    panels = []
    for face in bm.faces:
        x, y, z = face.calc_center_median()
        if fracture_x[0] < x < fracture_x[1] and y > fracture_y and z > fracture_z:
            panels.append(face)
    assert len(panels) >= 5, (name, len(panels))
    bmesh.ops.delete(bm, geom=panels, context="FACES")
    for v in bm.verts:
        x, y, z = v.co
        u = (x - center) / length
        crush = min(1, max(0, 1.6 - abs(u) * 6.4))
        above_sill = max(0, z - .43 * height)
        asymmetry = .73 + .27 * (y / half_width)
        v.co.z -= crush * above_sill * asymmetry
        v.co.y += crush * above_sill * (.20 + .14 * (y / half_width))
        if v in rim and z > fracture_z:
            v.co.x += .027 * math.sin(y * 49 + z * 27)
            v.co.z += .060 * math.cos(x * 49 + y * 21)
    bm.to_mesh(mesh)
    bm.free()
    export_mesh(obj, name)


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for i, broken in enumerate((
        ((-1, 1), (-1, 2), (-1, 3), (-1, 4), (1, 2), (1, 3)),
        ((1, 0), (1, 1), (1, 2), (1, 3), (-1, 1)),
        ((-1, 3), (-1, 4), (-1, 5), (1, 3), (1, 4), (1, 5)),
        ((-1, 1), (-1, 2), (1, 0), (1, 1), (1, 2)),
    ), start=1):
        building("Shed", i % 5, False, failed_roof_bays=broken).save(f"ShedRoofCollapse{i}")
    split_hull("skiff", "SkiffSplitHull", .72, 14)
    split_hull("tugboat", "TugSplitHull", .24, -12)
    crushed_structure("fishing-trawler", "TrawlerCrushedWheelhouse", .26, .51, .46, .94)
    crushed_structure("tugboat", "TugCrushedWheelhouse", .28, .48, .37, .96)
    crushed_vehicle("delivery-van", "VanCrushedCabin", .49)
    crushed_vehicle("pickup-truck", "PickupCrushedCabin", .53)
