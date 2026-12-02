"""Apply and cold-verify the two 36-target UE research rosters.

Run inside a rendering Unreal Editor on the named level. The spec and mode
files sit alongside the script. Outputs include the resolved Actor IDs.
"""
import hashlib
import json
import math
import time
import traceback
from collections import Counter
from pathlib import Path

import unreal as u

BASE = Path(__file__).parent
SCOPE = "采集与抵近目标/36目标评测"
TAG = "ResearchTarget36"
FOLDERS = {"aircraft": "飞机", "hangar": "机库", "tower": "塔台",
           "building": "建筑", "vessel": "船只", "vehicle": "车辆"}
COUNTS = {"Airport": {"aircraft": 5, "hangar": 5, "tower": 2},
          "CoastalHarbor": {"building": 4, "vessel": 4, "vehicle": 4}}
EDITOR = u.get_editor_subsystem(u.UnrealEditorSubsystem)
ACTORS = u.get_editor_subsystem(u.EditorActorSubsystem)
LEVEL = u.get_editor_subsystem(u.LevelEditorSubsystem)


def vector_m(v):
    return [round(k / 100, 5) for k in (v.x, v.y, v.z)]


def stem(mesh):
    return mesh.get_path_name().split(".")[0]


def level_actors():
    return ACTORS.get_all_level_actors()


def roster_folder(level, category):
    root = "Airport" if level == "Airport" else "Harbor"
    return f"{root}/{SCOPE}/{FOLDERS[category]}"


def material_texture(file, destination, normal_map=False):
    path = f"{destination}/{file.stem}"
    if u.EditorAssetLibrary.does_asset_exist(path):
        return u.load_asset(path)
    task = u.AssetImportTask()
    task.filename, task.destination_path = str(file), destination
    task.automated = True
    task.save = False
    u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = task.imported_object_paths
    texture = u.load_asset(paths[0]) if paths else None
    if texture is None:
        raise RuntimeError(f"Cannot import texture {file}")
    if normal_map:
        texture.set_editor_property("compression_settings", u.TextureCompressionSettings.TC_NORMALMAP)
        texture.set_editor_property("srgb", False)
    assert u.EditorAssetLibrary.save_loaded_asset(texture, False)
    return texture


def airport_material(slot, source, destination, recipes):
    recipe = recipes.get(slot)
    asset_name = f"M_{slot}"
    if recipe is not None:
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        asset_name = f"M_Fighter_{digest[:12]}"
    asset = f"{destination}/{asset_name}"
    if u.EditorAssetLibrary.does_asset_exist(asset):
        return u.load_asset(asset)
    if recipe is None:
        if not slot.startswith("C172_"):
            raise ValueError(f"Missing airport material recipe for {slot}")
        texture_name = slot.removeprefix("C172_").lower()
        recipe = dict(color=[1, 1, 1, 1], metallic=0, roughness=.49)
        if texture_name == "glass":
            recipe.update(color=[.025, .069, .085, 1], roughness=.22)
        elif texture_name == "lights":
            recipe["color"] = [.32, .36, .36, 1]
        else:
            recipe["texture"] = f"{texture_name.replace('propeller', 'prop')}.png"
    tools = u.AssetToolsHelpers.get_asset_tools()
    mat = tools.create_asset(asset_name, destination, u.Material, u.MaterialFactoryNew())
    graph = u.MaterialEditingLibrary
    if recipe.get("two_sided"):
        mat.set_editor_property("two_sided", True)
    if opacity := recipe.get("opacity"):
        mat.set_editor_property("blend_mode", u.BlendMode.BLEND_TRANSLUCENT)
        mat.set_editor_property("translucency_lighting_mode",
                                u.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
        node = graph.create_material_expression(mat, u.MaterialExpressionConstant, -350, 610)
        node.set_editor_property("r", float(opacity))
        graph.connect_material_property(node, "", u.MaterialProperty.MP_OPACITY)
    if image := recipe.get("texture"):
        node = graph.create_material_expression(mat, u.MaterialExpressionTextureSample, -350, 0)
        node.set_editor_property("texture", material_texture(source / image, destination))
    else:
        node = graph.create_material_expression(mat, u.MaterialExpressionConstant3Vector, -350, 0)
        node.set_editor_property("constant", u.LinearColor(*recipe["color"]))
    if recipe.get("wear_vertex_attribute"):
        base = node
        color = graph.create_material_expression(mat, u.MaterialExpressionConstant3Vector, -350, -170)
        color.set_editor_property("constant", u.LinearColor(*recipe["wear_color"]))
        mask = graph.create_material_expression(mat, u.MaterialExpressionVertexColor, -350, -320)
        node = graph.create_material_expression(mat, u.MaterialExpressionLinearInterpolate, -100, 0)
        graph.connect_material_expressions(base, "", node, "A")
        graph.connect_material_expressions(color, "", node, "B")
        graph.connect_material_expressions(mask, "R", node, "Alpha")
    graph.connect_material_property(node, "", u.MaterialProperty.MP_BASE_COLOR)
    for row, name, prop in ((250, "metallic", u.MaterialProperty.MP_METALLIC),
                            (360, "roughness", u.MaterialProperty.MP_ROUGHNESS)):
        node = graph.create_material_expression(mat, u.MaterialExpressionConstant, -350, row)
        node.set_editor_property("r", float(recipe[name]))
        graph.connect_material_property(node, "", prop)
    if image := recipe.get("metallic_roughness"):
        texture = material_texture(source / image, destination)
        texture.set_editor_property("srgb", False)
        texture.set_editor_property("compression_settings", u.TextureCompressionSettings.TC_MASKS)
        assert u.EditorAssetLibrary.save_loaded_asset(texture, False)
        packed = graph.create_material_expression(mat, u.MaterialExpressionTextureSample, -650, 350)
        packed.set_editor_property("texture", texture)
        packed.set_editor_property("sampler_type", u.MaterialSamplerType.SAMPLERTYPE_MASKS)
        for output, name, prop in (("B", "metallic", u.MaterialProperty.MP_METALLIC),
                                   ("G", "roughness", u.MaterialProperty.MP_ROUGHNESS)):
            multiply = graph.create_material_expression(mat, u.MaterialExpressionMultiply, -180, 350)
            multiply.set_editor_property("const_b", float(recipe[name]))
            graph.connect_material_expressions(packed, output, multiply, "A")
            graph.connect_material_property(multiply, "", prop)
    if image := recipe.get("normal"):
        node = graph.create_material_expression(mat, u.MaterialExpressionTextureSample, -350, 500)
        texture = material_texture(source / image, destination, True)
        if recipe.get("normal_green_flip"):
            texture.set_editor_property("flip_green_channel", True)
            assert u.EditorAssetLibrary.save_loaded_asset(texture, False)
        node.set_editor_property("texture", texture)
        node.set_editor_property("sampler_type", u.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        graph.connect_material_property(node, "", u.MaterialProperty.MP_NORMAL)
    graph.recompile_material(mat)
    assert u.EditorAssetLibrary.save_loaded_asset(mat, False)
    return mat


def import_variants(level, rows, project):
    source = project / "SourceArt" / level / "ResearchRoster"
    destination = f"/Game/{level}/ResearchRoster"
    refresh_file = BASE / f"{level}-refresh-meshes"
    refresh = set(refresh_file.read_text().split()) if refresh_file.exists() else set()
    manifest = source / "fighter-materials.json"
    recipes = json.loads(manifest.read_text(encoding="utf8")) if level == "Airport" and manifest.exists() else {}
    meshes = {}
    for row in rows:
        name = row.get("replacement")
        if not name:
            continue
        asset_path = f"{destination}/{name}"
        new_import = name in refresh or not u.EditorAssetLibrary.does_asset_exist(asset_path)
        if new_import:
            task = u.AssetImportTask()
            opt = u.FbxImportUI()
            opt.automated_import_should_detect_type = False
            opt.mesh_type_to_import = u.FBXImportType.FBXIT_STATIC_MESH
            opt.import_materials = opt.import_textures = opt.import_as_skeletal = False
            opt.static_mesh_import_data.combine_meshes = True
            opt.static_mesh_import_data.auto_generate_collision = False
            opt.static_mesh_import_data.generate_lightmap_u_vs = False
            opt.static_mesh_import_data.vertex_color_import_option = u.VertexColorImportOption.REPLACE
            task.filename = str(source / (name + ".fbx"))
            task.destination_path = destination
            task.options = opt
            task.automated = task.replace_existing = True
            task.save = False
            u.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        mesh = u.load_asset(asset_path)
        if mesh is None:
            raise RuntimeError(f"Missing imported mesh {name}")
        meshes[name] = mesh
        if not new_import and not recipes:
            continue
        materials = {}
        if family := row.get("materials_from"):
            original = u.load_asset(f"/Game/CoastalHarbor/Library/{family}/{family}")
            materials = {str(s.material_slot_name): s.material_interface for s in original.static_materials}
        dirty = new_import
        for i, slot in enumerate(mesh.static_materials):
            key = str(slot.material_slot_name)
            material = (airport_material(key, source, destination, recipes) if level == "Airport"
                        else materials.get(key) or u.load_asset(f"/Game/CoastalHarbor/Materials/M_{key}"))
            if material is None:
                raise RuntimeError(f"Missing material {name}/{key}")
            if material != slot.material_interface:
                mesh.set_material(i, material)
                dirty = True
        if new_import:
            mesh.get_editor_property("body_setup").set_editor_property(
                "collision_trace_flag", u.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE,
            )
        if dirty and not u.EditorAssetLibrary.save_loaded_asset(mesh, False):
            raise RuntimeError(f"Could not save asset {name}")
    return meshes


def available_site(world, row, source, obstacles):
    preferred = row["preferred_xy_m"]
    category = row["category"]
    # Keep a square apron around each assembly and check its ground and scenery.
    radius = {"aircraft": 15, "tower": 12, "hangar": 45}[category]
    offsets = [(0, 0)]
    for distance in (21, 38, 57, 81, 112, 148, 190):
        offsets += [(distance * math.cos(i * math.pi / 4), distance * math.sin(i * math.pi / 4))
                    for i in range(8)]
    for dx, dy in offsets:
        x, y = preferred[0] + dx, preferred[1] + dy
        if any(abs(x - cx) < radius + ex + 5 and abs(y - cy) < radius + ey + 5
               for cx, cy, ex, ey in obstacles):
            continue
        points = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]
        hits = [trace_down(world, x + i * radius * .8, y + j * radius * .8) for i, j in points]
        if any(h is None for h in hits):
            continue
        elevations = [hit[0] for hit in hits]
        if max(elevations) - min(elevations) > .14 or max(elevations) > .26 or min(elevations) < -.18:
            continue
        if not all("/地面/" in hit[1] for hit in hits):
            continue
        obstacles.append((x, y, radius, radius))
        return u.Vector(x * 100, y * 100, elevations[0] * 100 + source.get_actor_location().z)
    raise RuntimeError(f"No clear placement near {preferred} for {row['target_id']}")


def trace_down(world, x, y, ignored=()):
    hit = u.SystemLibrary.line_trace_single(
        world, u.Vector(x * 100, y * 100, 16000), u.Vector(x * 100, y * 100, -1200),
        u.TraceTypeQuery.TRACE_TYPE_QUERY1, True, list(ignored), u.DrawDebugTrace.NONE, True,
    )
    if hit is None:
        return None
    members = hit.to_tuple()
    mesh = next((part.static_mesh for part in members if isinstance(part, u.StaticMeshComponent)), None)
    return members[5].z / 100, stem(mesh) if mesh else ""


def duplicate_assembly(world, row, by_name, obstacles):
    original = [by_name[name] for name in row["copy_from"]]
    origin = original[0].get_actor_location()
    position = available_site(world, row, original[0], obstacles)
    yaw = row["heading_delta_deg"]
    cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    children = []
    for i, source in enumerate(original):
        offset = source.get_actor_location() - origin
        relative = u.Vector(offset.x * cos - offset.y * sin, offset.x * sin + offset.y * cos, offset.z)
        old_rotation = source.get_actor_rotation()
        rotation = u.Rotator(pitch=old_rotation.pitch, yaw=old_rotation.yaw + yaw, roll=old_rotation.roll)
        comp = source.static_mesh_component
        actor = ACTORS.spawn_actor_from_object(comp.static_mesh, position + relative, rotation)
        actor.set_actor_scale3d(source.get_actor_scale3d())
        actor.set_actor_label(row["actor"] + (f"_part{i}" if i else ""))
        for slot, mat in enumerate(comp.get_materials()):
            if mat:
                actor.static_mesh_component.set_material(slot, mat)
        children.append(actor)
    return children


def change_harbor_mesh(actor, row, new):
    if actor.static_mesh_component.static_mesh == new:
        return
    if not row.get("fit_footprint"):
        actor.static_mesh_component.set_static_mesh(new)
        return
    original = actor.static_mesh_component.static_mesh.get_bounding_box()
    replacement = new.get_bounding_box()
    scale = actor.get_actor_scale3d()
    source_span = original.max - original.min
    new_span = replacement.max - replacement.min
    # Match the original industrial plot footprint, with the height of a steel shed.
    target_scale = u.Vector(scale.x * source_span.x / new_span.x,
                            scale.y * source_span.y / new_span.y,
                            scale.z * source_span.z / new_span.z * 1.20)
    actor.static_mesh_component.set_static_mesh(new)
    actor.set_actor_scale3d(target_scale)


def configure(level, rows, project):
    if level == 'Airport':
        raise RuntimeError('Airport uses the distributed evaluation roster; run run_local_aircraft_ue.py evaluation-verify. Do not recreate the retired seven aircraft.')
    world = EDITOR.get_editor_world()
    existing = level_actors()
    by_name = {a.get_name(): a for a in existing}
    by_label = {a.get_actor_label(): a for a in existing}
    meshes = import_variants(level, rows, project)
    obstacles = []
    if level == "Airport":
        for a in existing:
            if not isinstance(a, u.StaticMeshActor):
                continue
            c, e = a.get_actor_bounds(False)
            if 24 < e.z < 19000 and max(e.x, e.y) < 19000:
                obstacles.append((c.x / 100, c.y / 100, e.x / 100, e.y / 100))
    for row in rows:
        key = row["actor"]
        actor = by_name.get(key) or by_label.get(key)
        if actor is None:
            assembly = duplicate_assembly(world, row, by_name, obstacles)
        else:
            assembly = [by_name[k] for k in row["assembly"]] if row.get("assembly") else [actor]
        if variant := row.get("replacement"):
            if level == "Airport":
                component = assembly[0].static_mesh_component
                for i in range(len(component.get_materials())):
                    component.set_material(i, None)
                component.set_static_mesh(meshes[variant])
                assembly[0].set_actor_scale3d(u.Vector(1, 1, 1))
            else:
                change_harbor_mesh(assembly[0], row, meshes[variant])
        folder = roster_folder(level, row["category"])
        for member in assembly:
            member.set_folder_path(folder)
        lead = assembly[0]
        if TAG not in {str(t) for t in lead.tags}:
            lead.tags = list(lead.tags) + [u.Name(TAG)]
        if row.get("copy_from"):
            for i, member in enumerate(assembly[1:], 1):
                member.set_folder_path(folder)
                assert member.get_actor_label() == f"{row['actor']}_part{i}"
    if not LEVEL.save_current_level():
        raise RuntimeError(f"Cannot save {level}")


def verify(level, rows, project):
    if level == 'Airport':
        raise RuntimeError('Use run_local_aircraft_ue.py evaluation-verify for the current 53-target Airport roster')
    all_actors = level_actors()
    by_name = {a.get_name(): a for a in all_actors}
    by_label = {a.get_actor_label(): a for a in all_actors}
    all_tagged = {a.get_name() for a in all_actors if TAG in {str(t) for t in a.tags}}
    measures, found = [], set()
    for row in rows:
        key = row["actor"]
        actor = by_name.get(key) or by_label.get(key)
        if not actor:
            raise RuntimeError(f"Could not find {key} after reload")
        if row.get("assembly"):
            extra = [by_name[k] for k in row["assembly"][1:]]
        elif row.get("copy_from"):
            extra = [by_label[f"{key}_part{i}"] for i in range(1, len(row["copy_from"]))]
        else:
            extra = []
        folder = roster_folder(level, row["category"])
        assert all(str(a.get_folder_path()) == folder for a in [actor, *extra]), key
        found.add(actor.get_name())
        components = [c for a in [actor, *extra] for cls in (u.StaticMeshComponent, u.SkeletalMeshComponent)
                      for c in a.get_components_by_class(cls)]
        meshes = [stem(c.static_mesh if isinstance(c, u.StaticMeshComponent) else c.get_skinned_asset())
                  for c in components]
        if replacement := row.get("replacement"):
            assert meshes[0].endswith("/" + replacement), (key, meshes)
            assert all(components[0].get_materials()), key
        origin, bounds = actor.get_actor_bounds(False)
        ground = {}
        if level == "Airport" and row.get("appearance_family"):
            position = actor.get_actor_location()
            support = trace_down(EDITOR.get_editor_world(), position.x / 100, position.y / 100, [actor])
            assert support and "/地面/" in support[1], (key, support)
            bottom_error = (origin.z - bounds.z) / 100 - support[0]
            assert abs(bottom_error) < .10, (key, support, origin, bounds)
            ground = {"support_mesh": support[1], "bottom_error_m": round(bottom_error, 4)}
        measures.append({**row, "actor": actor.get_name(), "actor_label": actor.get_actor_label(),
                         "actor_path": actor.get_path_name(), "assembly": [a.get_name() for a in [actor, *extra]],
                         "mesh_assets": meshes, "xyz_m": vector_m(actor.get_actor_location()),
                         "center_m": vector_m(origin), "bounds_extent_m": vector_m(bounds), **ground})
    assert found == all_tagged and len(found) == 36, (found, all_tagged)
    counts = Counter((r["category"], r["severity"]) for r in measures)
    expected = {(c, g): n for c, n in COUNTS[level].items() for g in ("D0", "D1", "D2")}
    assert counts == expected, counts
    if level == "Airport" and any(row.get("appearance_family") for row in rows):
        aircraft = [r for r in measures if r["category"] == "aircraft"]
        assert len({r["mesh_assets"][0] for r in aircraft}) == len(aircraft) == 15
        assert len({r["appearance_family"] for r in aircraft if r.get("appearance_family")}) == 7
    out = BASE / f"{level}-verified.json"
    out.write_text(json.dumps(measures, ensure_ascii=False, indent=2), encoding="utf8")
    u.log(f"RESEARCH_ROSTER_VERIFIED {level} {len(measures)}")


def main():
    level = EDITOR.get_editor_world().get_name()
    rows = json.loads((BASE / f"{level}-spec.json").read_text(encoding="utf8"))
    project = Path(u.Paths.convert_relative_path_to_full(u.Paths.project_dir()))
    mode = (BASE / "roster-mode").read_text().strip()
    if mode == "apply":
        configure(level, rows, project)
    elif mode == "verify":
        verify(level, rows, project)
    else:
        raise ValueError(mode)


def run_after_load(_delta):
    if time.monotonic() - start < 3:
        return
    u.unregister_slate_post_tick_callback(callback)
    try:
        u.AutomationLibrary.finish_loading_before_screenshot()
        main()
    except Exception:
        error = traceback.format_exc()
        (BASE / (EDITOR.get_editor_world().get_name() + "-error.txt")).write_text(error, encoding="utf8")
        u.log_error(error)
    finally:
        u.SystemLibrary.quit_editor()


if __name__ == "__main__":
    start = time.monotonic()
    callback = u.register_slate_post_tick_callback(run_after_load)
