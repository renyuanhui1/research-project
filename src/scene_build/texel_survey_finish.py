"""Final paint, weathering and waterline pass, scoped to Survey map actors."""
import json
from pathlib import Path
import unreal as u

out = Path(__file__).parent
survey = json.loads((out / "texel_survey90.json").read_text())
levels = u.get_editor_subsystem(u.LevelEditorSubsystem)
actors = u.get_editor_subsystem(u.EditorActorSubsystem)
assets = u.EditorAssetLibrary


def paint(actor, slots, color):
    component = actor.static_mesh_component
    for j, material in enumerate(component.static_mesh.static_materials):
        slot = str(material.material_slot_name).split("_")[0]
        if slot not in slots:
            continue
        dest = "/Game/TexelSurvey/Paint/" + actor.get_actor_label() + "_" + slot
        source = material.material_interface.get_path_name().split(".")[0]
        instance = assets.load_asset(dest) if assets.does_asset_exist(dest) else assets.duplicate_asset(source, dest)
        u.MaterialEditingLibrary.set_material_instance_vector_parameter_value(instance, "Tint", u.LinearColor(*color, 1))
        assets.save_loaded_asset(instance, False)
        component.set_material(j, instance)


def weather(actor, decal, row):
    # Re-anchor existing stains after the aircraft swaps and folded mesh poses.
    bounds = actor.static_mesh_component.static_mesh.get_bounding_box()
    extent = bounds.max - bounds.min
    index = int(row["target_id"][-3:])
    heavy = row["severity"] == "D2"
    if "helicopter" in row["variant"]:
        x, y = (-.17, .035) if heavy else (.04, .12)
    elif index in (16, 19, 21, 24):
        x, y = -.29, 0
    else:
        x = -.05
        y = (-1 if (index // 2) % 2 else 1) * (.15 if heavy else .30)
    center = actor.get_actor_location() + actor.get_actor_forward_vector() * (x * extent.x)
    center += actor.get_actor_right_vector() * (y * extent.y)
    center.z += extent.z * .49
    decal.set_actor_location(center, False, False)
    length = extent.x * (.54 if heavy else .25)
    width = extent.y * (.43 if heavy else .24)
    decal.get_component_by_class(u.DecalComponent).set_editor_property("decal_size", u.Vector(extent.z * .55, width, length))


for name in sorted({row["scene"] for row in survey["targets"]}):
    if not levels.load_level(survey["map_root"] + "/" + name):
        raise RuntimeError(name)
    scene = {a.get_actor_label(): a for a in actors.get_all_level_actors()}
    for row in survey["targets"]:
        if row["scene"] != name:
            continue
        key = row["target_id"]
        actor = scene[key]
        if key == "TXH_Vessel_010":
            # Keep the flat keel wet but its open interior above the water surface.
            p = actor.get_actor_location()
            p.z = -1.2
            actor.set_actor_location(p, False, False)
        if row["variant"] == "city-taxi":
            tint = (.76, .41, .065) if key.endswith("005") else (.71, .74, .69)
            paint(actor, {"Slot00", "Slot21"}, tint)
        if row["variant"] == "business-jet":
            colors = {16: (.31, .54, .68), 23: (.75, .78, .69), 25: (.58, .68, .79), 24: (.58, .63, .62)}
            i = int(key[-3:])
            if i in colors:
                paint(actor, {"Slot08", "Slot11"}, colors[i])
        if row["category"] == "aircraft" and row["severity"] != "D0":
            weather(actor, scene["Ash_" + key], row)
    if not levels.save_current_level():
        raise RuntimeError(name)
    u.log("SURVEY FINISH " + name)
