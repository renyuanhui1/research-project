"""UE 5.2 editor: build and audit standalone civil storm-assessment maps."""
import json
import math
from collections import Counter
from pathlib import Path

import unreal as u

OUT = Path(__file__).parent
LEVEL = u.get_editor_subsystem(u.LevelEditorSubsystem)
ACTORS = u.get_editor_subsystem(u.EditorActorSubsystem)
ED = u.EditorAssetLibrary
SITES = ("TexelAirfield2km", "Oudeschild2km")
H = "/Game/CoastalHarbor/"
MODELS = {k:"/Game/Airport/ResearchRoster/"+k for k in ["C172Intact","C172BentTip","C172BrokenWing"]}
for key in ["delivery_van","pickup_truck","family_sedan","tugboat","skiff","speedboat","fishing_trawler"]:
    MODELS[key] = H+"Library/"+key+"/"+key
for key in ["TugMinor","TugMajor","TugCabinMajor","SkiffMinor","SkiffMajor","SpeedboatMinor",
            "TrawlerMajor","VanMinor","SedanMinor","VanMajor","PickupMajor","ShedMinor",
            "ShedRoofCollapse1","ShedRoofCollapse2","ShedRoofCollapse3","ShedRoofCollapse4"]:
    MODELS[key] = H+"ModelRefinement/HarborRefined_"+key
for key in ["Shed0","Shed1","Shed2","Shed3","Shed4","ShedTornRoof"]:
    MODELS[key] = H+"Meshes/"+key


def path(name):
    return "/Game/Texel/"+name+"/Maps/"+name


def bounds(actor):
    p,b = actor.get_actor_bounds(False)
    return [round(v/100,4) for v in (p.x,p.y,p.z,b.x,b.y,b.z)]


def inventory():
    models = {}
    for key,asset in MODELS.items():
        mesh = ED.load_asset(asset)
        bb = mesh.get_bounding_box()
        models[key] = dict(size=[round((getattr(bb.max,k)-getattr(bb.min,k))/100,3) for k in "xyz"],
                           slots=len(mesh.static_materials), missing=[i for i,s in enumerate(mesh.static_materials) if not s.material_interface])
    (OUT/"models.json").write_text(json.dumps(models,indent=2))
    for name in SITES:
        assert LEVEL.load_level(path(name))
        buildings = {a.get_actor_label():bounds(a) for a in ACTORS.get_all_level_actors()
                     if a.get_actor_label().startswith("BAG_")}
        (OUT/(name+"-buildings.json")).write_text(json.dumps(buildings))
        u.log("WIND_OK inventory "+name+" "+str(len(buildings)))


def rows(name):
    return json.loads((OUT/(name+"-wind.json")).read_text())


def check(name):
    world = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
    assert world.get_path_name().split(".")[0]==path(name)+"Wind"
    assert "ProjectAirSim" in world.get_world_settings().get_editor_property("default_game_mode").get_name()
    actors = ACTORS.get_all_level_actors()
    lookup = {a.get_actor_label():a for a in actors}
    assert sum(a.actor_has_tag("StormAssessment") for a in actors)==45
    report = []
    for row in rows(name):
        key = row["target_id"]
        actor = lookup[key]
        for tag in [key,"StormAssessment",row["severity"],row["category"]]:
            assert actor.actor_has_tag(tag), (key,tag)
        component = actor.static_mesh_component
        mesh = component.static_mesh
        assert mesh.get_path_name().split(".")[0]==MODELS[row["model"]],key
        assert component.get_num_materials()>0 and all(component.get_material(i) for i in range(component.get_num_materials())),key
        x,y,z,dx,dy,dz = bounds(actor)
        assert max(abs(x-row["xyz"][0]),abs(y-row["xyz"][1]),abs(z-dz-row["xyz"][2]))<.025,key
        assert max(abs(x)+dx,abs(y)+dy)<1000 and min(dx,dy,dz)>.25,key
        assert not row["replace"] or row["replace"] not in lookup
        report.append(dict(scene=name+"Wind",target_id=key,category=row["category"],
                           severity=row["severity"],model=row["model"],ue_actor_name=actor.get_name()))
    assert len(set(r["target_id"] for r in report))==45
    counts = Counter((r["category"],r["severity"]) for r in report)
    assert len(counts)==9 and set(counts.values())=={5},counts
    return report


def build(name):
    destination = path(name)+"Wind"
    if ED.does_asset_exist(destination):
        raise RuntimeError("Refusing to overwrite "+destination)
    assert LEVEL.load_level(path(name))
    existing = {a.get_actor_label():a for a in ACTORS.get_all_level_actors()}
    for row in rows(name):
        if row["replace"]:
            assert ACTORS.destroy_actor(existing[row["replace"]])
        mesh = ED.load_asset(MODELS[row["model"]])
        goal = u.Vector(*(v*100 for v in row["xyz"]))
        a = ACTORS.spawn_actor_from_object(mesh,goal,u.Rotator(yaw=row["yaw"]))
        a.set_actor_scale3d(u.Vector(*row["scale"]))
        center,extent = a.get_actor_bounds(False)
        a.set_actor_location(a.get_actor_location()+goal-center+u.Vector(0,0,extent.z),False,False)
        a.set_actor_label(row["target_id"])
        a.set_folder_path("StormAssessment/"+row["category"].title()+"/"+row["severity"])
        a.set_editor_property("tags",["StormAssessment",row["target_id"],row["category"],row["severity"]])
    world = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
    assert u.EditorLoadingAndSavingUtils.save_map(world,destination)
    u.log("WIND_OK saved "+destination)


command = u.SystemLibrary.get_command_line()
if "-WindInventory" in command:
    inventory()
elif "-WindBuild" in command:
    for site in SITES:
        build(site)
elif "-WindVerify" in command:
    roster = []
    for site in SITES:
        assert LEVEL.load_level(path(site))
        assert not any(a.actor_has_tag("StormAssessment") for a in ACTORS.get_all_level_actors())
        assert LEVEL.load_level(path(site)+"Wind")
        roster.extend(check(site))
        u.log("WIND_OK reload "+site+" "+str(len(roster)))
    (OUT/"texel_wind90.json").write_text(json.dumps({"targets":roster},indent=2))
