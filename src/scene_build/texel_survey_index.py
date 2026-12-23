"""Read only the two Survey maps and export their current camera subjects."""
import json
from pathlib import Path
import unreal as u

out=Path(__file__).parent
data=json.loads((out/"texel_survey90.json").read_text())
levels=u.get_editor_subsystem(u.LevelEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
for name in sorted({r["scene"] for r in data["targets"]}):
    if not levels.load_level(data["map_root"]+"/"+name):
        raise RuntimeError(name)
    lookup={a.get_actor_label():a for a in actors.get_all_level_actors() if a.actor_has_tag("CivilAssessment")}
    for r in data["targets"]:
        if r["scene"]!=name:continue
        a=lookup[r["target_id"]]
        b=a.static_mesh_component.static_mesh.get_bounding_box()
        p=a.get_actor_location()
        r.update(origin_ue_m=[p.x/100,p.y/100,p.z/100],yaw_deg=a.get_actor_rotation().yaw,
                 limits_m=[[getattr(b.min,k)/100,getattr(b.max,k)/100] for k in "xyz"])
    u.log("SURVEY "+name+" "+str(len(lookup)))
(out/"survey_index.json").write_text(json.dumps(data,indent=2))
