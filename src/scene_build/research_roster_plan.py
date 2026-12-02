"""Export the current airport evaluation roster and plan harbor variants."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARBOR = ROOT / "data/metadata/coastal_harbor/targets.json"


def target(name, category, grade, actor, part, evidence, task="part_recheck", **details):
    return dict(
        target_id=name, category=category, severity=grade, actor=actor,
        damaged_parts=[part] if part else [], evidence=evidence, task=task, **details,
    )


def airport():
    # Current saved identities/positions are authoritative. Never resurrect the
    # retired downloaded aircraft from a historical quota reconstruction.
    path = ROOT / 'data/metadata/scene_targets/airport.json'
    catalog = json.loads(path.read_text(encoding='utf8'))
    assert catalog.get('evaluation_tag') == 'ResearchTarget'
    rows = catalog['targets']
    assert len(rows) == 53 and len({r['target_id'] for r in rows}) == 53
    assert not any(r['target_id'].startswith('Survey_Aircraft_') for r in rows)
    return rows


def harbor():
    catalog = {r["id"]: r for r in json.loads(HARBOR.read_text(encoding="utf8"))}
    rows = []

    def add(name, grade, part=None, evidence=None, **details):
        old = catalog[name]
        task = (
            "indoor_entry" if name in ("Building_095", "Building_098") else
            "line_inspection" if name == "Building_107" else "part_recheck"
        )
        rows.append(target(
            name, old["category"].lower(), grade, name, part,
            evidence or old["visible_evidence"], task,
            source="harbor_existing_geometry" if "replacement" not in details else "harbor_new_geometry",
            task_setup="existing" if name in {
                "Building_071", "Building_078", "Building_085", "Building_095",
                "Building_098", "Building_107", "Building_116", "Vessel_026",
                "Vessel_033", "Vessel_035", "Vessel_037", "Vessel_040",
                "Vehicle_075", "Vehicle_084", "Vehicle_092",
            } else "pending", **details,
        ))

    for name in ("Building_008", "Building_078", "Building_107", "Building_116",
                 "Vessel_006", "Vessel_029", "Vessel_033", "Vessel_040",
                 "Vehicle_026", "Vehicle_053", "Vehicle_075", "Vehicle_113"):
        add(name, "D0")
    for name in ("Building_071", "Building_085"):
        add(name, "D1", "雨棚", "单端条纹雨棚撕脱下垂，主体与立面连续。")
    for name in ("Building_095", "Building_098"):
        add(name, "D1", "局部屋面板", "一个坡面的单组板缺失，相邻单组掀起，屋架和墙体主体连续。",
            secondary_tasks=["line_inspection"],
            entry_state="passable" if name == "Building_098" else "blocked",
            breach_ground_truth="configs/missions/coastal_harbor_indoor_entry.json")
    for i, (name, missing) in enumerate(((100, 6), (101, 5), (104, 6), (106, 5)), start=1):
        add(f"Building_{name:03}", "D2", "屋面与屋架",
            f"屋面 12 个板跨中连续损失 {missing} 跨，残余断裂屋架和落地的屋面板可见。",
            replacement=f"ShedRoofCollapse{i}", fit_footprint=True,
            projected_missing_fraction=missing / 12)
    for name in ("Vessel_002", "Vessel_026", "Vessel_037"):
        add(name, "D1", "船壳和栏杆", "局部船壳凹陷及栏杆弯折，船壳主体连续。")
    add("Vessel_035", "D1", "桅杆、船壳和栏杆",
        "独立桅杆弯折，伴随局部船壳凹陷、栏杆弯折；主船体未断裂。")
    add("Vessel_034", "D2", "船壳", "主船壳横向断开，两段错开，断端可见。",
        replacement="SkiffSplitHull", materials_from="skiff")
    add("Vessel_038", "D2", "船壳", "主船壳横向断裂并错位，舱面与外板连续性中断。",
        replacement="TugSplitHull", materials_from="tugboat")
    add("Vessel_032", "D2", "驾驶室与上层结构", "驾驶室和上部舱面大范围塌压，低位船体仍保留。",
        replacement="TrawlerCrushedWheelhouse", materials_from="fishing_trawler")
    add("Vessel_027", "D2", "驾驶室与上层结构", "驾驶室主体和其顶部设备整体压塌，低位船体仍保留。",
        replacement="TugCrushedWheelhouse", materials_from="tugboat")
    for name in ("Vehicle_002", "Vehicle_017", "Vehicle_069", "Vehicle_084"):
        add(name, "D1", "车顶和上车身", "车顶或上车身局部凹陷，整车仍直立且主体连续。")
    for name in ("Vehicle_092", "Vehicle_099"):
        add(name, "D2", "整车与车身外板", "整车侧翻且局部车身变形，按当前评估规则属于整体失稳。")
    add("Vehicle_071", "D2", "驾驶舱与上车身", "上部车身大范围压塌，破裂车顶可见折痕和缺口。",
        replacement="VanCrushedCabin", materials_from="delivery_van")
    add("Vehicle_090", "D2", "驾驶舱与上车身", "驾驶舱上部明显偏折和压塌，车顶外板出现破口。",
        replacement="PickupCrushedCabin", materials_from="pickup_truck")
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, rows in (("Airport", airport()), ("CoastalHarbor", harbor())):
        (out / f"{name}-spec.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8",
        )
