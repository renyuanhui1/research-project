"""Offline unit tests for Coastal Harbor Task 3 continuous linear inspection metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor.line_inspection import (
    DEFAULT_LINE_CONFIG,
    evaluate_line_coverage_and_damage,
    flight_point_ned,
    line_point_ue,
    project_line_point,
)
from harbor.part_recheck import camera_rot_from_yaw_pitch


def _rot_to_quat_wxyz(r: np.ndarray) -> list[float]:
    tr = float(np.trace(r))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        return [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    return [1.0, 0.0, 0.0, 0.0]


class HarborLineInspectionTests(unittest.TestCase):
    def test_retired_profile_rejected_before_connecting_or_writing(self) -> None:
        import asyncio
        from tempfile import TemporaryDirectory
        from harbor.line_inspection import run_line_inspection

        with TemporaryDirectory() as directory:
            output = Path(directory) / "not-created"
            with self.assertRaisesRegex(ValueError, "historical line profile"):
                asyncio.run(run_line_inspection(
                    cfg={"current_scene_compatible": False}, address="unused",
                    out_dir=output, vlm_client=None))
            self.assertFalse(output.exists())

    def test_synthetic_line_coverage_and_boundary_localization(self) -> None:
        cfg = json.loads(DEFAULT_LINE_CONFIG.read_text(encoding="utf-8"))
        spec = cfg["line_spec"]
        gt = cfg["evaluation_gt"]["damage_intervals_m"]
        gt_start, gt_end = gt[0]

        frames = []
        for idx, s in enumerate(np.linspace(0.0, 32.2, 15)):
            cam_ned, yaw_deg = flight_point_ned(spec, float(s))
            cam_rot = camera_rot_from_yaw_pitch(math.radians(yaw_deg), float(spec["camera_pitch_deg"]))
            # Project synthetic GT damage span into this camera frame
            us = []
            for ds in np.linspace(gt_start, gt_end, 40):
                proj = project_line_point(
                    pt_ue=line_point_ue(spec, float(ds)),
                    cam_pos_ned=cam_ned,
                    cam_rot=cam_rot,
                )
                if proj["in_frame"] and proj["u_norm"] is not None:
                    us.append(proj["u_norm"])
            has_dmg = len(us) >= 3
            vlm_res = {
                "roof_visible": True,
                "has_roof_damage": has_dmg,
                "damage_u_start": min(us) if has_dmg else 0.0,
                "damage_u_end": max(us) if has_dmg else 0.0,
            }
            frames.append(
                {
                    "frame_index": idx,
                    "s_target_m": float(s),
                    "capture": {
                        "cam_pos_ned": cam_ned,
                        "cam_rot_wxyz": _rot_to_quat_wxyz(cam_rot),
                    },
                    "vlm_result": vlm_res,
                }
            )

        m = evaluate_line_coverage_and_damage(
            frames=frames,
            line_spec=spec,
            gt_damage_intervals=gt,
        )
        self.assertEqual(m["effective_coverage_ratio"], 1.0)
        self.assertEqual(m["missed_segment_count"], 0)
        self.assertLessEqual(m["damage_start_error_m"], 0.6)
        self.assertLessEqual(m["damage_end_error_m"], 0.6)
        self.assertGreater(m["damage_interval_iou"], 0.90)


class LineSurfaceModeTests(unittest.TestCase):
    def test_surface_mode_prompts_keep_eave_default(self) -> None:
        from harbor.line_inspection import LINE_FRAME_SYSTEM_PROMPT, analyze_line_frame, get_line_frame_prompts

        eave, request = get_line_frame_prompts("eave", "LINE-ID", 0, "F-0")
        self.assertEqual(eave, LINE_FRAME_SYSTEM_PROMPT)
        self.assertIn("LINE-ID", request)
        self.assertIn("弹坑", get_line_frame_prompts("runway", "line", 0, "F-0")[0])
        self.assertIn("屋间空档", get_line_frame_prompts("residential_row", "line", 0, "F-0")[0])
        with self.assertRaises(ValueError):
            get_line_frame_prompts("ocean", "line", 0, "F-0")
        response = analyze_line_frame(
            vlm_client=None, neutral_id="line", frame_idx=0, image_path=Path("unused"), surface_mode="runway",
        )
        self.assertIn("跑道", response.result["damage_description"])

    def _analyze_profile(self, mode, profile, **line_options):
        from tempfile import TemporaryDirectory
        from harbor.line_inspection import analyze_line_frame_rgbd

        spec = {
            "surface_mode": mode, "building_origin_ue_m": [0.0, 0.0, 0.0],
            "axis_x_ue": [1.0, 0.0, 0.0], "axis_y_ue": [0.0, 1.0, 0.0],
            "eave_y_offset_m": 0.0, "eave_z_ue_m": 0.0, "local_x_at_s0_m": -5.0,
            "s_min_m": 0.0, "s_max_m": 10.0, "gap_drop_thresh_m": 2.5,
            **line_options,
        }
        camera = [0.0, 12.0, -6.0]
        rotation = camera_rot_from_yaw_pitch(-math.pi / 2, -math.degrees(math.atan2(6, 12)))
        end_us = [
            project_line_point(pt_ue=line_point_ue(spec, s), cam_pos_ned=camera, cam_rot=rotation)["u_norm"]
            for s in (0.0, 10.0)
        ]
        cols = np.arange(640) / 640.0
        distances_along_line = 10.0 * (cols - end_us[0]) / (end_us[1] - end_us[0])
        distance = np.sqrt((distances_along_line - 5.0) ** 2 + 12.0 ** 2 + 6.0 ** 2)
        depth = np.tile(distance + profile(distances_along_line), (360, 1))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "frame.npz"
            np.savez_compressed(path, depth_m=depth)
            result, _ = analyze_line_frame_rgbd(
                capture={"npz_path": path, "cam_pos_ned": camera, "cam_rot_wxyz": _rot_to_quat_wxyz(rotation)},
                line_spec=spec,
            )
        return result

    def test_runway_trend_removed_and_signed_damage_detected(self) -> None:
        plane = lambda s: 0.14 * s - 0.35
        self.assertFalse(self._analyze_profile("runway", plane)["has_roof_damage"])
        for sign, description in [(1, "凹陷"), (-1, "隆起")]:
            with self.subTest(sign=sign):
                result = self._analyze_profile("runway", lambda s: plane(s) + sign * 0.9 * ((s > 3) & (s < 5)))
                self.assertTrue(result["has_roof_damage"])
                self.assertIn(description, result["damage_description"])
                self.assertGreater(result["damage_u_end"], result["damage_u_start"])

    def test_residential_gap_ignored_and_roof_defect_detected(self) -> None:
        roof = lambda s: 0.1 * s + 6.0 * ((s > 4.0) & (s < 6.0))
        intact = self._analyze_profile("residential_row", roof)
        self.assertTrue(intact["roof_visible"])
        self.assertFalse(intact["has_roof_damage"])
        damage = self._analyze_profile("residential_row", lambda s: roof(s) - 0.9 * ((s > 1.25) & (s < 2.25)))
        self.assertTrue(damage["has_roof_damage"])

    def test_multi_building_eave_masks_gap_and_keeps_breaches(self) -> None:
        gap = lambda s: 12.0 * ((s > 4) & (s < 6))
        spans = [[0, 4], [6, 10]]
        intact = self._analyze_profile("eave", gap, building_spans_m=spans)
        self.assertFalse(intact["has_roof_damage"])
        damaged = self._analyze_profile(
            "eave", lambda s: gap(s) + 8.0 * (((s > 1) & (s < 2)) | ((s > 7) & (s < 8))),
            building_spans_m=spans,
        )
        first, second = damaged["damage_s_intervals_m"]
        self.assertLess(first[1], 4)
        self.assertGreater(second[0], 6)

    def test_hybrid_detects_dark_shallow_road_damage(self) -> None:
        from tempfile import TemporaryDirectory

        import cv2
        from scipy.spatial.transform import Rotation
        from harbor.line_inspection import analyze_line_frame_hybrid, analyze_line_frame_rgbd

        spec = json.loads((DEFAULT_LINE_CONFIG.parent / "airport_road_runway_d1.json").read_text())["line_spec"]
        s = 90.0
        camera, yaw = flight_point_ned(spec, s)
        qx, qy, qz, qw = Rotation.from_matrix(camera_rot_from_yaw_pitch(math.radians(yaw), -90)).as_quat()
        yy, xx = np.mgrid[:360, :640]
        depth = 20 * np.sqrt(1 + ((xx + 0.5 - 320) / 320) ** 2 + ((yy + 0.5 - 180) / 320) ** 2)
        depth[(abs(xx - 320) < 20) & (abs(yy - 180) < 20)] += 0.06
        pavement = np.full((360, 640), 128, dtype=np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            np.savez_compressed(path / "depth.npz", depth_m=depth)
            capture = {"npz_path": path / "depth.npz", "jpg_path": path / "road.jpg",
                       "cam_pos_ned": camera, "cam_rot_wxyz": [qw, qx, qy, qz]}
            cv2.imwrite(str(capture["jpg_path"]), pavement)
            self.assertFalse(analyze_line_frame_hybrid(capture=capture, line_spec=spec)[0]["has_roof_damage"])
            cv2.line(pavement, (290, 167), (350, 192), 30, 3)
            cv2.circle(pavement, (320, 180), 17, 65, -1)
            cv2.imwrite(str(capture["jpg_path"]), pavement)
            self.assertFalse(analyze_line_frame_rgbd(capture=capture, line_spec=spec)[0]["has_roof_damage"])
            hybrid, _ = analyze_line_frame_hybrid(capture=capture, line_spec=spec)
        self.assertTrue(hybrid["has_roof_damage"])
        self.assertTrue(any(a < s < b for a, b in hybrid["damage_s_intervals_m"]))

    def test_four_draft_configs_have_complete_line_coverage(self) -> None:
        from scipy.spatial.transform import Rotation

        cases = {
            "d2_warehouse_100": ("Building_100", "eave", 6),
            "d2_warehouse_101": ("Building_101", "eave", 5),
            "intact_warehouse_107": ("Building_107", "eave", 0),
            "residential_row_draft": ("Building_008", "residential_row", 0),
        }
        for suffix, (target, mode, bays) in cases.items():
            with self.subTest(target=target):
                path = DEFAULT_LINE_CONFIG.parent / f"coastal_harbor_line_{suffix}.json"
                cfg = json.loads(path.read_text(encoding="utf-8"))
                spec = cfg["line_spec"]
                gt = cfg["evaluation_gt"]
                self.assertEqual(cfg["target_id"], target)
                self.assertEqual(spec["surface_mode"], mode)
                self.assertEqual(gt.get("damaged_roof_bays", 0), bays)
                self.assertAlmostEqual(np.linalg.norm(line_point_ue(spec, spec["s_max_m"]) - line_point_ue(spec, 0)), spec["s_max_m"])
                self.assertEqual(bool(gt["damage_intervals_m"]), bool(bays))
                frames = []
                for s in np.linspace(0.0, spec["s_max_m"], 20):
                    position, yaw = flight_point_ned(spec, float(s))
                    rot = camera_rot_from_yaw_pitch(math.radians(yaw), spec["camera_pitch_deg"])
                    x, y, z, w = Rotation.from_matrix(rot).as_quat()
                    frames.append({"capture": {"cam_pos_ned": position, "cam_rot_wxyz": [w, x, y, z]}})
                metrics = evaluate_line_coverage_and_damage(
                    frames=frames, line_spec=spec, gt_damage_intervals=gt["damage_intervals_m"],
                )
                self.assertEqual(metrics["effective_coverage_ratio"], 1.0)
                if mode == "residential_row":
                    self.assertEqual(cfg["draft_status"], "pending_ue_row_verification")
                    self.assertTrue(np.allclose(spec["building_origin_ue_m"], [-532.920, 702.491, 25.723], atol=0.001))

    def test_ground_alias_and_long_runway_d1_bump_detected(self) -> None:
        from tempfile import TemporaryDirectory
        from scipy.spatial.transform import Rotation
        from harbor.line_inspection import analyze_line_frame_rgbd, get_line_frame_prompts

        self.assertEqual(
            get_line_frame_prompts("ground", "RW-1", 0, "F-0"),
            get_line_frame_prompts("runway", "RW-1", 0, "F-0"),
        )
        cfg = json.loads((DEFAULT_LINE_CONFIG.parent / "airport_line_runway_main.json").read_text(encoding="utf-8"))
        spec = cfg["line_spec"]
        cam_ned, yaw_deg = flight_point_ned(spec, 55.0)
        cam_rot = camera_rot_from_yaw_pitch(math.radians(yaw_deg), float(spec["camera_pitch_deg"]))
        qx, qy, qz, qw = Rotation.from_matrix(cam_rot).as_quat()
        # Nadir 20m camera: horizontal u spans 40m centered at s=55.0m -> [35m, 75m]
        cols = np.arange(640) / 640.0
        s_cols = 55.0 + (cols - 0.5) * 40.0
        dist_3d = np.sqrt((s_cols - 55.0) ** 2 + 20.0 ** 2)
        bump = -0.16 * ((s_cols >= 52.0) & (s_cols <= 58.0))
        depth = np.tile((dist_3d + bump).astype(np.float32), (360, 1))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runway_d1.npz"
            np.savez_compressed(path, depth_m=depth)
            res, _ = analyze_line_frame_rgbd(
                capture={"npz_path": path, "cam_pos_ned": cam_ned, "cam_rot_wxyz": [qw, qx, qy, qz]},
                line_spec=spec,
            )
        self.assertTrue(res["roof_visible"])
        self.assertTrue(res["has_roof_damage"])
        self.assertIn("隆起", res["damage_description"])
        self.assertGreater(res["damage_u_end"], res["damage_u_start"])

    def test_six_airport_line_configs_have_complete_coverage_and_gt_alignment(self) -> None:
        from scipy.spatial.transform import Rotation

        catalog = json.loads((ROOT / "data/metadata/scene_targets/airport_lines.json").read_text(encoding="utf-8"))
        catalog_by_id = {entry["line_id"]: entry for entry in catalog["lines"]}
        airport = json.loads((ROOT / "data/metadata/scene_targets/airport.json").read_text(encoding="utf-8"))

        expected = {
            "airport_line_runway_main": ("runway", 200.0, 4),
            "airport_line_runway_heldout": ("runway", 120.0, 3),
            "airport_line_runway_intact": ("runway", 100.0, 0),
            "airport_line_eave_long": ("eave", 80.0, 3),
            "airport_line_eave_gap": ("eave", 204.0, 6),
            "airport_line_existing_hangar_13": ("eave", 97.6925, 1),
        }
        for name, (mode, length_m, n_intervals) in expected.items():
            with self.subTest(mission=name):
                cfg = json.loads((DEFAULT_LINE_CONFIG.parent / f"{name}.json").read_text(encoding="utf-8"))
                spec = cfg["line_spec"]
                gt_ivs = cfg["evaluation_gt"]["damage_intervals_m"]
                catalog_entry = catalog_by_id[cfg["neutral_id"]]
                self.assertEqual(cfg["scene_name"], "Airport")
                self.assertEqual(cfg["source_revision"], catalog["revision"])
                expected_map = (
                    airport["outliner"]["before_map_sha256"]
                    if cfg["neutral_id"] in catalog["retired_line_ids"]
                    else catalog["saved_map_sha256"]
                )
                self.assertEqual(cfg["saved_map_sha256"], expected_map)
                self.assertEqual(gt_ivs, catalog_entry["evaluation_gt"]["damage_intervals_m"])
                self.assertEqual(spec["surface_mode"], mode)
                self.assertEqual(len(gt_ivs), n_intervals)
                self.assertAlmostEqual(
                    float(np.linalg.norm(line_point_ue(spec, spec["s_max_m"]) - line_point_ue(spec, spec["s_min_m"]))),
                    length_m,
                    places=2,
                )
                n_pts = int(round((spec["s_max_m"] - spec["s_min_m"]) / spec["sample_spacing_m"])) + 1
                frames = []
                for idx, s in enumerate(np.linspace(spec["s_min_m"], spec["s_max_m"], n_pts)):
                    cam_ned, yaw_deg = flight_point_ned(spec, float(s))
                    cam_rot = camera_rot_from_yaw_pitch(math.radians(yaw_deg), float(spec["camera_pitch_deg"]))
                    qx, qy, qz, qw = Rotation.from_matrix(cam_rot).as_quat()
                    # Project synthetic GT intervals visible in this frame
                    best_us: list[float] = []
                    for a, b in gt_ivs:
                        us = []
                        for ds in np.linspace(a, b, max(8, int(math.ceil((b - a) * 4)))):
                            pr = project_line_point(pt_ue=line_point_ue(spec, float(ds)), cam_pos_ned=cam_ned, cam_rot=cam_rot)
                            if pr["in_frame"] and pr["u_norm"] is not None:
                                us.append(pr["u_norm"])
                        if len(us) >= 3 and len(us) > len(best_us):
                            best_us = us
                    has_dmg = bool(best_us)
                    frames.append(
                        {
                            "frame_index": idx,
                            "s_target_m": float(s),
                            "capture": {"cam_pos_ned": cam_ned, "cam_rot_wxyz": [qw, qx, qy, qz]},
                            "vlm_result": {
                                "roof_visible": True,
                                "has_roof_damage": has_dmg,
                                "damage_u_start": min(best_us) if has_dmg else 0.0,
                                "damage_u_end": max(best_us) if has_dmg else 0.0,
                            },
                        }
                    )
                m = evaluate_line_coverage_and_damage(frames=frames, line_spec=spec, gt_damage_intervals=gt_ivs)
                self.assertEqual(m["effective_coverage_ratio"], 1.0)
                self.assertEqual(m["missed_segment_count"], 0)
                if n_intervals == 0:
                    self.assertEqual(m["predicted_damage_intervals_m"], [])
                    self.assertEqual(m["damage_interval_iou"], 1.0)
                else:
                    self.assertGreater(m["damage_interval_iou"], 0.85)

if __name__ == "__main__":
    unittest.main()
