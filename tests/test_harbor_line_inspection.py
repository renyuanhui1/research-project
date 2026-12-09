"""Offline unit tests for Coastal Harbor Task 3 continuous linear inspection metrics."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor import line_inspection
from harbor.damage_template_selector import CropAssessment, CropDetection, DamageTemplateSelector, GroundingResult
from harbor.line_inspection import (
    DEFAULT_LINE_CONFIG,
    evaluate_line_coverage_and_damage,
    flight_point_ned,
    line_point_ue,
    project_line_point,
)
from harbor.part_recheck import camera_rot_from_yaw_pitch


def _rot_to_quat_wxyz(r: np.ndarray) -> list[float]:
    x, y, z, w = Rotation.from_matrix(r).as_quat()
    return [float(w), float(x), float(y), float(z)]


class HarborLineInspectionTests(unittest.TestCase):
    def test_cli_wires_approach_options_and_closes_selector_on_error(self):
        with TemporaryDirectory() as directory:
            out_dir = Path(directory)
            config = out_dir / "mission.json"
            config.write_text('{"approach": {}}', encoding="utf-8")
            args = ["--config", str(config), "--out", str(out_dir), "--selector-model", "custom",
                    "--initial-assess-mode", "midrange", "--controller", "cbf_qp", "--dino-device", "cpu",
                    "--no-cbf-depth", "--no-cbf-memory"]
            with (
                patch.object(line_inspection, "RemoteGDINOLoraWorker") as worker,
                patch.object(line_inspection, "OllamaReferringGrounder") as grounder,
                patch.object(line_inspection, "DamageTemplateSelector") as selector,
                patch.object(line_inspection, "run_line_inspection", side_effect=RuntimeError("flight failed")) as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "flight failed"):
                    line_inspection.main(args)
                selector.assert_called_once_with(worker.return_value, grounder.return_value)
                self.assertEqual(grounder.call_args.args[-1], "custom")
                selector.return_value.close.assert_called_once()
                kwargs = run.await_args.kwargs
                self.assertIs(kwargs["selector"], selector.return_value)
                self.assertEqual((kwargs["initial_assess_mode"], kwargs["controller"], kwargs["dino_device"]),
                                 ("midrange", "cbf_qp", "cpu"))
                self.assertEqual(kwargs["cbf_overrides"], {"enable_depth_cbf": False, "enable_obstacle_memory": False})

                run.side_effect = None
                line_inspection.main([*args, "--replay-from", str(out_dir)])
                selector.assert_called_once()
                self.assertIsNone(run.await_args.kwargs["selector"])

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

class LocalLineDetectorTests(unittest.TestCase):
    def test_rgbd_fits_slanted_eave_ignores_background_and_keeps_separate_damage_spans(self):
        u = (np.arange(320) + 0.5) / 320
        front = 21.0 + 5.0 * (u - 0.5)
        off_end = (u < 0.18) | (u > 0.83)
        front[off_end] += 18.0

        def detect(profile):
            depth = profile * np.sqrt(1.0 + (2.0 * (u - 0.5)) ** 2)
            capture = {"depth_arr": np.tile(depth, (180, 1))}
            return line_inspection.analyze_line_frame_rgbd_local(capture=capture)[0]

        intact = detect(front)
        self.assertTrue(intact["roof_visible"])
        self.assertFalse(intact["has_roof_damage"])
        self.assertEqual(intact["damage_u_spans"], [])
        damaged = detect(front + 1.75 * ((u > 0.32) & (u < 0.40)) - 1.1 * ((u > 0.60) & (u < 0.71)))
        self.assertTrue(damaged["has_roof_damage"])
        np.testing.assert_allclose(damaged["damage_u_spans"], [[0.32, 0.40], [0.60, 0.71]], atol=0.01)
        self.assertEqual(damaged["damage_u_start"], damaged["damage_u_spans"][0][0])
        self.assertEqual(damaged["damage_u_end"], damaged["damage_u_spans"][-1][1])
        deep_breach = detect(front + 8.5 * ((u > 0.36) & (u < 0.64)))
        self.assertTrue(deep_breach["has_roof_damage"])
        np.testing.assert_allclose(deep_breach["damage_u_spans"], [[0.36, 0.64]], atol=0.01)
        self.assertEqual(len(deep_breach["damage_bboxes_norm"]), 1)
        bx0, by0, bx1, by1 = deep_breach["damage_bboxes_norm"][0]
        self.assertAlmostEqual(bx0, 0.36, delta=0.02)
        self.assertAlmostEqual(bx1, 0.64, delta=0.02)
        self.assertGreater(by1, by0)

    def test_hybrid_local_detects_shallow_crater_and_adjacent_crack(self):
        import cv2

        yy, xx = np.mgrid[:360, :640]
        depth = 20 * np.sqrt(1 + ((xx + 0.5 - 320) / 320) ** 2 + ((yy + 0.5 - 180) / 320) ** 2)
        pavement = np.full((360, 640, 3), 128, dtype=np.uint8)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nadir.jpg"
            capture = {"jpg_path": path, "depth_arr": depth}
            cv2.imwrite(str(path), pavement)
            intact, _ = line_inspection.analyze_line_frame_hybrid_local(capture=capture)
            self.assertTrue(intact["roof_visible"])
            self.assertFalse(intact["has_roof_damage"])
            self.assertEqual(intact["tarmac_fraction"], 1.0)

            depth[(abs(xx - 320) < 20) & (abs(yy - 180) < 20)] += 0.06
            cv2.line(pavement, (290, 167), (350, 192), (30, 30, 30), 3)
            cv2.circle(pavement, (320, 180), 17, (65, 65, 65), -1)
            cv2.imwrite(str(path), pavement)
            damaged, _ = line_inspection.analyze_line_frame_hybrid_local(capture=capture)
            self.assertTrue(damaged["has_roof_damage"])
            np.testing.assert_allclose(damaged["damage_u_spans"], [[290 / 640, 350 / 640]], atol=0.014)
            self.assertEqual(len(damaged["damage_bboxes_norm"]), 1)
            bx0, by0, bx1, by1 = damaged["damage_bboxes_norm"][0]
            self.assertGreater(by0, 0.30)
            self.assertLess(by1, 0.70)
            self.assertGreater(damaged["tarmac_fraction"], 0.95)

            pavement[:] = (32, 142, 35)
            cv2.imwrite(str(path), pavement)
            non_tarmac, _ = line_inspection.analyze_line_frame_hybrid_local(capture=capture)
            self.assertLess(non_tarmac["tarmac_fraction"], 0.20)

    def test_evaluation_keeps_gaps_between_image_space_damage_spans(self):
        spec = json.loads(DEFAULT_LINE_CONFIG.read_text(encoding="utf-8"))["line_spec"]
        cam_ned, yaw_deg = flight_point_ned(spec, 16.0)
        cam_rot = camera_rot_from_yaw_pitch(math.radians(yaw_deg), spec["camera_pitch_deg"])
        gt = [[11.0, 13.0], [19.0, 21.0]]
        spans = [
            sorted(project_line_point(
                pt_ue=line_point_ue(spec, s), cam_pos_ned=cam_ned, cam_rot=cam_rot,
            )["u_norm"] for s in interval)
            for interval in gt
        ]
        visible = {"cam_pos_ned": cam_ned, "cam_rot_wxyz": _rot_to_quat_wxyz(cam_rot)}
        result = {"has_roof_damage": True, "damage_u_spans": spans, "damage_s_intervals_m": [[11.0, 21.0]],
                  "damage_u_start": min(a for a, _ in spans), "damage_u_end": max(b for _, b in spans)}
        metrics = evaluate_line_coverage_and_damage(
            frames=[{"capture": visible, "vlm_result": result}], line_spec=spec, gt_damage_intervals=gt,
        )
        self.assertEqual(metrics["predicted_damage_intervals_m"], gt)
        self.assertEqual(metrics["damage_interval_iou"], 1.0)


class LineApproachTests(unittest.IsolatedAsyncioTestCase):
    async def _run_mission(self, *, mode="eave", far_level=None, midrange_level="D2", collision=False,
                           use_approach=True, record_video=False, device="cpu", runway_stop="color",
                           scan_collision=False, detector="rgbd", eave_limit=12.0, eave_drift=False):
        cfg_path = DEFAULT_LINE_CONFIG if mode == "eave" else DEFAULT_LINE_CONFIG.with_name("airport_road_runway_d1.json")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        spec = cfg["line_spec"]
        spec.update(s_max_m=4.0, sample_spacing_m=2.0)
        cfg["evaluation_gt"]["damage_intervals_m"] = [] if midrange_level == "D0" else [[1.0, 2.0]]
        start_ned, yaw_deg = flight_point_ned(spec, 0.0)
        oblique = [122.0, 135.0, -65.0]
        servo_final = np.array([17.0, -33.0, -29.0])
        approach_heading = 45.0
        fwd = np.array([math.sqrt(0.5), math.sqrt(0.5)])
        right = np.array([-fwd[1], fwd[0]])
        if use_approach:
            cfg["approach"] = {"start_ned": oblique, "yaw_deg": approach_heading, "camera_pitch_deg": -35.0}
            cfg["approach_servo_defaults"] = {"v_forward_mps": 2.6}
            if mode == "eave":
                cfg["approach"].update(sample_spacing_m=2.0, max_scan_half_span_m=eave_limit)
                # Place the evaluation line on the virtual facade, in the rightward scan direction.
                eave_pos = servo_final + camera_rot_from_yaw_pitch(math.pi / 4, -35.0)[:, 0] * 22.0
                eave_pos[:2] -= 4.0 * right
                spec.update(
                    s_max_m=8.0, building_origin_ue_m=line_inspection.ue_to_ned(eave_pos).tolist(),
                    eave_y_offset_m=0.0, local_x_at_s0_m=0.0, eave_z_ue_m=float(-eave_pos[2]),
                    axis_x_ue=line_inspection.ue_to_ned([*right, 0]).tolist(),
                    axis_y_ue=line_inspection.ue_to_ned([*fwd, 0]).tolist(),
                )
                cfg["evaluation_gt"]["damage_intervals_m"] = [] if midrange_level == "D0" else [[3.0, 5.0]]
            else:
                cfg["approach"]["max_scan_distance_m"] = 6.0 if runway_stop == "max" else 30.0

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        out_dir = Path(directory.name)
        pos = list(oblique)
        yaw = math.radians(yaw_deg)
        pitch = float(spec["camera_pitch_deg"])
        timeline = []
        width, height = 320, 180
        u = (np.arange(width) + 0.5) / width
        v = (np.arange(height) + 0.5) / height
        depth_factor = np.sqrt(1.0 + (2.0 * (u - 0.5)) ** 2 + (2.0 * (v[:, None] - 0.5) * height / width) ** 2)

        async def stage(_drone, position, stage_yaw, stage_pitch, *, precise=False):
            nonlocal yaw, pitch
            timeline.append(("stage", position, stage_yaw, stage_pitch, precise))
            pos[:] = position
            yaw, pitch = math.radians(stage_yaw), stage_pitch

        async def complete(*args, callback, **kwargs):
            callback(True)
            return asyncio.sleep(0)

        async def rotate(new_yaw, **kwargs):
            nonlocal yaw
            yaw = new_yaw
            timeline.append(("rotate", yaw))
            return await complete(**kwargs)

        def set_camera(_camera, pose):
            nonlocal pitch
            pitch = -90.0 if pose == line_inspection._camera_pose(-90.0) else -35.0

        async def move(n, e, d, speed, **kwargs):
            pos[:] = [n, e, d]
            timeline.append(("move", list(pos), speed))
            if scan_collision:
                client.subscribe.call_args.args[1]("collisions", {})
            return await complete(**kwargs)

        def capture(_drone, camera_id, stem, **kwargs):
            self.assertEqual(camera_id, cfg["camera_id"])
            timeline.append(("capture", stem.name))
            stem.parent.mkdir(parents=True, exist_ok=True)
            path = stem.with_suffix(".jpg")
            color = (132, 132, 132)
            if not use_approach or stem.name == "oblique_far":
                size = (32, 24)
                depth = np.full((24, 32), 65.0)
            elif mode == "runway":
                size = (width, height)
                distance = (np.asarray(pos[:2]) - servo_final[:2]) @ fwd
                ground_z = -3.0 if distance < 2.0 else -5.5
                depth = (ground_z - pos[2]) * depth_factor
                if distance > 6.0 and runway_stop == "color":
                    color = (30, 145, 40)
                if distance > 6.0 and runway_stop == "depth":
                    depth = np.zeros_like(depth)
            else:
                size = (width, height)
                lateral = (np.asarray(pos[:2]) - servo_final[:2]) @ right
                if abs(lateral) > 4.1:
                    z = np.full(width, 36.0)
                else:
                    # A 2 m breach on a locally slanted facade projects into successive frames.
                    local_s = lateral + (u - 0.5) * 44.0
                    z = 22.0 + 1.2 * (u - 0.5) + 1.8 * ((local_s >= -1.0) & (local_s <= 1.0))
                    if eave_drift and math.isclose(abs(lateral), 2.0):
                        z += 3.0
                depth = z * np.broadcast_to(np.sqrt(1.0 + (2.0 * (u - 0.5)) ** 2), (height, width))
            Image.new("RGB", size, color).save(path)
            cam_rot = camera_rot_from_yaw_pitch(yaw, pitch)
            return {
                "jpg_path": str(path), "drone_pos_ned": list(pos), "cam_pos_ned": list(pos),
                "cam_rot_wxyz": _rot_to_quat_wxyz(cam_rot), "depth_arr": depth,
            }

        drone = Mock(
            robot_info={"collision_info": "collisions"}, takeoff_async=AsyncMock(side_effect=complete),
            move_to_position_async=AsyncMock(side_effect=move), rotate_to_yaw_async=AsyncMock(side_effect=rotate),
            set_camera_pose=Mock(side_effect=set_camera),
            get_ground_truth_kinematics=Mock(side_effect=lambda: {"pose": {"position": dict(zip("xyz", pos))}}),
        )
        client = Mock()
        api = SimpleNamespace(World=type("FakeWorld", (), {"load_scene": Mock()}),
                              Drone=Mock(return_value=drone), ProjectAirSimClient=Mock(return_value=client))
        source = "road_center" if mode == "runway" else "gdino_t025"
        crop = (source, None, None, None, (2, 2, 30, 22))
        assessor = Mock(detect_crop=Mock(return_value=CropDetection(*crop, 1.0)))
        levels = [midrange_level] if far_level is None else [far_level, midrange_level]
        assessor.assess.side_effect = [CropAssessment(*crop, level, "", "", "", 1.0, 2.0) for level in levels]
        grounder = Mock(locate=Mock(return_value=GroundingResult("breach", [300, 300, 700, 700], "", None, 4.0)))
        selector = DamageTemplateSelector(assessor, grounder)
        recorder = Mock(start=Mock(side_effect=lambda: timeline.append(("record_start",))),
                        stop=Mock(side_effect=lambda: timeline.append(("record_stop",)) or {"saved": True}))
        matcher = Mock(device=device)
        initial_mode = "midrange" if far_level is None else "far"
        road_options = {"is_road": True} if mode == "runway" else {}

        async def servo(**kwargs):
            timeline.append(("servo",))
            servo_cfg = kwargs["servo_cfg"]
            self.assertIs(kwargs["matcher"], matcher)
            self.assertIs(kwargs["recorder"], recorder if record_video else None)
            self.assertEqual(servo_cfg["controller"], "cbf_qp")
            self.assertEqual(servo_cfg["cbf_config"], {"enable_depth_cbf": False})
            self.assertEqual(servo_cfg["v_forward_mps"], 2.6)
            self.assertEqual(servo_cfg["stop_dist_m"], 22.0)
            self.assertEqual(servo_cfg["camera_pitch_deg"], -35.0)
            self.assertEqual(servo_cfg["min_alt_m"], 10.0)
            far_path = out_dir / "approach" / "oblique_far.jpg"
            self.assertEqual(kwargs["template_image_path"], far_path)
            if initial_mode == "midrange":
                assessor.detect_crop.assert_called_once_with(far_path, **road_options)
                assessor.assess.assert_not_called()
                grounder.locate.assert_not_called()
            else:
                assessor.detect_crop.assert_not_called()
                assessor.assess.assert_called_once_with(far_path, **road_options)

            ret = {"trace": [{"locked": True}], "stop_reason": "standoff_settled"}
            if collision:
                client.subscribe.call_args.args[1]("collisions", {})
                self.assertEqual(kwargs["collision_flags"], {cfg["drone_id"]: 1})
            elif far_level is None or far_level == "D0":
                self.assertIsNone(servo_cfg["part_tracking"])
                self.assertEqual(kwargs["midrange_reselect_depth_m"], 30.0)
                selected = kwargs["midrange_reselect_cb"]({
                    "rgb": np.zeros((24, 32, 3), dtype=np.uint8), "depth_arr": np.full((24, 32), 30.0),
                })
                mid_path = out_dir / "approach" / "selector_midrange" / "midrange_rgb.jpg"
                self.assertEqual(assessor.assess.call_args, call(mid_path, **road_options))
                ret["midrange_reselect"] = {"selector": selected["selector"], "depth_m": 30.0}
                if midrange_level == "D0":
                    self.assertTrue(selected["stop_servo"])
                    ret["stop_reason"] = selected["stop_reason"]
                    ret["midrange_reselect"]["status"] = selected["midrange_status"]
                else:
                    self.assertEqual(selected["reference_depth_m"], 30.0)
                    self.assertTrue(Path(selected["damage_template"]).is_file())
                    ret["part_tracking"] = {"final_stage": "part"}
                    ret["midrange_reselect"]["status"] = "triggered_switched"
            else:
                self.assertIsNotNone(servo_cfg["part_tracking"])
                self.assertNotIn("midrange_reselect_cb", kwargs)
            pos[:] = servo_final
            return ret

        evaluate = evaluate_line_coverage_and_damage

        def evaluate_after_disconnect(**kwargs):
            client.disconnect.assert_called_once()
            return evaluate(**kwargs)

        if use_approach:
            class OfflineLineSpec(Mapping):
                def __getitem__(self, key):
                    if key != "surface_mode":
                        client.disconnect.assert_called_once()
                    return spec[key]

                def __iter__(self):
                    client.disconnect.assert_called_once()
                    return iter(spec)

                def __len__(self):
                    return len(spec)

            cfg["line_spec"] = OfflineLineSpec()

        def baseline_only(*args):
            self.assertFalse(use_approach, "Autonomous flight called flight_point_ned")
            return flight_point_ned(*args)

        analyze_vlm = line_inspection.analyze_line_frame

        def verify_vlm_timing(**kwargs):
            if use_approach:
                client.disconnect.assert_not_called()
            return analyze_vlm(**kwargs)

        real_load_scene = line_inspection._load_harbor_runtime_scene
        with (
            patch.dict(sys.modules, {"projectairsim": api}),
            patch.object(line_inspection, "configure_client_log"),
            patch.object(line_inspection, "_load_harbor_runtime_scene", wraps=real_load_scene) as load_scene,
            patch.object(line_inspection, "_load_line_matcher", return_value=matcher) as load_matcher,
            patch.object(line_inspection, "_stage_drone_at_start", side_effect=stage),
            patch.object(line_inspection, "_capture_rgbd", side_effect=capture),
            patch.object(line_inspection, "run_dino_visual_servo", side_effect=servo) as run_servo,
            patch.object(line_inspection, "flight_point_ned", side_effect=baseline_only),
            patch.object(line_inspection, "evaluate_line_coverage_and_damage", side_effect=evaluate_after_disconnect),
            patch.object(line_inspection, "analyze_line_frame", side_effect=verify_vlm_timing),
            patch.object(line_inspection, "HarborVideoRecorder", return_value=recorder),
            patch.object(line_inspection.asyncio, "sleep", new_callable=AsyncMock),
        ):
            summary = await line_inspection.run_line_inspection(
                cfg=cfg, address="mock", out_dir=out_dir, vlm_client=None, detector=detector if use_approach else "vlm",
                selector=selector if use_approach else None, initial_assess_mode=initial_mode, dino_device=device,
                record_video=record_video, controller="cbf_qp", cbf_overrides={"enable_depth_cbf": False},
            )
        self.assertEqual(json.loads(json.dumps(summary)), json.loads((out_dir / "summary.json").read_text(encoding="utf-8")))
        self.assertEqual(summary["initial_assess_mode"], initial_mode)
        client.disconnect.assert_called_once()
        should_scan = not use_approach or (midrange_level != "D0" and not collision)
        if not use_approach:
            self.assertEqual([frame["s_target_m"] for frame in summary["frames"]], [0.0, 2.0, 4.0])
            for frame in summary["frames"]:
                expected, _ = flight_point_ned(spec, frame["s_target_m"])
                self.assertEqual(frame["capture"]["drone_pos_ned"], expected)
            self.assertTrue((out_dir / "line_inspection_grid.jpg").is_file())

        if not use_approach:
            load_matcher.assert_not_called()
            run_servo.assert_not_awaited()
            self.assertEqual(load_scene.call_args.kwargs, {"enable_depth_stream": False})
            self.assertEqual(timeline[0], ("stage", start_ned, yaw_deg, spec["camera_pitch_deg"], False))
            self.assertIsNone(summary["approach"])
            return

        load_matcher.assert_called_once_with(device)
        run_servo.assert_awaited_once()
        self.assertEqual(load_scene.call_args.kwargs, {"enable_depth_stream": True, "dino_device": device})
        runtime_scene = json.loads((out_dir / "runtime-scene.json").read_text(encoding="utf-8"))
        front = next(sensor for actor in runtime_scene["actors"] if actor["name"] == cfg["drone_id"]
                     for sensor in actor["robot-config"]["sensors"] if sensor["id"] == cfg["camera_id"])
        self.assertEqual(front["capture-interval"], 0.2 if device == "cpu" else 0.0667)
        self.assertTrue(next(cap for cap in front["capture-settings"] if cap["image-type"] == 2)["streaming-enabled"])
        stage_at = 1 if record_video else 0
        self.assertEqual(timeline[stage_at:stage_at + 3], [
            ("stage", oblique, 45.0, -35.0, True), ("capture", "oblique_far"), ("servo",),
        ])
        if record_video:
            self.assertEqual((timeline[0], timeline[-1]), (("record_start",), ("record_stop",)))
            self.assertEqual(summary["video"], {"saved": True})

        approach = summary["approach"]
        self.assertTrue(Path(approach["servo_trace_path"]).is_file())
        self.assertIn(approach["stop_reason"], (out_dir / "report.md").read_text(encoding="utf-8"))
        if should_scan:
            self.assertTrue(approach["ready"])
            self.assertEqual(approach["stop_reason"], "approach_ready")
            np.testing.assert_allclose(approach["final_pose_ned"], servo_final)
            self.assertEqual(summary["scan_mode"], "autonomous_coordinate_free")
            self.assertIn(summary["scan_stop_reason"], (out_dir / "report.md").read_text(encoding="utf-8"))
            expected_yaw = approach_heading - 90.0 if mode == "runway" else approach_heading
            self.assertEqual(timeline[stage_at + 3], ("rotate", math.radians(expected_yaw)))
            expected_pitch = -90.0 if mode == "runway" else -35.0
            drone.set_camera_pose.assert_called_once_with(cfg["camera_id"], line_inspection._camera_pose(expected_pitch))
            self.assertTrue(all(c.kwargs["yaw"] == math.radians(expected_yaw)
                                for c in drone.move_to_position_async.await_args_list))
            moves = [entry for entry in timeline if entry[0] == "move"]
            if scan_collision:
                self.assertEqual(summary["scan_stop_reason"], "scan_collision")
                self.assertEqual(summary["collisions"], 1)
                self.assertEqual(len(moves), 1)
                drone.cancel_last_task.assert_called_once()
            elif mode == "eave" and eave_drift:
                self.assertEqual(summary["scan_stop_reason"], "max_scan_half_span_reached")
                self.assertEqual(summary["left_span_m"], eave_limit)
                self.assertEqual(summary["right_span_m"], eave_limit)
                actual_moves = np.array([p for _, p, _ in moves])[:, :2] - servo_final[:2]
                np.testing.assert_allclose(actual_moves @ right, [-2, -eave_limit, 2, eave_limit])
                np.testing.assert_allclose(actual_moves @ fwd, [0.0, 1.5, 0.0, 1.5], atol=1e-9)
            elif mode == "eave":
                self.assertEqual(timeline[stage_at + 4], ("capture", "frame_000"))
                expected_offsets = list(range(-8, 9, 2))
                self.assertEqual([frame["s_along_m"] for frame in summary["frames"]], expected_offsets)
                self.assertEqual([frame["s_target_m"] for frame in summary["frames"]], expected_offsets)
                self.assertEqual(summary["scan_stop_reason"], "surface_end_reached")
                self.assertEqual(summary["left_span_m"], 8.0)
                self.assertEqual(summary["right_span_m"], 8.0)
                self.assertAlmostEqual(summary["anchor_depth_m"], 22.0, delta=0.25)
                actual_moves = np.array([p for _, p, _ in moves])
                np.testing.assert_allclose((actual_moves[:, :2] - servo_final[:2]) @ right, [-2, -4, -6, -8, 2, 4, 6, 8])
                np.testing.assert_allclose(actual_moves[4, :2], servo_final[:2] + 2.0 * right)
                self.assertTrue((out_dir / "line_inspection_grid.jpg").is_file())
                self.assertEqual(summary["metrics"]["effective_coverage_ratio"], 1.0)
                self.assertEqual(summary["metrics"]["damage_interval_iou"], 1.0)
                if record_video:
                    overlay_args = [c.args[0] for c in recorder.set_line_overlay.call_args_list]
                    self.assertEqual(sum(arg is not None for arg in overlay_args), len(expected_offsets))
                    self.assertEqual(sum(arg is None for arg in overlay_args), len(expected_offsets))
                    self.assertIsNone(overlay_args[-1])
            else:
                self.assertEqual(timeline[stage_at + 4], ("capture", "nadir_agl"))
                self.assertAlmostEqual(summary["initial_measured_agl_m"], 26.0, delta=0.25)
                self.assertAlmostEqual(summary["measured_agl_m"], 20.0, delta=0.25)
                np.testing.assert_allclose(moves[0][1][:2], servo_final[:2])
                self.assertAlmostEqual(moves[0][1][2], -23.0, delta=0.25)
                self.assertLess(moves[2][1][2], moves[1][1][2] - 1.0)
                distances = [0.0, 2.5, 5.0, 6.0] if runway_stop == "max" else [0, 2.5, 5, 7.5, 10, 12.5]
                frames = summary["frames"]
                self.assertEqual([frame["s_target_m"] for frame in frames], distances)
                for frame in frames:
                    np.testing.assert_allclose(
                        frame["capture"]["drone_pos_ned"][:2], servo_final[:2] + frame["s_target_m"] * fwd,
                    )
                self.assertEqual(summary["scan_stop_reason"], "max_scan_distance_reached" if runway_stop == "max" else "surface_end_reached")
        else:
            reason = "approach_collision" if collision else "no_confirmed_line_damage"
            self.assertFalse(approach["ready"])
            self.assertEqual(approach["stop_reason"], reason)
            self.assertEqual(summary["frames"], [])
            self.assertEqual(summary["num_frames"], 0)
            self.assertEqual(summary["collisions"], int(collision))
            self.assertEqual(summary["metrics"], {
                "line_length_m": spec["s_max_m"], "effective_coverage_ratio": 0.0, "mean_views_per_bin": 0.0,
                "missed_segment_count": 0, "missed_segments_m": [],
                "gt_damage_intervals_m": cfg["evaluation_gt"]["damage_intervals_m"], "predicted_damage_intervals_m": [],
                "damage_start_error_m": None, "damage_end_error_m": None, "damage_interval_iou": 0.0 if collision else 1.0,
                "skipped_scan_reason": reason,
            })
            if not collision:
                self.assertEqual(approach["servo_stop_reason"], "midrange_intact_d0")
            self.assertFalse((out_dir / "line_inspection_grid.jpg").exists())
            drone.move_to_position_async.assert_not_awaited()

    async def test_midrange_damaged_eave_sweeps_both_sides_and_scores_offline(self):
        await self._run_mission(record_video=True)

    async def test_eave_limits_standoff_correction_and_ends_at_half_span(self):
        await self._run_mission(eave_limit=3.0, eave_drift=True)

    async def test_runway_adjusts_nadir_altitude_and_stops_after_visual_exit(self):
        await self._run_mission(mode="runway", device="cuda", detector="hybrid")

    async def test_runway_stops_after_consecutive_invalid_depth(self):
        await self._run_mission(mode="runway", runway_stop="depth")

    async def test_runway_stops_at_odometry_limit(self):
        await self._run_mission(mode="runway", runway_stop="max", detector="vlm")

    async def test_scan_collision_stops_before_another_capture_or_move(self):
        await self._run_mission(scan_collision=True)

    async def test_midrange_intact_skips_scan_and_writes_reports(self):
        await self._run_mission(midrange_level="D0")

    async def test_far_intact_can_reselect_damage_at_midrange(self):
        await self._run_mission(far_level="D0")

    async def test_far_confirmed_damage_hands_off_without_reselection(self):
        await self._run_mission(far_level="D2")

    async def test_approach_collision_skips_scan_even_with_accepted_servo_stop(self):
        await self._run_mission(collision=True)

    async def test_no_approach_stages_directly_at_baseline(self):
        await self._run_mission(use_approach=False)

    async def test_replay_ignores_configured_approach(self):
        cfg = json.loads(DEFAULT_LINE_CONFIG.read_text(encoding="utf-8"))
        cfg["approach"] = {"start_ned": [0.0, 0.0, -65.0]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text(json.dumps({"frames": [], "flight_duration_s": 2.0, "collisions": 1}))
            with patch.object(line_inspection, "_load_line_matcher") as matcher:
                summary = await line_inspection.run_line_inspection(
                    cfg=cfg, address="mock", out_dir=root / "replay", vlm_client=None, replay_from=root,
                )
            matcher.assert_not_called()
        self.assertIsNone(summary["approach"])
        self.assertEqual(summary["initial_assess_mode"], "far")
        self.assertEqual(summary["flight_duration_s"], 2.0)
        self.assertEqual(summary["collisions"], 1)
        self.assertNotIn("skipped_scan_reason", summary["metrics"])


    async def test_autonomous_replay_uses_local_detector_and_preserves_odometry(self):
        cfg = json.loads(DEFAULT_LINE_CONFIG.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            u = (np.arange(160) + 0.5) / 160
            z = 22.0 + 2.0 * ((u > 0.4) & (u < 0.6))
            depth = np.tile(z * np.sqrt(1 + (2 * (u - 0.5)) ** 2), (90, 1))
            np.savez_compressed(root / "depth.npz", depth_m=depth)
            Image.new("RGB", (160, 90), "grey").save(root / "rgb.jpg")
            cam, yaw = flight_point_ned(cfg["line_spec"], 16.0)
            rot = camera_rot_from_yaw_pitch(math.radians(yaw), cfg["line_spec"]["camera_pitch_deg"])
            previous = {
                "scan_mode": "autonomous_coordinate_free", "scan_stop_reason": "surface_end_reached",
                "frames": [{
                    "frame_index": 2, "s_target_m": -2.0, "s_along_m": -2.0, "t_s": 6,
                    "capture": {
                        "jpg_path": str(root / "rgb.jpg"), "npz_path": str(root / "depth.npz"),
                        "cam_pos_ned": cam, "cam_rot_wxyz": _rot_to_quat_wxyz(rot),
                    },
                }],
            }
            (root / "summary.json").write_text(json.dumps(previous), encoding="utf-8")
            with patch.object(line_inspection, "analyze_line_frame_rgbd", side_effect=AssertionError("legacy detector")):
                report = await line_inspection.run_line_inspection(
                    cfg=cfg, address="mock", out_dir=root / "replay", vlm_client=None, replay_from=root,
                )
            frame, = report["frames"]
            self.assertEqual(frame["s_along_m"], -2.0)
            self.assertTrue(frame["vlm_result"]["has_roof_damage"])
            np.testing.assert_allclose(frame["vlm_result"]["damage_u_spans"], [[0.4, 0.6]], atol=0.01)
            self.assertEqual(report["scan_stop_reason"], "surface_end_reached")


class LineMask3DCutoutTests(unittest.TestCase):
    def test_building_breach_mask_3d_cuts_out_roof_opening_and_excludes_ground(self):
        # Oblique camera at alt=18 m looking down -35 deg along +X.
        h, w = 180, 320
        cam_pos = np.array([0.0, 0.0, -18.0], dtype=float)
        cam_rot = camera_rot_from_yaw_pitch(0.0, -35.0)
        focal = 0.5 / math.tan(math.radians(90.0) / 2.0)
        aspect = w / h
        u = (np.arange(w) + 0.5) / w
        v = (np.arange(h) + 0.5) / h
        ru, rv = np.meshgrid((u - 0.5) / focal, (v - 0.5) / (focal * aspect))
        rn = np.sqrt(1.0 + ru * ru + rv * rv)
        rays_cam = np.stack((np.ones_like(rn), ru, rv), axis=-1) / rn[..., None]
        rays_ned = rays_cam @ cam_rot.T

        # Construct height field: grass (alt=0) everywhere; building upper shell (alt=8m) in rows 55..135, cols 80..240;
        # interior breach floor (alt=0.5m) in rows 75..115, cols 125..195; exterior lower front wall (alt=2m) in rows 135..150.
        alt_ue = np.zeros((h, w), dtype=np.float32)
        alt_ue[55:135, 80:240] = 8.0
        alt_ue[75:115, 125:195] = 0.5
        alt_ue[135:150, 80:240] = 2.0
        z_target = -alt_ue
        t = (z_target - cam_pos[2]) / np.maximum(rays_ned[..., 2], 0.05)
        depth = t.astype(np.float32)

        mask = line_inspection._building_breach_mask_3d(depth, cam_pos, cam_rot)
        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertTrue(mask[95, 160])   # interior roof breach cutout
        self.assertFalse(mask[65, 100])  # intact roof
        self.assertFalse(mask[20, 40])   # background grass
        self.assertFalse(mask[142, 160]) # exterior lower front wall

    def test_runway_crater_mask_3d_cuts_out_crater_and_border_clipped_bowl(self):
        h, w = 180, 320
        cam_pos = np.array([0.0, 0.0, -20.0], dtype=float)
        cam_rot = camera_rot_from_yaw_pitch(0.0, -90.0)
        focal = 0.5 / math.tan(math.radians(90.0) / 2.0)
        aspect = w / h
        u = (np.arange(w) + 0.5) / w
        v = (np.arange(h) + 0.5) / h
        ru, rv = np.meshgrid((u - 0.5) / focal, (v - 0.5) / (focal * aspect))
        rn = np.sqrt(1.0 + ru * ru + rv * rv)
        rays_cam = np.stack((np.ones_like(rn), ru, rv), axis=-1) / rn[..., None]
        rays_ned = rays_cam @ cam_rot.T

        # Flat tarmac at z_ned = 0.0; crater #1 solid raised mound at center-right;
        # crater #2 left-border-clipped C-shaped raised rim around a flat center bowl.
        z_ned = np.zeros((h, w), dtype=np.float32)
        yy, xx = np.ogrid[:h, :w]
        c1 = (yy - 90) ** 2 + (xx - 220) ** 2 <= 22 ** 2
        z_ned[c1] = -0.30
        c2_outer = (yy - 90) ** 2 + (xx - 5) ** 2 <= 32 ** 2
        c2_inner = (yy - 90) ** 2 + (xx - 5) ** 2 <= 18 ** 2
        z_ned[c2_outer & ~c2_inner] = -0.32
        depth = ((z_ned - cam_pos[2]) / np.maximum(rays_ned[..., 2], 0.05)).astype(np.float32)

        mask = line_inspection._runway_crater_mask_3d(depth, cam_pos, cam_rot)
        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertTrue(mask[90, 220])   # solid crater #1
        self.assertTrue(mask[90, 10])    # border-clipped crater #2 filled bowl!
        self.assertFalse(mask[20, 150])  # flat intact tarmac
        self.assertFalse(mask[160, 150]) # flat intact tarmac

    def test_runway_crater_mask_3d_is_invariant_to_large_camera_tilt(self):
        h, w = 180, 320
        focal = 0.5 / math.tan(math.radians(90.0) / 2.0)
        aspect = w / h
        u = (np.arange(w) + 0.5) / w
        v = (np.arange(h) + 0.5) / h
        ru, rv = np.meshgrid((u - 0.5) / focal, (v - 0.5) / (focal * aspect))
        rn = np.sqrt(1.0 + ru * ru + rv * rv)
        rays_cam = np.stack((np.ones_like(rn), ru, rv), axis=-1) / rn[..., None]
        n_true = np.array([math.cos(math.radians(18.0)), math.sin(math.radians(15.0)), math.sin(math.radians(10.0))])
        n_true /= np.linalg.norm(n_true)
        depth = (20.0 / (rays_cam @ n_true)).astype(np.float32)
        yy, xx = np.ogrid[:h, :w]
        depth[(yy - 90) ** 2 + (xx - 160) ** 2 <= 25 ** 2] -= 0.30

        mask = line_inspection._runway_crater_mask_3d(depth)
        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertTrue(mask[90, 160])   # crater center under 15-deg pitch + 10-deg roll
        self.assertFalse(mask[90, 20])   # tilted left tarmac must stay clean
        self.assertFalse(mask[90, 300])  # tilted right tarmac must stay clean

    def test_recorder_matches_line_mask_by_front_timestamp(self):
        from harbor.recorder import HarborVideoRecorder

        with TemporaryDirectory() as directory:
            rec = HarborVideoRecorder(Path(directory) / "sync.mp4", encode_h264=False)
            try:
                blank = np.full((360, 640, 3), 120, dtype=np.uint8)
                rec.ingest_frame_bgr("front", blank, timestamp=1_000_000_000)
                mask_left = np.zeros((180, 320), dtype=bool)
                mask_left[60:120, 20:80] = True
                mask_right = np.zeros((180, 320), dtype=bool)
                mask_right[60:120, 240:300] = True
                rec.set_line_overlay({"has_roof_damage": True, "damage_mask": mask_left, "time_stamp": 1_000_000_000})
                rec.set_line_overlay({"has_roof_damage": True, "damage_mask": mask_right, "time_stamp": 1_066_000_000})
                frame = rec._compose_frame()
                right_tile = frame[40:, 640:]
                # Left patch should be red-tinted (matching ts=1_000_000_000), right patch untouched gray (120)
                self.assertGreater(int(right_tile[180, 100, 2]), int(right_tile[180, 100, 1]) + 35)
                self.assertEqual(int(right_tile[180, 540, 2]), 120)
            finally:
                rec.stop()




if __name__ == "__main__":
    unittest.main()
