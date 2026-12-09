"""Offline unit tests for Coastal Harbor Task 1 geometry scoring, orbit planning, and metrics."""

from __future__ import annotations

from contextlib import ExitStack

import asyncio
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor import part_recheck
from harbor.damage_template_selector import CropAssessment, CropDetection, GroundingResult, LoraAssessment
from harbor.part_recheck import (
    DEFAULT_CONFIG,
    HarborPartVLM,
    _needs_sim_reset,
    _verify_frozen_start,
    camera_rot_from_yaw_pitch,
    estimate_target_center_from_depth,
    evaluate_capture_geometry,
    plan_orbit_waypoints,
    prepare_round1_template,
    score_verdict_correct,
    summarize_trials,
)
from harbor.recorder import HarborVideoRecorder
from perception.inspection_template import register_reference_rois
from coordination.vlm import VLMImage


class HarborPartRecheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        self.scoring = self.cfg["scoring"]
        self.fish_gt = next(t["evaluation_gt"] for t in self.cfg["targets"] if t["target_id"] == "Building_071")

    def test_locked_round1_keeps_shared_pixels_and_records_live_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            img = np.random.default_rng(62).integers(0, 255, (120, 200, 3), dtype=np.uint8)
            locked_path, live_path = root / "locked.png", root / "live.png"
            cv2.imwrite(str(locked_path), img)
            cv2.imwrite(str(live_path), np.roll(img, (5, -3), axis=(0, 1)))
            locked = {"jpg_path": str(locked_path), "cam_pos_ned": [1, 2, -10], "cam_rot_matrix": np.eye(3)}
            live = {**locked, "jpg_path": str(live_path), "cam_pos_ned": [1.05, 2, -10]}
            reference = {"image": str(locked_path), "kind": "damage_part", "view": "locked_round1",
                         "part_roi": [.45, .45, .55, .55], "whole_roi": [.3, .3, .7, .7]}
            with patch("harbor.part_recheck.register_reference_rois", side_effect=AssertionError):
                path, servo_input, info = prepare_round1_template(locked, root / "out", [.3, .3, .7, .7], reference)
            self.assertEqual(path, locked_path)
            self.assertEqual(info["source"], "live_locked_round1")
            self.assertEqual(servo_input["part_tracking"]["part_roi"], reference["part_roi"])
            alignment = _verify_frozen_start(locked, live, reference["whole_roi"])
            self.assertTrue(alignment["passed"])
            self.assertEqual(json.loads(json.dumps(alignment))["whole_roi_shift_px"], [-3, 5])
            self.assertFalse(_verify_frozen_start(locked, {**live, "cam_pos_ned": [2, 2, -10]},
                                                  reference["whole_roi"])["passed"])

    def test_writes_live_registered_damage_crop_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = np.zeros((120, 200, 3), dtype=np.uint8)
            image[24:48, 100:140] = (10, 130, 220)
            reference_image, live_image = root / "reference.jpg", root / "round1_far.jpg"
            cv2.imwrite(str(reference_image), image)
            cv2.imwrite(str(live_image), image)
            ref = {"image": str(reference_image), "kind": "damage_part", "view": "round1_far",
                   "part_roi": [.5, .2, .7, .4], "whole_roi": [.2, .1, .9, .9]}
            path, servo_input, info = prepare_round1_template(
                {"jpg_path": str(live_image)}, root / "output", [.3, .3, .6, .6], ref)
            self.assertEqual(path, live_image)
            self.assertEqual(info["source"], "live_registered_reference")
            self.assertEqual(servo_input["part_tracking"]["part_roi"], ref["part_roi"])
            self.assertEqual(servo_input["template_roi"], ref["whole_roi"])
            crop = cv2.imread(info["damage_template"])
            self.assertEqual(crop.shape, (24, 40, 3))
            self.assertGreater(float(crop[..., 2].mean()), 205)
            self.assertEqual(cv2.imread(info["round1_roi_overlay"]).shape, image.shape)
            self.assertEqual(json.loads((root / "output/template_metadata.json").read_text()), info)

    def test_failed_reference_registration_retains_historical_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference_image, live_image = root / "reference.jpg", root / "round1_far.jpg"
            cv2.imwrite(str(reference_image), np.zeros((100, 160, 3), dtype=np.uint8))
            cv2.imwrite(str(live_image), np.ones((100, 160, 3), dtype=np.uint8) * 140)
            reference = {"image": str(reference_image), "kind": "damage_part", "view": "frozen_r1",
                         "part_roi": [.4, .4, .6, .6], "whole_roi": [.3, .3, .7, .7]}
            with patch("harbor.part_recheck.register_reference_rois", return_value=None):
                path, _, info = prepare_round1_template({"jpg_path": str(live_image)}, root / "output",
                                                        [.3, .3, .6, .6], reference)
            self.assertEqual(path, reference_image)
            self.assertEqual(info["source"], "historical_reference_registration_failed")
            self.assertEqual(info["live_image"], str(live_image))
            self.assertTrue(Path(info["reference_roi_overlay"]).is_file())
            self.assertTrue(Path(info["round1_roi_overlay"]).is_file())

    def test_registration_transfers_rois_after_camera_framing_shift(self) -> None:
        rand = np.random.default_rng(27)
        image = rand.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (7, 7), 1.5)
        offset = np.array([20, -14])
        transform = np.c_[np.eye(2), offset]
        shifted = cv2.warpAffine(image, transform, image.shape[1::-1])
        part_roi, whole_roi = [.45, .45, .55, .55], [.24, .22, .78, .75]
        part, whole, diag = register_reference_rois(image, shifted, part_roi, whole_roi)
        delta = np.tile(offset / image.shape[1::-1], 2)
        np.testing.assert_allclose(part, np.array(part_roi) + delta, atol=0.002)
        np.testing.assert_allclose(whole, np.array(whole_roi) + delta, atol=0.002)
        self.assertGreaterEqual(diag["inliers"], 8)

    def test_unavailable_damage_geometry_does_not_report_a_part_hit(self) -> None:
        geometry = evaluate_capture_geometry(
            cam_pos_ned=[0, 0, 0], cam_rot=np.eye(3), depth_arr=np.full((20, 20), 8.0),
            evaluation_gt={"part_scoring_available": False, "part_center_ue_m": None},
            scoring_cfg=self.scoring,
        )
        self.assertFalse(geometry["part_visible"])
        self.assertFalse(geometry["part_scoring_available"])
        self.assertIsNone(geometry["dist_to_part_m"])
        self.assertEqual(geometry["center_depth_m"], 8.0)

    def test_sim_reset_checks_camera_and_expected_positions(self) -> None:
        expected = [0.0, 0.0, -12.0]
        cap = {
            "cam_pos_ned": [0.0, 0.0, -11.7],
            "drone_pos_ned": expected,
            "capture_quality": {"metrics": {}},
        }
        self.assertFalse(_needs_sim_reset(cap, expected))
        cap["drone_pos_ned"] = [416.0, 0.0, -11.7]
        self.assertTrue(_needs_sim_reset(cap, expected))
        cap["cam_pos_ned"] = [416.0, 0.0, -11.7]
        self.assertTrue(_needs_sim_reset(cap, expected))

    def test_sim_reset_checks_near_obstacle(self) -> None:
        expected = [0.0, 0.0, -12.0]
        cap = {
            "cam_pos_ned": [0.0, 0.0, -11.7],
            "drone_pos_ned": expected,
            "capture_quality": {"metrics": {"min_depth_m": 0.19}},
        }
        self.assertTrue(_needs_sim_reset(cap, expected))

    def test_front_close_view_is_visible_and_clear(self) -> None:
        # Place camera 8 m in front of Building_071 awning normal, elevated 3 m, pitched -20 deg
        part_ue = np.array(self.fish_gt["part_center_ue_m"])
        n_ue = np.array(self.fish_gt["part_normal_ue"])
        cam_ue = part_ue + n_ue * 8.0 + np.array([0.0, 0.0, 3.0])
        cam_ned = np.array([cam_ue[0], cam_ue[1], -cam_ue[2]])
        yaw = math.atan2(part_ue[1] - cam_ue[1], part_ue[0] - cam_ue[0])
        cam_rot = camera_rot_from_yaw_pitch(yaw, -20.0)
        depth = np.full((360, 640), 8.5, dtype=np.float32)

        res = evaluate_capture_geometry(
            cam_pos_ned=cam_ned,
            cam_rot=cam_rot,
            depth_arr=depth,
            evaluation_gt=self.fish_gt,
            scoring_cfg=self.scoring,
        )
        self.assertTrue(res["in_frame"])
        self.assertTrue(res["front_facing"])
        self.assertFalse(res["depth_occluded"])
        self.assertTrue(res["part_visible"])
        self.assertTrue(res["part_clear"])
        self.assertLess(res["view_angle_deg"], 30.0)

    def test_backside_view_is_rejected_even_if_close(self) -> None:
        part_ue = np.array(self.fish_gt["part_center_ue_m"])
        n_ue = np.array(self.fish_gt["part_normal_ue"])
        cam_ue = part_ue - n_ue * 10.0 + np.array([0.0, 0.0, 3.0])
        cam_ned = np.array([cam_ue[0], cam_ue[1], -cam_ue[2]])
        yaw = math.atan2(part_ue[1] - cam_ue[1], part_ue[0] - cam_ue[0])
        cam_rot = camera_rot_from_yaw_pitch(yaw, -18.0)
        depth = np.full((360, 640), 6.0, dtype=np.float32)  # Back wall occludes front awning

        res = evaluate_capture_geometry(
            cam_pos_ned=cam_ned,
            cam_rot=cam_rot,
            depth_arr=depth,
            evaluation_gt=self.fish_gt,
            scoring_cfg=self.scoring,
        )
        self.assertFalse(res["front_facing"])
        self.assertTrue(res["depth_occluded"])
        self.assertFalse(res["part_visible"])
        self.assertFalse(res["part_clear"])

    def test_far_front_view_is_visible_but_not_clear(self) -> None:
        part_ue = np.array(self.fish_gt["part_center_ue_m"])
        n_ue = np.array(self.fish_gt["part_normal_ue"])
        cam_ue = part_ue + n_ue * 24.0 + np.array([0.0, 0.0, 14.0])
        cam_ned = np.array([cam_ue[0], cam_ue[1], -cam_ue[2]])
        yaw = math.atan2(part_ue[1] - cam_ue[1], part_ue[0] - cam_ue[0])
        cam_rot = camera_rot_from_yaw_pitch(yaw, -30.0)
        depth = np.full((360, 640), 27.8, dtype=np.float32)

        res = evaluate_capture_geometry(
            cam_pos_ned=cam_ned,
            cam_rot=cam_rot,
            depth_arr=depth,
            evaluation_gt=self.fish_gt,
            scoring_cfg=self.scoring,
        )
        self.assertTrue(res["part_visible"])
        self.assertFalse(res["part_clear"])

    def _high_oblique_surface(self, *, wing=False, occlusion_m=0.0, depth_available=True):
        pitch = math.radians(35)
        eye = np.array([-8 * math.cos(pitch), 0.0, -8 * math.sin(pitch)])
        rotation = camera_rot_from_yaw_pitch(0.0, -35.0)
        x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1.1, 1.1, 23))
        slope = 0.5 if wing else 0.0
        samples = np.c_[x.ravel(), y.ravel(), slope * np.abs(y.ravel())]
        gt = {
            "part_center_ue_m": [0, 0, 0],
            "part_normal_ue": [1, 0, .55] if wing else [0, 1, .25],
            "part_radius_m": 1.0,
            "part_surface_samples_ue_m": {"added" if wing else "removed": samples.tolist()},
        }
        v, u = np.mgrid[:360, :640]
        rays = np.stack([np.ones_like(u), (u + .5 - 320) / 320, (v + .5 - 180) / 320], axis=-1)
        rays = (rays / np.linalg.norm(rays, axis=-1, keepdims=True)) @ rotation.T
        # Intersect the folded present skin, or a horizontal floor below the removed roof.
        floor_z = 0.0 if wing else 0.7
        depth = np.full(u.shape, np.inf)
        divisor = rays[..., 2] + slope * np.abs(rays[..., 1])
        np.divide(floor_z - eye[2], divisor, out=depth, where=divisor > 0)
        return evaluate_capture_geometry(
            cam_pos_ned=eye, cam_rot=rotation,
            depth_arr=depth - occlusion_m if depth_available else None,
            evaluation_gt=gt, scoring_cfg=self.scoring,
        )

    def test_high_oblique_roof_opening_has_depth_support(self):
        result = self._high_oblique_surface()
        self.assertGreater(result["view_angle_deg"], 75)
        self.assertFalse(result["legacy_part_visible"])
        self.assertFalse(result["legacy_part_clear"])
        self.assertTrue(result["part_visible"])
        self.assertTrue(result["part_clear"])

    def test_high_oblique_folded_wing_has_depth_support(self):
        result = self._high_oblique_surface(wing=True)
        self.assertGreater(result["view_angle_deg"], 110)
        self.assertFalse(result["legacy_part_clear"])
        self.assertTrue(result["part_clear"])
        self.assertGreater(result["damage_surface_support"]["supported_depth_pixels"], 12)

    def test_surface_support_rejects_backside_foreground_and_missing_depth(self):
        blocked = self._high_oblique_surface(wing=True, occlusion_m=1.8)
        self.assertFalse(blocked["depth_occluded"])  # The old center tolerance misses the blocker.
        self.assertFalse(blocked["legacy_part_clear"])
        self.assertFalse(blocked["part_visible"])
        self.assertEqual(blocked["damage_surface_support"]["supported_depth_pixels"], 0)
        missing = self._high_oblique_surface(wing=True, depth_available=False)
        self.assertFalse(missing["part_clear"])

    def test_depth_only_orbit_planner_reaches_opposite_side(self) -> None:
        drone_pos = np.array([0.0, 0.0, -14.0])
        yaw = 0.0  # Facing +N
        # Slant depth 23.09 m at -30 deg -> horizontal distance ~20.0 m
        depth = np.full((360, 640), 23.094, dtype=np.float32)
        center_ne, radius = estimate_target_center_from_depth(
            drone_pos_ned=drone_pos,
            drone_yaw_rad=yaw,
            camera_pitch_deg=-30.0,
            depth_arr=depth,
        )
        self.assertAlmostEqual(float(center_ne[0]), 20.0, places=1)
        self.assertAlmostEqual(float(center_ne[1]), 0.0, places=1)
        self.assertAlmostEqual(radius, 20.0, places=1)

        wps = plan_orbit_waypoints(
            drone_pos_ned=drone_pos,
            center_ne=center_ne,
            radius_m=radius,
            delta_angle_deg=180.0,
            orbit_alt_m=15.0,
            final_alt_m=14.0,
            num_arc_steps=3,
        )
        end_pos = wps[-1]["position_ned"]
        self.assertAlmostEqual(end_pos[0], 40.0, places=1)
        self.assertAlmostEqual(end_pos[1], 0.0, places=1)
        self.assertAlmostEqual(abs(wps[-1]["yaw_rad"]), math.pi, places=2)

    def test_summary_splits_direct_and_occluded(self) -> None:
        trials = [
            {
                "target_id": "Vessel_037",
                "damage_gt": "damaged",
                "view_regime": "direct",
                "condition": "custom",
                "best_part_clear": False,
                "best_part_visible": True,
                "verdict": "still_uncertain",
                "verdict_correct": False,
                "final_depth_m": None,
                "best_dist_to_part_m": 25.0,
                "flight_time_s": 0.0,
                "num_captures": 1,
                "collisions": 0,
            },
            {
                "target_id": "Vessel_037",
                "damage_gt": "damaged",
                "view_regime": "occluded",
                "condition": "inspect",
                "best_part_clear": True,
                "best_part_visible": True,
                "verdict": "confirmed",
                "verdict_correct": True,
                "final_depth_m": 5.8,
                "best_dist_to_part_m": 6.2,
                "flight_time_s": 28.5,
                "num_captures": 3,
                "collisions": 0,
            },
        ]
        self.assertTrue(score_verdict_correct("confirmed", "damaged"))
        self.assertTrue(score_verdict_correct("ruled_out", "intact"))
        self.assertFalse(score_verdict_correct("still_uncertain", "intact"))
        s = summarize_trials(trials, target_stop_dist_m=6.0)
        self.assertEqual(list(s["all"]), ["inspect", "custom"])
        self.assertEqual(s["direct"]["custom"]["part_clear_count"], 0)
        self.assertEqual(s["occluded"]["inspect"]["part_clear_count"], 1)
        self.assertAlmostEqual(s["occluded"]["inspect"]["mean_stop_dist_err_m"], 0.2, places=2)

    def test_midrange_reselect_arms_for_suspect_tiny_eccentric_grounded_roi(self) -> None:
        from harbor.part_recheck import _midrange_reselect_options

        selector = Mock()
        # Normal centered grounded ROI does NOT arm midrange reselection.
        normal_meta = {
            "whole_roi": [0.40, 0.40, 0.60, 0.60],
            "part_roi": [0.46, 0.46, 0.54, 0.54],
            "selector": {"selection_status": "grounded"},
        }
        self.assertEqual(_midrange_reselect_options(selector, normal_meta, Path("unused"), "OBJ-1", 30.0), {})

        # Tiny eccentric Vessel_037-like ROI DOES arm midrange reselection.
        tiny_meta = {
            "whole_roi": [0.449, 0.398, 0.567, 0.606],
            "part_roi": [0.541, 0.510, 0.547, 0.530],
            "selector": {"selection_status": "grounded"},
        }
        opts = _midrange_reselect_options(selector, tiny_meta, Path("unused"), "Vessel_037", 30.0)
        self.assertIn("midrange_reselect_cb", opts)
        self.assertEqual(opts["midrange_reselect_depth_m"], 30.0)

    def test_airport_final_prompt_specifies_ruled_out_for_intact(self) -> None:
        from harbor.part_recheck import AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT

        self.assertIn("ruled_out", AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT)
        self.assertIn("intact", AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT)
        self.assertIn("confirmed", AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT)

    def test_standalone_vlm_none_skips_remote_server(self) -> None:
        vlm = HarborPartVLM(backend="none")
        dummy = VLMImage(image_id="IMG-1", view_type="test", image_path=Path("/tmp/nonexistent.jpg"))
        r1 = vlm.plan_viewpoint(
            neutral_id="OBJ-1", target_class_hint="商铺", focus_part_request="雨棚", image=dummy
        )
        self.assertEqual(r1.result["recommended_maneuver"], "direct_approach")
        r2 = vlm.assess_damage(
            neutral_id="OBJ-1",
            target_class_hint="商铺",
            focus_part_request="雨棚",
            images=[dummy],
            condition_label="standalone",
        )
        self.assertEqual(r2.result["verdict"], "skipped_standalone")

    def test_lora_wires_assessments_and_input_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            far, mid, close, crop = [Path(tmp) / name for name in ("r1.jpg", "m3.jpg", "r2.jpg", "whole_crop.jpg")]
            crop.touch()
            images = [VLMImage(path.stem, "view", path) for path in (far, mid, close)]
            modes = {"both": [far, mid, close], "both_crop": [crop, close], "close_only": [close]}
            grades = {
                "D0": ("ruled_out", "intact", True),
                "D1": ("confirmed", "minor", True),
                "D2": ("confirmed", "severe", True),
                None: ("still_uncertain", "uncertain", False),
            }
            for mode, expected in modes.items():
                for level, fields in grades.items():
                    with self.subTest(mode=mode, level=level):
                        worker = Mock(assess_images=Mock(return_value=LoraAssessment(level, "等级", "依据", "原文", 9.5)))
                        vlm = HarborPartVLM(backend="lora", lora_worker=worker, input_mode=mode)
                        response = vlm.assess_damage(
                            neutral_id="OBJ-1", target_class_hint="船", focus_part_request="船舷",
                            images=images, condition_label="inspect", round1_crop=crop,
                        )
                        result = response.result
                        self.assertEqual(tuple(result[key] for key in ("verdict", "damage_severity", "part_clearly_visible")), fields)
                        self.assertEqual(result["damaged_parts"], [])
                        self.assertEqual(result["lora_level"], level)
                        self.assertEqual(result["lora_damage_level_zh"], "等级")
                        self.assertEqual(result["lora_basis"], "依据")
                        self.assertEqual(result["lora_raw_output"], "原文")
                        self.assertEqual(result["input_mode"], mode)
                        self.assertEqual((response.raw_response, response.latency_ms), ("原文", 9.5))
                        worker.assess_images.assert_called_once_with(expected)
                        vlm.close()
                        worker.close.assert_not_called()

    def test_lora_crop_fallback_and_single_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            far = VLMImage("R1", "far", Path(tmp) / "r1.jpg")
            close = VLMImage("R2", "close", Path(tmp) / "r2.jpg")
            crop = Path(tmp) / "whole_crop.jpg"
            worker = Mock(assess_images=Mock(return_value=LoraAssessment("D0", "完好", "依据", "原文", 1.0)))
            for mode, views, expected in (
                ("both_crop", [far, close], [far.image_path, close.image_path]),
                ("both_crop", [far], [far.image_path]),
                ("close_only", [far], [far.image_path]),
            ):
                vlm = HarborPartVLM(backend="lora", lora_worker=worker, input_mode=mode)
                vlm.assess_damage(neutral_id="OBJ-1", target_class_hint="船", focus_part_request="船舷",
                                  images=views, condition_label="test", round1_crop=crop)
                worker.assess_images.assert_called_with(expected)
            crop.touch()
            vlm = HarborPartVLM(backend="lora", lora_worker=worker, input_mode="both_crop")
            vlm.assess_damage(neutral_id="OBJ-1", target_class_hint="船", focus_part_request="船舷",
                              images=[far], condition_label="inspect", round1_crop=crop)
            worker.assess_images.assert_called_with([crop])

    def test_benchmark_reuses_selector_worker_or_owns_preset_worker(self) -> None:
        target = self.cfg["targets"][0]
        target["evaluation_gt"].update(damage_gt="damaged", severity_gt="D1")
        self.cfg["targets"] = [target]

        def capture(_drone, _camera, stem):
            path = stem.with_suffix(".jpg")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24)).save(path)
            return {"jpg_path": str(path), "cam_pos_ned": [0, 0, -20],
                    "cam_rot_matrix": np.eye(3), "depth_arr": np.full((24, 32), 15)}

        geometry = {"part_visible": True, "part_clear": False, "dist_to_part_m": 15,
                    "legacy_part_visible": True, "legacy_part_clear": False,
                    "view_angle_deg": 0, "depth_occluded": False}
        for source in ("lora_27b", "preset"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                args = part_recheck.parse_args([
                    "--mode", "run", "--out", tmp, "--vlm", "lora", "--roi-source", source,
                    "--vlm-input-mode", "both_crop", "--ssh-host", "standalone", "--ssh-key", "standalone-key",
                    "--selector-ssh-host", "shared", "--selector-ssh-key", "shared-key",
                ])
                vlm = HarborPartVLM(backend=args.vlm, input_mode=args.vlm_input_mode,
                                    ssh_host=args.ssh_host, ssh_key=args.ssh_key)
                events = Mock()
                worker = Mock(
                    assess=Mock(return_value=CropAssessment("test", None, None, None, (0, 0, 32, 24),
                                                          "D0", "完好", "依据", "首轮原文", 2, 1)),
                    assess_images=Mock(return_value=LoraAssessment("D1", "轻损", "裂纹", "复评原文", 3)),
                    close=events.worker_close,
                )
                client = Mock(disconnect=events.disconnect)
                api = SimpleNamespace(World=type("FakeWorld", (), {"load_scene": Mock()}),
                                      Drone=Mock(return_value=Mock(robot_info={})), ProjectAirSimClient=Mock(return_value=client))
                events.attach_mock(Mock(wraps=vlm.close), "vlm_close")
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(sys.modules, {"projectairsim": api}))
                    stack.enter_context(patch.object(vlm, "close", events.vlm_close))
                    stack.enter_context(patch.object(part_recheck, "configure_client_log"))
                    stack.enter_context(patch.object(part_recheck, "_load_runtime_scene", return_value={}))
                    stack.enter_context(patch.object(part_recheck, "SharedDinoMatcher", return_value=Mock(device="cpu")))
                    stack.enter_context(patch.object(part_recheck, "NativeWindDriver", return_value=Mock(stop=AsyncMock(), samples=[])))
                    stack.enter_context(patch.object(part_recheck, "_await_task", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "_stage_drone_at_start", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "_needs_sim_reset", return_value=False))
                    stack.enter_context(patch.object(part_recheck, "_capture_rgbd", side_effect=capture))
                    stack.enter_context(patch.object(part_recheck, "evaluate_capture_geometry", return_value=geometry))
                    stack.enter_context(patch.object(part_recheck, "_part_capture_record", return_value={}))
                    create = stack.enter_context(patch.object(part_recheck, "RemoteGDINOLoraWorker", return_value=worker))
                    stack.enter_context(patch.object(part_recheck, "OllamaReferringGrounder"))
                    stack.enter_context(patch.object(part_recheck, "prepare_round1_template", return_value=(None, {}, {"source": "preset"})))
                    stack.enter_context(patch.object(part_recheck, "run_dino_visual_servo", new_callable=AsyncMock,
                                 return_value={"stop_reason": "range_confirmed", "final_depth_m": 6.0, "trace": []}))
                    stack.enter_context(patch.object(part_recheck.asyncio, "sleep", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "_build_starts_collage"))
                    part_recheck.NativeWindDriver.return_value.metadata.return_value = {}
                    result = asyncio.run(part_recheck.run_benchmark(
                        cfg=self.cfg, address="mock", out_dir=out, vlm=vlm, think=False,
                        roi_source=args.roi_source, selector_ssh_host=args.selector_ssh_host,
                        selector_ssh_key=args.selector_ssh_key,
                        selected_views={"direct"}, planner_mode="none",
                    ))
                if source == "lora_27b":
                    create.assert_called_once_with("shared", "shared-key")
                    worker.assess.assert_called_once()
                    expected_name = "whole_crop.jpg"
                else:
                    create.assert_called_once_with("standalone", "standalone-key")
                    worker.assess.assert_not_called()
                    expected_name = "round1_far.jpg"
                worker.assess_images.assert_called_once()
                self.assertEqual([p.name for p in worker.assess_images.call_args.args[0]], [expected_name, "round2_close.jpg"])
                self.assertEqual([call[0] for call in events.mock_calls], ["vlm_close", "worker_close", "disconnect"])
                trial = result["trials"][0]
                self.assertEqual((trial["severity_gt"], trial["final_lora_level"], trial["severity_correct"]),
                                 ("D1", "D1", True))
                aggregate = result["summary"]["all"]["inspect"]
                self.assertEqual((aggregate["severity_correct_count"], aggregate["severity_denominator"]), (1, 1))
                report_md = (out / "report.md").read_text(encoding="utf-8")
                self.assertIn("1/1 (100.0%)", report_md)
                header, divider, row, *_ = [line for line in report_md.splitlines() if line.startswith("|")]
                self.assertIn("D0/D1/D2 正确率 | 等级 MAE", header)
                self.assertEqual(header.count("|"), divider.count("|"))
                self.assertEqual(header.count("|"), row.count("|"))

    def test_midrange_first_benchmark_assesses_the_correct_captures(self) -> None:
        self.cfg["targets"] = self.cfg["targets"][:1]
        detection = CropDetection("gdino_t025", "building", .9, None, (4, 3, 28, 21), 1.0)
        geometry = {"part_visible": True, "part_clear": True, "dist_to_part_m": 6,
                    "legacy_part_visible": True, "legacy_part_clear": True,
                    "view_angle_deg": 0, "depth_occluded": False, "part_pixel_uv": [16, 12]}
        cases = (
            ("none", "D1", "both_crop", ["whole_crop.jpg", "round2_close.jpg"]),
            ("vlm", "D2", "both", ["whole_crop.jpg", "round2_close.jpg"]),
            ("template", "D2", "both", ["round2_relay.jpg", "whole_crop.jpg", "round2_close.jpg"]),
            ("none", "D0", "both_crop", ["whole_crop.jpg"]),
            ("vlm", "D0", "both", ["round2_close.jpg"]),
            ("template", "D0", "close_only", ["round2_close.jpg"]),
        )
        for planner, level, input_mode, expected in cases:
            with self.subTest(planner=planner, level=level, input_mode=input_mode), tempfile.TemporaryDirectory() as tmp:
                args = part_recheck.parse_args([
                    "--mode", "run", "--out", tmp, "--planner", planner, "--roi-source", "lora_27b",
                    "--initial-assess-mode", "midrange", "--vlm", "lora", "--vlm-input-mode", input_mode,
                ])
                stopped_early = level == "D0"
                should_orbit = planner == "template"
                Image.new("RGB", (32, 24)).save(Path(tmp) / f"{self.cfg['targets'][0]['target_id']}.jpg")
                full_assessment = CropAssessment(
                    *detection[:5], level, "等级", "依据", "原文", detection.gdino_ms, 2.0,
                )
                worker = Mock(detect_crop=Mock(return_value=detection), assess=Mock(return_value=full_assessment),
                              assess_images=Mock(return_value=LoraAssessment(level, "等级", "依据", "原文", 3.0)))
                grounder = Mock(locate=Mock(return_value=GroundingResult("roof breach", [300, 300, 700, 700], "", None, 4.0)))
                vlm = HarborPartVLM(backend=args.vlm, input_mode=args.vlm_input_mode)
                api = SimpleNamespace(World=type("FakeWorld", (), {"load_scene": Mock()}),
                                      Drone=Mock(return_value=Mock(robot_info={})), ProjectAirSimClient=Mock())

                def capture(_drone, _camera, stem):
                    stem.parent.mkdir(parents=True, exist_ok=True)
                    path = stem.with_suffix(".jpg")
                    Image.new("RGB", (32, 24)).save(path)
                    depth = 95 if stem.name == "round1_far" else 30 if stopped_early else 6
                    return {"jpg_path": str(path), "cam_pos_ned": [0, 0, -20], "cam_rot_matrix": np.eye(3),
                            "depth_arr": np.full((24, 32), depth, dtype=np.float32),
                            "drone_pos_ned": [0, 0, -20], "drone_yaw_rad": 0}

                async def fly(**kwargs):
                    self.assertIsNone(kwargs["servo_cfg"]["part_tracking"])
                    self.assertEqual(kwargs["midrange_reselect_depth_m"], 30.0)
                    self.assertEqual(worker.detect_crop.call_count, 2 if should_orbit else 1)
                    self.assertEqual(worker.detect_crop.call_args, call(kwargs["template_image_path"]))
                    worker.assess.assert_not_called()
                    worker.assess_images.assert_not_called()
                    grounder.locate.assert_not_called()
                    mid = kwargs["midrange_reselect_cb"]({"rgb": np.zeros((24, 32, 3), dtype=np.uint8),
                                                         "depth_arr": np.full((24, 32), 30.0)})
                    self.assertEqual(mid["midrange_trigger_reason"], "deferred_midrange")
                    self.assertEqual(bool(mid.get("stop_servo")), stopped_early)
                    if level != "D0":
                        self.assertTrue(Path(mid["damage_template"]).is_file())
                        self.assertEqual(mid["reference_depth_m"], 30.0)
                        grounder.locate.assert_called_once()
                    else:
                        self.assertNotIn("part_roi", mid)
                        grounder.locate.assert_not_called()
                    return {"stop_reason": mid.get("stop_reason", "range_confirmed"), "trace": [],
                            "final_depth_m": 30 if stopped_early else 6,
                            "midrange_reselect": {"selector": mid["selector"]}}

                with ExitStack() as stack:
                    stack.enter_context(patch.dict(sys.modules, {"projectairsim": api}))
                    plan_vlm = stack.enter_context(patch.object(vlm, "plan_viewpoint", return_value=Mock(
                        result={"recommended_maneuver": "direct_approach", "part_visibility": "visible_far"}, latency_ms=0)))
                    plan_template = stack.enter_context(patch.object(part_recheck.TemplateViewpointPlanner, "plan_viewpoint", return_value={
                        "result": {"recommended_maneuver": "reposition_left_90",
                                   "part_visibility": "occluded_or_backside"}, "latency_ms": 0,
                    }))
                    orbit = stack.enter_context(patch.object(part_recheck, "_fly_orbit_waypoints", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "configure_client_log"))
                    stack.enter_context(patch.object(part_recheck, "_load_runtime_scene", return_value={}))
                    stack.enter_context(patch.object(part_recheck, "SharedDinoMatcher", return_value=Mock(device="cpu")))
                    stack.enter_context(patch.object(part_recheck, "NativeWindDriver", return_value=Mock(
                        stop=AsyncMock(), samples=[], metadata=Mock(return_value={}))))
                    stack.enter_context(patch.object(part_recheck, "_await_task", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "_stage_drone_at_start", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "_needs_sim_reset", return_value=False))
                    stack.enter_context(patch.object(part_recheck, "_capture_rgbd", side_effect=capture))
                    stack.enter_context(patch.object(part_recheck, "evaluate_capture_geometry", return_value=geometry))
                    stack.enter_context(patch.object(part_recheck, "_part_capture_record", return_value={}))
                    servo = stack.enter_context(patch.object(part_recheck, "run_dino_visual_servo", side_effect=fly))
                    stack.enter_context(patch.object(part_recheck.asyncio, "sleep", new_callable=AsyncMock))
                    stack.enter_context(patch.object(part_recheck, "RemoteGDINOLoraWorker", return_value=worker))
                    stack.enter_context(patch.object(part_recheck, "OllamaReferringGrounder", return_value=grounder))
                    stack.enter_context(patch.object(part_recheck, "_build_starts_collage"))
                    report = asyncio.run(part_recheck.run_benchmark(
                        cfg=self.cfg, address="mock", out_dir=args.out, vlm=vlm, think=False, roi_source=args.roi_source,
                        selected_views={"direct"}, planner_mode=args.planner, template_dir=args.out,
                        initial_assess_mode=args.initial_assess_mode,
                    ))
                self.assertEqual(report["meta"]["initial_assess_mode"], "midrange")
                trial, = report["trials"]
                worker.assess_images.assert_called_once()
                paths = worker.assess_images.call_args.args[0]
                self.assertEqual([path.name for path in paths], expected)
                self.assertTrue(all(path.is_file() for path in paths))
                servo.assert_awaited_once()
                self.assertEqual(plan_vlm.call_count, int(planner == "vlm"))
                self.assertEqual(plan_template.call_count, int(should_orbit))
                self.assertEqual(orbit.await_count, int(should_orbit))
                self.assertEqual(worker.assess.call_args.args[0].name, "midrange_rgb.jpg")
                self.assertEqual(trial["round1_template"]["selector"]["roi_source"], "gdino_only")
                self.assertEqual(trial["servo_stop_reason"], "midrange_intact_d0" if stopped_early else "range_confirmed")
                self.assertEqual(trial["final_depth_m"], 30 if stopped_early else 6)
                self.assertEqual(trial["condition"], "inspect")
                self.assertEqual(trial["severity_mae"], 2 - int(level[-1]))
                self.assertEqual(trial["maneuver_taken"], "reposition_left_90" if should_orbit else "direct_approach")
                if should_orbit:
                    self.assertEqual(trial["selector_relay"]["roi_source"], "gdino_only")
                episode = args.out / "captures" / trial["target_id"] / "direct"
                self.assertTrue((episode / "servo_trace.json").is_file())
                self.assertTrue((episode / "round2_close.jpg").is_file())

    def test_midrange_first_requires_positive_reselection_depth(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires --midrange-reselect-depth-m > 0"):
            asyncio.run(part_recheck.run_benchmark(
                cfg={}, address="mock", out_dir=Path("unused"), vlm=Mock(), think=False,
                initial_assess_mode="midrange", midrange_reselect_depth_m=0,
            ))

    def test_depth_center_estimator_uses_roi_over_background(self) -> None:
        drone_pos = np.array([0.0, 0.0, -12.0])
        depth = np.full((360, 640), 45.0, dtype=np.float32)  # Distant background
        # Foreground vessel inside ROI [0.43, 0.45, 0.59, 0.62] at slant depth 22.0 m
        depth[int(360 * 0.45) : int(360 * 0.62), int(640 * 0.43) : int(640 * 0.59)] = 22.0
        center_ne, radius = estimate_target_center_from_depth(
            drone_pos_ned=drone_pos,
            drone_yaw_rad=0.0,
            camera_pitch_deg=-30.0,
            depth_arr=depth,
            depth_center_offset_m=1.5,
            roi=[0.43, 0.45, 0.59, 0.62],
        )
        expected_r = 22.0 * math.cos(math.radians(30.0)) + 1.5
        self.assertAlmostEqual(radius, expected_r, places=1)
        self.assertAlmostEqual(float(center_ne[0]), expected_r, places=1)

    def test_harbor_video_recorder_writes_mp4(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "test_flight.mp4"
            rec = HarborVideoRecorder(mp4, title="测试录像", fps=10, encode_h264=False)
            dummy_bgr = np.full((360, 640, 3), (60, 90, 120), dtype=np.uint8)
            rec.ingest_frame_bgr("chase", dummy_bgr, timestamp=1)
            rec.ingest_frame_bgr("front", dummy_bgr, timestamp=1)
            rec.set_status("HARBOR-OBJ-1", "视觉伺服中")
            rec.set_servo_overlay(
                "HARBOR-OBJ-1",
                {
                    "mode": "dino",
                    "sim_2d": np.random.rand(16, 16).astype(np.float32),
                    "cx": 0.1,
                    "cy": -0.05,
                    "peak": 0.82,
                    "depth_m": 8.4,
                    "cmd_fwd": 1.2,
                    "cmd_right": 0.1,
                    "cmd_down": 0.4,
                    "confirm": 1,
                    "confirm_target": 3,
                    "locked": True,
                },
            )
            frame = rec._compose_frame()
            self.assertEqual(frame.shape, (400, 1280, 3))
            rec._writer.write(frame)
            rec._frames_written += 1
            info = rec.stop()
            self.assertEqual(info["frames"], 1)
            self.assertTrue(mp4.is_file() and mp4.stat().st_size > 0)


class CrossScenePartRecheckTests(unittest.TestCase):
    def test_scene_inference_and_prompts_use_airport_subjects(self) -> None:
        from unittest.mock import Mock, patch
        from harbor.part_recheck import (
            AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT, AIRPORT_VIEWPOINT_SYSTEM_PROMPT,
            FINAL_ASSESS_SYSTEM_PROMPT, VIEWPOINT_SYSTEM_PROMPT, infer_scene_name,
        )

        self.assertEqual(infer_scene_name({"scene_name": "Airport", "mission_name": "harbor"}), "Airport")
        self.assertEqual(infer_scene_name({"scene_config": "configs/simulation/scene_airport.jsonc"}), "Airport")
        self.assertEqual(infer_scene_name({"mission_name": "coastal_harbor_pilot"}), "CoastalHarbor")
        image = VLMImage("image", "closeup", Path("unused"))
        for scene, viewpoint, final in [
            ("Airport", AIRPORT_VIEWPOINT_SYSTEM_PROMPT, AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT),
            ("CoastalHarbor", VIEWPOINT_SYSTEM_PROMPT, FINAL_ASSESS_SYSTEM_PROMPT),
        ]:
            vlm = HarborPartVLM(backend="mock", scene_name=scene)
            vlm._client = Mock()
            vlm._client._call_chat.return_value = ({}, "{}", 0.0)
            with patch("harbor.part_recheck._make_center_crop", return_value=image.image_path):
                vlm.plan_viewpoint(neutral_id="target", target_class_hint="building", focus_part_request="roof", image=image)
                vlm.assess_damage(neutral_id="target", target_class_hint="building", focus_part_request="roof", images=[image], condition_label="test")
            self.assertEqual([c.args[0] for c in vlm._client._call_chat.call_args_list], [viewpoint, final])
        for word in ("渔港", "渔船", "船舷"):
            self.assertNotIn(word, AIRPORT_VIEWPOINT_SYSTEM_PROMPT + AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT)

    def test_airport_report_and_runtime_scene_alias(self) -> None:
        from tempfile import TemporaryDirectory
        from harbor.part_recheck import _load_harbor_runtime_scene, _load_runtime_scene, render_report_md

        self.assertIs(_load_harbor_runtime_scene, _load_runtime_scene)
        cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        meta = {"scene_name": "Airport", "finished_at": "2026-12-02", "address": "test", "vlm_model": "mock",
                "think": False, "budget": cfg["budget"], "scoring": cfg["scoring"]}
        report = render_report_md(meta=meta, summary=summarize_trials([]), trials=[])
        self.assertIn("# 机场任务 1", report)
        self.assertNotIn("海港", report)
        with TemporaryDirectory() as directory:
            scene_path = Path(directory) / "airport.json"
            inline = {"sensors": [{"id": "FrontCamera", "capture-settings": [{"image-type": 2, "streaming-enabled": False}]}]}
            scene_path.write_text(json.dumps({"actors": [{"robot-config": inline}]}))
            runtime = _load_runtime_scene(scene_path)
            capture = runtime["actors"][0]["robot-config"]["sensors"][0]["capture-settings"][0]
            self.assertTrue(capture["streaming-enabled"])
            self.assertFalse(json.loads(scene_path.read_text())["actors"][0]["robot-config"]["sensors"][0]["capture-settings"][0]["streaming-enabled"])

    def test_runtime_scene_throttles_front_rgbd_only_without_video(self) -> None:
        from tempfile import TemporaryDirectory
        from harbor.part_recheck import (
            DEFAULT_CPU_CAPTURE_INTERVAL_S,
            DEFAULT_CUDA_CAPTURE_INTERVAL_S,
            _load_runtime_scene,
        )

        with TemporaryDirectory() as directory:
            scene_path = Path(directory) / "scene.json"
            front = {"id": "FrontCamera", "capture-interval": 0.0333333,
                     "capture-settings": [{"image-type": 2, "streaming-enabled": False}]}
            chase = {"id": "Chase", "capture-interval": 0.0333333}
            slow_front = {**front, "capture-interval": 0.3}
            scene_path.write_text(json.dumps({"actors": [
                {"robot-config": {"sensors": [front, chase]}},
                {"robot-config": {"sensors": [slow_front]}},
            ]}))

            runtime = _load_runtime_scene(scene_path)
            sensors = runtime["actors"][0]["robot-config"]["sensors"]
            self.assertAlmostEqual(sensors[0]["capture-interval"], DEFAULT_CUDA_CAPTURE_INTERVAL_S, places=4)
            self.assertTrue(sensors[0]["capture-settings"][0]["streaming-enabled"])
            self.assertEqual(sensors[1], chase)
            self.assertEqual(runtime["actors"][1]["robot-config"]["sensors"][0]["capture-interval"], 0.3)

            cpu_runtime = _load_runtime_scene(scene_path, dino_device="cpu")
            self.assertAlmostEqual(
                cpu_runtime["actors"][0]["robot-config"]["sensors"][0]["capture-interval"],
                DEFAULT_CPU_CAPTURE_INTERVAL_S,
                places=4,
            )

            explicit = _load_runtime_scene(scene_path, record_video=True, capture_interval_s=0.1)
            self.assertAlmostEqual(
                explicit["actors"][0]["robot-config"]["sensors"][0]["capture-interval"], 0.1, places=4
            )

            recording = _load_runtime_scene(scene_path, record_video=True)
            recording_front = recording["actors"][0]["robot-config"]["sensors"][0]
            self.assertEqual(recording_front["capture-interval"], front["capture-interval"])
            self.assertTrue(recording_front["capture-settings"][0]["streaming-enabled"])
            capture_only = _load_runtime_scene(scene_path, enable_depth_stream=False)
            self.assertEqual(capture_only["actors"][0]["robot-config"]["sensors"][0], front)

    def test_rgbd_capture_records_serializable_quality_result(self) -> None:
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from harbor.part_recheck import _capture_rgbd, _part_capture_record, _strip_runtime_arrays

        width, height = 24, 16
        rgb = (np.arange(width * height * 3) % 255).astype(np.uint8)
        depth = np.full((height, width), 1.2, dtype=np.float32)
        drone = Mock()
        drone.get_images.return_value = {
            0: {"height": height, "width": width, "encoding": "rgb", "data": rgb.tobytes(),
                "pos_x": 0, "pos_y": 0, "pos_z": -6, "rot_w": 1, "rot_x": 0, "rot_y": 0, "rot_z": 0},
            2: {"height": height, "width": width, "encoding": "32FC1", "data": depth.tobytes()},
        }
        drone.get_ground_truth_kinematics.return_value = {
            "pose": {"position": {"x": 0, "y": 0, "z": -6}, "orientation": {"w": 1, "x": 0, "y": 0, "z": 0}},
        }
        with TemporaryDirectory() as directory:
            raw = _capture_rgbd(drone, "FrontCamera", Path(directory) / "capture")
            cap = _strip_runtime_arrays(raw)
            self.assertEqual(cap["capture_quality"]["decision"], "reject")
            json.dumps(cap, allow_nan=False)
            self.assertTrue(Path(cap["jpg_path"]).is_file())
            raw["depth_arr"] = np.full((height, width), 6.0, dtype=np.float32)
            framed = _part_capture_record(raw, {"part_pixel_uv": [23.5, 8], "part_span_px": 120, "view_angle_deg": 25})
            self.assertEqual(framed["capture_quality"]["decision"], "recapture_backstep")
            self.assertIn("part_out_of_frame", framed["capture_quality"]["reasons"])
            drone.get_images.return_value[0]["data"] = np.zeros_like(rgb).tobytes()
            drone.get_images.return_value[2]["data"] = np.zeros_like(depth).tobytes()
            invalid = _capture_rgbd(drone, "FrontCamera", Path(directory) / "invalid", require_usable=False)
            self.assertEqual(invalid["capture_quality"]["decision"], "reject")
            self.assertFalse(np.any(invalid["depth_arr"]))

    def test_candidate_starts_use_tracked_pending_roster_and_external_controls(self) -> None:
        from harbor.generate_candidate_starts import generate_candidate_starts

        outputs, summary = generate_candidate_starts(ROOT / "data/metadata/scene_targets")
        self.assertEqual(summary["pending_by_scene"], {"coastal_harbor": 38, "airport": 40})
        self.assertEqual(summary["total_pending"], 78)
        identifiers = [f"Survey_Hangar_{n}" for n in range(10, 15)]
        self.assertEqual(summary["external_intact_control_hangars"], identifiers)
        self.assertTrue(set(identifiers).isdisjoint(summary["breach_positive_targets"]))
        for bundle in outputs.values():
            for target in bundle["targets"]:
                front, back = target["starts"]["direct"], target["starts"]["occluded"]
                a, b = np.array(front["position_ned"]), np.array(back["position_ned"])
                np.testing.assert_allclose((a[:2] + b[:2]) / 2, target["center_ue_m"][:2], atol=0.001)
                self.assertAlmostEqual(abs(front["yaw_deg"] - back["yaw_deg"]) % 360, 180.0, places=3)
                self.assertGreaterEqual(-a[2], target["min_alt_m"])
                self.assertLess(front["camera_pitch_deg"], 0.0)
                if target["target_id"] in identifiers:
                    self.assertEqual(target["sample_role"], "external_intact_control_no_breach_reject_probe")
                    self.assertFalse(target["include_as_breach_positive"])
                    self.assertEqual(target["expected_entry_decision"], "reject_no_opening")

    def test_severity_ground_truth_fallback_and_mae_summary(self) -> None:
        from common.paths import project_path
        from harbor.part_recheck import _load_scene_severity_map, _severity_ground_truth, summarize_trials

        harbor_map = _load_scene_severity_map("CoastalHarbor")
        airport_map = _load_scene_severity_map("Airport")
        self.assertEqual(
            _severity_ground_truth({"target_id": "Building_071", "evaluation_gt": {"damage_gt": "damaged"}}, harbor_map),
            "D1",
        )
        self.assertEqual(
            _severity_ground_truth({"target_id": "06-aircraft-b-folded-wing", "evaluation_gt": {"damage_gt": "damaged"}}, airport_map),
            "D2",
        )
        for rel in (
            "configs/missions/full104/harbor_task1_all42.json",
            "configs/missions/full104/airport_task1_all38.json",
            "configs/missions/coastal_harbor_part_recheck.json",
            "configs/missions/coastal_harbor_part_recheck_heldout.json",
        ):
            cfg = json.loads(project_path(rel).read_text(encoding="utf-8"))
            for row in cfg["targets"]:
                self.assertIn(row["evaluation_gt"].get("severity_gt"), ("D0", "D1", "D2"), f"{rel}:{row['target_id']}")

        trials = [
            {
                "target_id": "A", "view_regime": "direct", "condition": "inspect",
                "damage_gt": "damaged", "severity_gt": "D2", "final_lora_level": "D2", "severity_correct": True,
                "verdict": "confirmed", "verdict_correct": True, "best_part_clear": True, "best_part_visible": True,
                "part_scoring_available": True, "stop_dist_err_m": 0.1, "best_dist_to_part_m": 8.0,
                "flight_time_s": 40.0, "num_captures": 2, "collisions": 0,
            },
            {
                "target_id": "B", "view_regime": "direct", "condition": "inspect",
                "damage_gt": "damaged", "severity_gt": "D2", "final_lora_level": "D1", "severity_correct": False,
                "verdict": "confirmed", "verdict_correct": True, "best_part_clear": True, "best_part_visible": True,
                "part_scoring_available": True, "stop_dist_err_m": 0.2, "best_dist_to_part_m": 8.0,
                "flight_time_s": 40.0, "num_captures": 2, "collisions": 0,
            },
            {
                "target_id": "C", "view_regime": "direct", "condition": "inspect",
                "damage_gt": "intact", "severity_gt": "D0", "final_lora_level": "D0", "severity_correct": True,
                "verdict": "ruled_out", "verdict_correct": True, "best_part_clear": False, "best_part_visible": False,
                "part_scoring_available": False, "stop_dist_err_m": 0.1, "best_dist_to_part_m": None,
                "flight_time_s": 28.0, "num_captures": 2, "collisions": 0,
            },
        ]
        summary = summarize_trials(trials)["all"]["inspect"]
        self.assertEqual(summary["severity_denominator"], 3)
        self.assertEqual(summary["severity_correct_count"], 2)
        self.assertAlmostEqual(summary["severity_accuracy"], 0.6667, places=4)
        self.assertAlmostEqual(summary["severity_mae"], 0.3333, places=4)

if __name__ == "__main__":
    unittest.main()
