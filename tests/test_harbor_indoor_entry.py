"""Offline unit tests for Coastal Harbor Task 2 roof-breach measurement and passability gating."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor import indoor_entry
from harbor.damage_template_selector import CropAssessment, CropDetection, DamageTemplateSelector, GroundingResult
from harbor.indoor_entry import (
    _roof_handoff_point,
    _vertical_exit_timeout_s,
    measure_breach_from_nadir_depth,
    score_breach_measurement,
)


class HarborIndoorEntryTests(unittest.TestCase):
    def test_midrange_first_indoor_task_hands_off_only_with_confirmed_roof_roi(self) -> None:
        self.assertEqual(indoor_entry.parse_args(["--out", "unused"]).initial_assess_mode, "far")
        cfg = json.loads(indoor_entry.DEFAULT_APPROACH_CONFIG.read_text(encoding="utf-8"))
        crop = CropDetection("gdino_t025", "building", .9, None, (4, 3, 28, 21), 1.0)
        yy, xx = np.mgrid[:360, :640]
        c = s = np.sqrt(.5)
        lateral = (xx + .5 - 320) / 320
        vertical = (yy + .5 - 180) / 320
        ray_norm = np.sqrt(1 + lateral**2 + vertical**2)
        near_depth = 24 * ray_norm / (s + c * vertical)
        nadir_depth = np.full((360, 640), 22.0)
        nadir_depth[122:238, 284:356] = 32.0
        nadir_depth *= ray_norm
        yield_once = asyncio.sleep

        for level, status in (("D2", "grounded"), ("D0", "intact_d0"), ("D2", "fallback_whole")):
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                args = indoor_entry.parse_args(["--mode", "enter", "--out", tmp, "--initial-assess-mode", "midrange"])
                assessor = Mock(detect_crop=Mock(return_value=crop), assess=Mock(return_value=CropAssessment(
                    *crop[:5], level, "等级", "依据", "原文", crop.gdino_ms, 2.0,
                )))
                box = [300, 300, 700, 700] if status == "grounded" else None
                grounder = Mock(locate=Mock(return_value=GroundingResult("roof breach", box, "", None, 4.0)))
                selector = DamageTemplateSelector(assessor, grounder)
                position = [0.0, 0.0, -75.0]
                captured = []

                def move(x, y, z, *_args, **_kwargs):
                    position[:] = [x, y, z]

                drone = Mock(robot_info={}, move_to_position_async=Mock(side_effect=move))
                drone.get_ground_truth_kinematics.side_effect = lambda: {"pose": {"position": dict(zip("xyz", position))}}
                api = SimpleNamespace(World=type("FakeWorld", (), {"load_scene": Mock()}),
                                      Drone=Mock(return_value=drone), ProjectAirSimClient=Mock())

                async def await_task(task, **kwargs):
                    task(None)

                async def sleep(_seconds):
                    await yield_once(0)

                def capture(_drone, _camera, stem):
                    captured.append(stem.name)
                    path = stem.with_suffix(".jpg")
                    Image.new("RGB", (32, 24)).save(path)
                    if stem.name == "nadir_overview":
                        self.assertEqual(position[2], -34.0)
                    return {
                        "jpg_path": str(path), "depth_arr": nadir_depth if stem.name == "nadir_overview" else near_depth,
                        "cam_pos_ned": position.copy(), "drone_pos_ned": position.copy(),
                        "cam_rot_matrix": np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]),
                    }

                async def approach_servo(**kwargs):
                    self.assertEqual(kwargs["midrange_reselect_depth_m"], 30.0)
                    self.assertEqual(kwargs["servo_cfg"]["stop_dist_m"], 24.0)
                    self.assertIsNone(kwargs["servo_cfg"]["part_tracking"])
                    self.assertEqual(kwargs["template_image_path"].name, "oblique_far.jpg")
                    assessor.detect_crop.assert_called_once_with(kwargs["template_image_path"])
                    assessor.assess.assert_not_called()
                    grounder.locate.assert_not_called()
                    mid = kwargs["midrange_reselect_cb"]({"rgb": np.zeros((24, 32, 3), dtype=np.uint8),
                                                         "depth_arr": np.full((24, 32), 30.0)})
                    self.assertEqual(mid["midrange_trigger_reason"], "deferred_midrange")
                    self.assertEqual(mid["selector"]["selection_status"], status)
                    self.assertEqual(bool(mid.get("stop_servo")), level == "D0")
                    event = {"selector": mid["selector"]}
                    if level == "D0":
                        event["status"] = mid["midrange_status"]
                        return {"stop_reason": mid["stop_reason"], "trace": [], "midrange_reselect": event}
                    self.assertEqual(mid["reference_depth_m"], 30.0)
                    event["status"] = "triggered_switched"
                    move(20, 0, -36)
                    return {"stop_reason": "range_confirmed", "midrange_reselect": event,
                            "part_tracking": {"final_stage": "part"}, "final_depth_m": 24.0,
                            "trace": [{"locked": True, "cx": 0.0, "cy": 0.0}]}

                async def opening_servo(**kwargs):
                    altitude = kwargs["servo_cfg"]["target_interior_alt_m"]
                    move(*position[:2], -altitude)
                    return {"entered_interior": True, "final_alt_m": altitude, "final_pose_ned": position.copy(),
                            "stop_reason": "interior_reached"}

                with (
                    patch.dict(sys.modules, {"projectairsim": api}),
                    patch.object(indoor_entry, "configure_client_log"),
                    patch.object(indoor_entry, "_load_harbor_runtime_scene", return_value={}),
                    patch.object(indoor_entry, "SharedDinoMatcher", return_value=Mock(device="cpu")),
                    patch.object(indoor_entry, "NativeWindDriver", return_value=Mock(
                        stop=AsyncMock(), samples=[], metadata=Mock(return_value={}))),
                    patch.object(indoor_entry, "_await_task", side_effect=await_task),
                    patch.object(indoor_entry, "_stage_drone_at_start", new_callable=AsyncMock),
                    patch.object(indoor_entry, "_capture_rgbd", side_effect=capture),
                    patch.object(indoor_entry, "run_dino_visual_servo", side_effect=approach_servo),
                    patch.object(indoor_entry, "run_opening_visual_servo", side_effect=opening_servo) as enter,
                    patch.object(indoor_entry.asyncio, "sleep", side_effect=sleep),
                ):
                    report = asyncio.run(indoor_entry.run_indoor_task(
                        cfg=cfg, address="mock", out_dir=args.out, mode=args.mode, selected_targets=None,
                        min_clearance_override=None, vlm_client=None, selector=selector,
                        initial_assess_mode=args.initial_assess_mode,
                    ))
                self.assertEqual(report["initial_assess_mode"], "midrange")
                self.assertEqual(json.loads((args.out / "summary.json").read_text())["initial_assess_mode"], "midrange")
                assessor.assess.assert_called_once()
                self.assertEqual(assessor.assess.call_args.args[0].name, "midrange_rgb.jpg")
                target, = report["targets"]
                self.assertEqual(target["approach"]["template"]["selector"]["selection_status"], "deferred_midrange")
                if status == "grounded":
                    enter.assert_awaited_once()
                    self.assertEqual(target["approach"]["stop_reason"], "roof_handoff_ready")
                    self.assertEqual(target["approach"]["handoff_waypoint_ned"][2], -34.0)
                    self.assertTrue(target["entry"]["entered"])
                    self.assertTrue(target["entry"]["exited"])
                    self.assertEqual(captured, ["oblique_far", "oblique_near", "nadir_overview", "interior_forward"])
                else:
                    enter.assert_not_awaited()
                    drone.move_to_position_async.assert_not_called()
                    self.assertEqual(target["approach"]["stop_reason"], "no_confirmed_roof_damage_roi")
                    self.assertFalse(target["entry"]["attempted"])
                    self.assertEqual(captured, ["oblique_far"])

    def test_vertical_exit_timeout_scales_with_climb_height(self) -> None:
        self.assertEqual(_vertical_exit_timeout_s(exit_alt=15.0, interior_alt=6.0), 35.0)
        self.assertAlmostEqual(_vertical_exit_timeout_s(exit_alt=59.0, interior_alt=6.0), 62.857142857)

    def test_roof_handoff_uses_elevated_depth_and_bounds_travel(self) -> None:
        pitch = np.deg2rad(45)
        c, s = np.cos(pitch), np.sin(pitch)
        yy, xx = np.mgrid[:360, :640]
        lateral = (xx - 320.0) / 320.0
        vertical = (yy - 180.0) / 320.0
        plane_range = np.sqrt(1.0 + lateral**2 + vertical**2) / (s + c * vertical)
        roof_depth = 30.0 * plane_range
        roof_depth[168:193, 309:332] = 36.0 * plane_range[168:193, 309:332]
        capture = {
            "depth_arr": roof_depth,
            "cam_rot_matrix": np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]),
            "cam_pos_ned": [10.0, 20.0, -42.0],
            "drone_pos_ned": [10.0, 20.0, -42.0],
        }
        waypoint = _roof_handoff_point(capture, (0.0, 0.0), 90.0, 34.0, 5.0, 39.0)
        np.testing.assert_allclose(waypoint, [40.0, 20.0, -34.0], atol=0.05)
        with self.assertRaisesRegex(RuntimeError, "travel limit"):
            _roof_handoff_point(capture, (0.0, 0.0), 90.0, 34.0, 5.0, 25.0)
        capture["depth_arr"] = 42.0 * plane_range
        with self.assertRaisesRegex(RuntimeError, "insufficient elevated surface"):
            _roof_handoff_point(capture, (0.0, 0.0), 90.0, 34.0, 5.0, 39.0)

    def test_breach_measurement_without_complete_ground_truth(self) -> None:
        for gt in (None, {}, {"open_bay_width_m": 5.0}, {"open_bay_area_m2": 40.0}):
            with self.subTest(gt=gt):
                self.assertIsNone(score_breach_measurement({}, gt))

    def test_passable_open_breach_and_beam_obstructed_breach(self) -> None:
        # Nadir perspective range map 640x360 at 20 m above roof (focal = 320 px -> 1 px = 0.0625 m)
        # Create a 5.0 m x 8.0 m opening (80 px x 128 px) with floor at 30 m
        yy, xx = np.mgrid[:360, :640]
        ray_norm = np.sqrt(1.0 + ((xx + 0.5 - 320.0) / 320.0) ** 2 + ((yy + 0.5 - 180.0) / 320.0) ** 2).astype(
            np.float32
        )
        planar_open = np.full((360, 640), 20.0, dtype=np.float32)
        planar_open[116:244, 280:360] = 30.0
        depth_open = planar_open * ray_norm
        m_open = measure_breach_from_nadir_depth(
            depth_open, fov_deg=90.0, min_layer_gap_m=5.0, min_passable_clearance_radius_m=1.6
        )
        self.assertTrue(m_open["detected"])
        self.assertTrue(m_open["passable"])
        self.assertAlmostEqual(m_open["measured_width_m"], 5.0, delta=0.2)
        self.assertAlmostEqual(m_open["measured_area_m2"], 40.0, delta=1.5)
        self.assertGreater(m_open["max_clearance_radius_m"], 2.3)

        # Now insert two crossbeams splitting the 8.0 m length into narrow strips (2.2 m each -> radius 1.1 m < 1.6 m)
        planar_blocked = planar_open.copy()
        planar_blocked[152:158, 280:360] = 20.0
        planar_blocked[194:200, 280:360] = 20.0
        depth_blocked = planar_blocked * ray_norm
        m_blk = measure_breach_from_nadir_depth(
            depth_blocked, fov_deg=90.0, min_layer_gap_m=5.0, min_passable_clearance_radius_m=1.6
        )
        self.assertTrue(m_blk["detected"])
        self.assertFalse(m_blk["passable"])
        self.assertEqual(m_blk["decision"], "blocked_abort")
        self.assertLess(m_blk["max_clearance_radius_m"], 1.5)

        err = score_breach_measurement(m_open, {"open_bay_width_m": 5.0, "open_bay_area_m2": 40.0})
        self.assertLess(err["width_abs_error_m"], 0.2)


if __name__ == "__main__":
    unittest.main()
