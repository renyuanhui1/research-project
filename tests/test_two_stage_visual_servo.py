import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from coordination import visual_servo as servo


class TwoStageServoTests(unittest.TestCase):
    def test_subpatch_roi_is_area_weighted(self):
        matcher = servo.SharedDinoMatcher.__new__(servo.SharedDinoMatcher)
        matcher.device, matcher.grid = "cpu", 32
        matcher.zm, matcher.zs = torch.zeros(2), torch.ones(2)
        tokens = torch.zeros(32 * 32, 2)
        tokens[0, 0], tokens[1, 1] = 1, 1
        matcher._encode = Mock(return_value=tokens[None])
        img = np.zeros((32, 32, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rgb.jpg"
            cv2.imwrite(str(path), img)
            proto, count = matcher.build_prototype(path, [0.01875, .001, 0.0375, .004])
        self.assertEqual(count, 2)
        torch.testing.assert_close(proto, torch.tensor([2.0, 1.0]) / np.sqrt(5))

    def test_local_queries_keep_camera_aspect_and_remap_the_response(self):
        rgb = np.zeros((1080, 1920, 3), np.uint8)
        depth = np.ones((360, 640), np.float32)
        matcher = Mock()
        matcher.query.return_value = (0.0, 0.0, 0.2, 0.7, np.ones((32, 32)))
        x, y, _, _, response, window = servo.query_part_window(matcher, rgb, depth, None, [0.65, 0.4], 0.25, 12)
        self.assertAlmostEqual(x, 0.3, delta=0.002)
        self.assertAlmostEqual(y, -0.2, delta=0.002)
        self.assertEqual(matcher.query.call_args.args[0].shape[:2], (270, 480))
        self.assertEqual(matcher.query.call_args.kwargs["depth_arr"].shape, (90, 160))
        self.assertEqual(matcher.query.call_args.kwargs["max_depth_m"], 12)
        self.assertAlmostEqual(window[2] - window[0], 0.25, delta=0.001)
        self.assertEqual(response[0, 0], -1)

    def run_sequence(self, observations, *, guards=None, part_response=None, runner_options=None, **overrides):
        drone = Mock()
        drone.get_ground_truth_kinematics.return_value = {
            "pose": {"position": {"x": 0, "y": 0, "z": -15}, "orientation": {"w": 1, "x": 0, "y": 0, "z": 0}},
        }
        drone.move_by_velocity_body_frame_async = AsyncMock()
        matcher = Mock()
        matcher.build_prototype.return_value = ("whole", 20)
        matcher.build_part_prototype.return_value = ("part", 4, 0.4)
        matcher.query.return_value = (0.0, 0.0, 0.2, 0.8, None)
        pairs = []
        for rgb_ts, (depth_ts, dist) in enumerate(observations, 1):
            pairs.append((rgb_ts, None, depth_ts, np.full((60, 80), dist, dtype=np.float32)))
        clock = [0.0]
        sequence = iter(pairs)

        async def next_pair(*args, **kwargs):
            clock[0] += 1.0
            return next(sequence)

        frames = Mock(next_pair=AsyncMock(side_effect=next_pair))
        guard = servo._central_guard_depth if guards is None else Mock(side_effect=[(depth, 1.0) for depth in guards])
        query = servo.query_part_window if part_response is None else Mock(return_value=part_response)
        with (
            patch.object(servo, "ServoFrameBuffer", return_value=frames),
            patch.object(servo, "decode_image", return_value=(np.zeros((120, 160, 3), np.uint8), None)),
            patch.object(servo, "decode_depth_msg", side_effect=lambda depth: depth),
            patch.object(servo, "_quat_to_rot", return_value=None),
            patch.object(servo, "_hover_zero", new_callable=AsyncMock),
            patch.object(servo.asyncio, "sleep", new_callable=AsyncMock),
            patch.object(servo, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0])),
            patch.object(servo, "_central_guard_depth", guard),
            patch.object(servo, "query_part_window", query),
        ):
            result = asyncio.run(servo.run_dino_visual_servo(
                client=None, drone=drone, drone_id="Drone1", target_id="part", matcher=matcher,
                template_image_path="unused", collision_flags={},
                servo_cfg={"template_roi": [.2, .2, .8, .8], "part_tracking": {"part_roi": [.45, .45, .55, .55]},
                           "stop_dist_m": 6.5, "confirm_frames": 2, "ema_alpha_depth": 1.0,
                           "evaluate_capture_quality": False, **overrides},
                **(runner_options or {}),
            ))
        return result, matcher

    def test_switch_requires_fresh_depth_and_part_lock_before_range_stop(self):
        result, matcher = self.run_sequence([(1, 18), (2, 6.3), (2, 6.3), (3, 6.3), (4, 6.2), (5, 6.1)])
        self.assertEqual(result["stop_reason"], "range_confirmed")
        self.assertEqual([row["tracking_stage"] for row in result["trace"]], ["whole"] * 4 + ["part"] * 2)
        self.assertEqual([row["confirm"] for row in result["trace"]], [0, 0, 0, 0, 1, 2])
        self.assertEqual(result["part_tracking"]["stage_events"][0]["step"], 4)
        self.assertEqual([call.args[1] for call in matcher.query.call_args_list], ["whole"] * 4 + ["part"] * 2)

    def test_standoff_settles_with_recessed_part_and_keeps_climb_and_yaw(self):
        result, _ = self.run_sequence([(1, 31), (2, 29), (3, 29)] + [(i, 12) for i in range(4, 11)],
                                      guards=[6.0] * 10, part_response=(0.3, -0.4, 0.2, 0.8, None, None),
                                      part_switch_depth_m=30, part_standoff_settle_s=6, allow_climb=True,
                                      camera_pitch_deg=-35.0)
        self.assertEqual(result["stop_reason"], "standoff_settled")
        self.assertEqual(result["part_tracking"]["stage_events"][0]["depth_m"], 29.0)
        part_steps = [row for row in result["trace"] if row["tracking_stage"] == "part"]
        self.assertEqual(len(part_steps), 7)
        for row in part_steps:
            self.assertEqual(row["cmd_body"][:2], [0.0, 0.0])
            self.assertLess(row["cmd_body"][2], 0.0)
            self.assertGreater(row["cmd_body"][3], 0.0)
            self.assertEqual(row["confirm"], 0)

    def test_depth_guard_takes_precedence_over_standoff(self):
        result, _ = self.run_sequence([(1, 29), (2, 29), (3, 8)], guards=[10, 10, 2.0],
                                      part_switch_depth_m=30, part_standoff_settle_s=0,
                                      part_response=(0.0, 0.0, 0.2, 0.8, None, None))
        self.assertEqual(result["stop_reason"], "depth_guard")

    def test_midrange_uses_settled_pair_and_switches_using_shared_matcher(self):
        callback = Mock(return_value={
            "part_roi": [.50, .45, .60, .55], "damage_template": "part.jpg",
            "template_image": "settled.jpg", "whole_roi": [.25, .25, .75, .75],
            "reference_depth_m": 28.5, "lora_level": "D2",
        })
        result, matcher = self.run_sequence(
            [(1, 36), (2, 29), (3, 28.5), (4, 6.3), (5, 6.2)],
            part_tracking=None, runner_options={
                "midrange_reselect_cb": callback, "midrange_reselect_depth_m": 30.0,
            },
        )
        callback.assert_called_once()
        frame = callback.call_args.args[0]
        self.assertEqual(frame["rgb_ts"], 3)
        self.assertEqual(frame["depth_ts"], 3)
        np.testing.assert_array_equal(frame["depth_arr"], np.full((60, 80), 28.5))
        matcher.build_part_prototype.assert_called_once_with(
            "settled.jpg", [.50, .45, .60, .55], [.25, .25, .75, .75],
        )
        self.assertEqual(result["trace"][1]["midrange_reselect"], "triggered_switched")
        self.assertEqual(result["trace"][1]["cmd_body"], [0.0] * 4)
        self.assertEqual(result["stop_reason"], "range_confirmed")
        self.assertEqual(result["midrange_reselect"]["status"], "triggered_switched")
        self.assertEqual(result["part_tracking"]["reference_depth_m"], 28.5)
        self.assertEqual([row["tracking_stage"] for row in result["trace"]], ["whole", "whole", "part", "part"])

    def test_midrange_confirmed_d0_finishes_whole_target_approach(self):
        callback = Mock(return_value={"lora_level": "D0"})
        result, matcher = self.run_sequence(
            [(1, 29), (2, 28), (3, 6.3), (4, 6.1)],
            part_tracking=None, runner_options={
                "midrange_reselect_cb": callback, "midrange_reselect_depth_m": 30.0,
            },
        )
        callback.assert_called_once()
        matcher.build_part_prototype.assert_not_called()
        self.assertIsNone(result["part_tracking"])
        self.assertEqual(result["stop_reason"], "range_confirmed")
        self.assertEqual(result["midrange_reselect"]["status"], "confirmed_d0")
        self.assertEqual([row["tracking_stage"] for row in result["trace"]], ["whole"] * 3)

    def test_midrange_reselection_yields_to_depth_guard(self):
        callback = Mock()
        result, _ = self.run_sequence(
            [(1, 29)], guards=[2.0], part_tracking=None, runner_options={
                "midrange_reselect_cb": callback, "midrange_reselect_depth_m": 30.0,
            },
        )
        callback.assert_not_called()
        self.assertEqual(result["stop_reason"], "depth_guard")


if __name__ == "__main__":
    unittest.main()
