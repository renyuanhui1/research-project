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

    def test_spatial_gate_masks_a_stronger_same_depth_neighbor(self):
        matcher = servo.SharedDinoMatcher.__new__(servo.SharedDinoMatcher)
        matcher.device, matcher.grid = "cpu", 5
        matcher.image_size = 70
        matcher.mean = matcher.std = None
        matcher.zm, matcher.zs = torch.zeros(2), torch.ones(2)
        matcher.softmax_temp, matcher.mass_thresh, matcher.mass_sharpness = 0.005, 0.5, 15.0
        coords = torch.linspace(-1, 1, 5)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        matcher.patch_xy = torch.stack([xx.ravel(), yy.ravel()], dim=-1)
        tokens = torch.tensor([[-1.0, 0.0]]).repeat(25, 1)
        tokens[12] = torch.tensor([0.8, 0.6])
        tokens[24] = torch.tensor([1.0, 0.0])
        matcher.dino = Mock()
        matcher.dino.forward_features.return_value = {"x_norm_patchtokens": tokens[None]}
        rgb = np.zeros((70, 70, 3), np.uint8)
        proto = torch.tensor([1.0, 0.0])
        depth = dict(depth_arr=np.full((70, 70), 70.0), max_depth_m=82)
        with patch.object(servo, "to_input_tensor"):
            gated = matcher.query(rgb, proto, spatial_center=(0, 0), spatial_radius=0.55, **depth)
            ungated = matcher.query(rgb, proto, **depth)
            sparse = matcher.query(rgb, proto, spatial_center=(0, 0), spatial_radius=0.01, **depth)

        self.assertEqual(gated[:2], (0, 0))
        self.assertEqual(gated[4][-1, -1], -1)
        self.assertEqual(ungated[:2], (1, 1))
        np.testing.assert_array_equal(sparse[4], ungated[4])

    def test_frame_buffer_prefers_latest_exact_pair_and_supports_skew(self):
        frames = servo.ServoFrameBuffer(None, None, "part")
        for ts in (100, 200, 300):
            frames._push(frames._rgb_cache, {"time_stamp": ts})
        for ts in (100, 200, 290):
            frames._push(frames._depth_cache, {"time_stamp": ts})
        pair = asyncio.run(frames.next_pair(-1, max_skew_ns=20))
        self.assertEqual((pair[0], pair[2]), (200, 200))
        pair = asyncio.run(frames.next_pair(200, timeout_s=0.2, max_skew_ns=20))
        self.assertEqual((pair[0], pair[2]), (300, 290))

    def run_sequence(self, observations, *, guards=None, part_response=None, query_responses=None,
                     runner_options=None, **overrides):
        drone = Mock()
        drone.get_ground_truth_kinematics.return_value = {
            "pose": {"position": {"x": 0, "y": 0, "z": -15}, "orientation": {"w": 1, "x": 0, "y": 0, "z": 0}},
        }
        drone.move_by_velocity_body_frame_async = AsyncMock()
        matcher = Mock()
        matcher.build_prototype.return_value = ("whole", 20)
        matcher.build_part_prototype.return_value = ("part", 4, 0.4)
        matcher.query.return_value = (0.0, 0.0, 0.2, 0.8, None)
        matcher.query.side_effect = query_responses
        pairs = []
        for rgb_ts, (depth_ts, dist) in enumerate(observations, 1):
            pairs.append((rgb_ts, None, depth_ts, np.full((60, 80), dist, dtype=np.float32)))
        clock = [0.0]
        sequence = iter(pairs)

        async def next_pair(*args, **kwargs):
            clock[0] += 1.0
            return next(sequence, None)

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

    def test_far_depth_jump_holds_and_relaxes_after_two_misses(self):
        result, matcher = self.run_sequence(
            [(1, 71), (2, 87), (3, 88), (4, 90), (5, 91)],
            part_tracking=None, depth_gate_margin_m=12, ema_alpha_depth=0.5,
        )
        gates = [call.kwargs["max_depth_m"] for call in matcher.query.call_args_list]
        self.assertEqual(gates, [83, 83, 83, None, 102])
        self.assertEqual([row["depth_m"] for row in result["trace"]], [71, None, None, 90, 90.5])
        for row in result["trace"][1:3]:
            self.assertEqual(row["cmd_body"], [0.0] * 4)
        self.assertIsNone(result["trace"][0]["frame_age_s"])

    def test_depth_gate_keeps_a_thin_foreground_near_the_match(self):
        thin_target = np.full((60, 80), 190.0, np.float32)
        thin_target[29:32, 48:51] = 73.0
        result, _ = self.run_sequence(
            [(1, 71), (2, thin_target)], part_tracking=None,
            depth_gate_margin_m=12, ema_alpha_depth=1.0,
        )
        self.assertEqual([row["depth_m"] for row in result["trace"]], [71.0, 73.0])

    def test_first_match_does_not_widen_template_depth_gate(self):
        first = np.full((60, 80), 58.0, np.float32)
        first[25:35, 35:45] = 50.0
        result, matcher = self.run_sequence(
            [(1, first), (2, 63)], part_tracking=None, depth_gate_margin_m=12,
            query_responses=[(0.3, 0, 0.2, 0.8, None)] * 2,
        )
        self.assertEqual([call.kwargs["max_depth_m"] for call in matcher.query.call_args_list], [62, 62])
        self.assertEqual([row["depth_m"] for row in result["trace"]], [58, None])

    def test_whole_anchor_moves_with_lock_and_relaxes_after_two_low_peaks(self):
        _, matcher = self.run_sequence(
            [(i, 71) for i in range(1, 6)], part_tracking=None,
            template_roi=[0.25, 0.35, 0.45, 0.55],
            query_responses=[
                (-0.2, 0.2, 0.2, 0.8, None),
                (0.7, 0.1, 0.2, 0.1, None),
                (0.7, 0.1, 0.2, 0.1, None),
                (0.7, 0.1, 0.2, 0.8, None),
                (0.7, 0.1, 0.2, 0.8, None),
            ],
        )
        kwargs = [call.kwargs for call in matcher.query.call_args_list]
        np.testing.assert_allclose(kwargs[0]["spatial_center"], (-0.3, -0.1))
        self.assertEqual(kwargs[0]["spatial_radius"], 0.50)
        self.assertEqual(kwargs[1]["spatial_radius"], 0.40)
        self.assertEqual(kwargs[1]["spatial_center"], (-0.2, 0.2))
        self.assertEqual(kwargs[2]["spatial_center"], (-0.2, 0.2))
        self.assertNotIn("spatial_center", kwargs[3])
        self.assertEqual(kwargs[4]["spatial_center"], (0.7, 0.1))

    def test_part_window_follows_raw_lock_and_widens_after_peak_drop(self):
        result, _ = self.run_sequence(
            [(1, 10), (2, 10), (3, 10), (4, np.nan), (5, 10), (6, 10), (7, 10)],
            ema_alpha_xy=0.1,
            query_responses=[
                (0, 0, 0.2, 0.8, None),
                (0, 0, 0.2, 0.8, None),
                (0, 0, 0.2, 0.8, None),
                (0.5, 0, 0.2, 0.8, None),
                (0, 0, 0.2, 0.49, None),
                (-0.5, 0.4, 0.2, 0.81, None),
                (0, 0, 0.2, 0.8, None),
            ],
        )
        lost_depth, low_peak, recovered, local = result["trace"][3:7]
        self.assertTrue(lost_depth["locked"])
        self.assertIsNone(lost_depth["raw_depth_m"])
        self.assertAlmostEqual(lost_depth["cx"], 0.02)
        u0, _, u1, _ = low_peak["part_search_roi"]
        self.assertAlmostEqual((u0 + u1) / 2, 0.6, delta=0.01)
        self.assertFalse(low_peak["locked"])
        self.assertEqual(low_peak["cmd_body"], [0.0] * 4)
        self.assertEqual(recovered["part_search_roi"], [0, 0, 1, 1])
        self.assertTrue(recovered["locked"])
        self.assertEqual(recovered["cmd_body"], [0.0] * 4)
        self.assertIsNone(recovered["depth_m"])
        np.testing.assert_allclose(local["part_search_roi"], [0.05, 0.50, 0.45, 0.90], atol=0.01)
        self.assertEqual(local["depth_m"], 10)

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
