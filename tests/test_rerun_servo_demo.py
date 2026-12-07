import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
import rerun.blueprint as rrb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from coordination import visual_servo as servo
from visualization import rerun_servo_demo as demo


def _make_fake_raw_msg(rgb: np.ndarray, *, time_stamp: int) -> dict[str, object]:
    raw = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = raw.shape[:2]
    return {
        "time_stamp": time_stamp,
        "width": w,
        "height": h,
        "encoding": "rgb8",
        "data": raw.tobytes(),
        "pos_x": 0.0,
        "pos_y": 0.0,
        "pos_z": -30.0,
        "rot_w": 1.0,
        "rot_x": 0.0,
        "rot_y": 0.0,
        "rot_z": 0.0,
    }


class RerunServoDemoTests(unittest.TestCase):
    def test_build_servo_replay_blueprint_is_valid(self):
        bp = demo.build_servo_replay_blueprint(target_label="Building_112")
        self.assertIsInstance(bp, rrb.Blueprint)

    def test_make_template_card_and_render_dino_and_chase_views(self):
        r1 = np.full((360, 640, 3), 40, dtype=np.uint8)
        r1[120:240, 220:420] = (90, 140, 200)
        part_crop = np.full((120, 140, 3), 180, dtype=np.uint8)

        c1 = demo.make_template_card(
            stage="whole",
            title="Building_112 · Stage 1",
            subtitle="whole test",
            round1_rgb=r1,
            whole_roi=[0.3, 0.3, 0.7, 0.7],
            part_roi=[0.45, 0.45, 0.55, 0.55],
        )
        c2 = demo.make_template_card(
            stage="part",
            title="Building_112 · Stage 2",
            subtitle="part test",
            round1_rgb=r1,
            whole_roi=[0.3, 0.3, 0.7, 0.7],
            part_roi=[0.45, 0.45, 0.55, 0.55],
            part_crop_rgb=part_crop,
        )
        self.assertEqual(c1.shape, (demo.VIEW_H, demo.VIEW_W, 3))
        self.assertEqual(c2.shape, (demo.VIEW_H, demo.VIEW_W, 3))
        self.assertFalse(np.array_equal(c1, c2))

        sim_2d = np.full((32, 32), -1.0, dtype=np.float32)
        sim_2d[10:20, 12:22] = 0.72
        overlay = {
            "tracking_stage": "part",
            "phase_cn": "视觉抵近",
            "step": 42,
            "t_s": 18.4,
            "peak": 0.72,
            "cx": 0.1,
            "cy": -0.2,
            "raw_cx": 0.12,
            "raw_cy": -0.18,
            "search_roi": [0.35, 0.35, 0.65, 0.65],
            "eff_depth_m": 22.5,
            "raw_depth_m": 24.0,
            "locked": True,
            "standoff_hold": False,
            "alt_m": 32.0,
            "cmd_fwd": 1.1,
            "cmd_right": -0.1,
            "cmd_down": 0.3,
            "cmd_yaw": 0.05,
        }
        views = demo.render_dino_views(r1, sim_2d, overlay)
        self.assertEqual(views["front_rgb"].shape, (demo.VIEW_H, demo.VIEW_W, 3))
        self.assertEqual(views["heatmap_rgb"].shape, (demo.VIEW_H, demo.VIEW_W, 3))
        self.assertEqual(views["heat_meta"]["valid_patches"], 100)
        self.assertIsNotNone(views["search_box_xyxy"])
        self.assertEqual(len(views["filtered_px"]), 2)

        chase = demo.render_chase_view(r1, overlay)
        self.assertEqual(chase.shape, (demo.VIEW_H, demo.VIEW_W, 3))

    def test_composite_template_pip_all_corners_and_stage_states(self):
        base = np.full((demo.VIEW_H, demo.VIEW_W, 3), 64, dtype=np.uint8)
        tpl = np.full((120, 140, 3), (40, 190, 230), dtype=np.uint8)
        rendered_by_corner = {}
        for corner in ("top_right", "bottom_right", "top_left", "bottom_left"):
            out = demo.composite_template_pip(
                base,
                tpl,
                stage="whole",
                subtitle="D<=30m 切部位",
                just_switched=False,
                corner=corner,
            )
            self.assertEqual(out.shape, base.shape)
            rendered_by_corner[corner] = out

        # Top-right vs bottom-left only modify their respective quadrants
        self.assertTrue(np.array_equal(rendered_by_corner["top_right"][-60:, :60], base[-60:, :60]))
        self.assertFalse(np.array_equal(rendered_by_corner["top_right"][:60, -60:], base[:60, -60:]))
        self.assertTrue(np.array_equal(rendered_by_corner["bottom_left"][:60, -60:], base[:60, -60:]))
        self.assertFalse(np.array_equal(rendered_by_corner["bottom_left"][-60:, :60], base[-60:, :60:]))

        s2 = demo.composite_template_pip(base, tpl, stage="part", subtitle="roof (D2)", just_switched=False, corner="top_right")
        sw = demo.composite_template_pip(base, tpl, stage="part", subtitle="roof (D2)", just_switched=True, corner="top_right")
        self.assertFalse(np.array_equal(rendered_by_corner["top_right"], s2))
        self.assertFalse(np.array_equal(s2, sw))

        with self.assertRaises(ValueError):
            demo.composite_template_pip(base, tpl, stage="whole", corner="center")

        sim_2d = np.full((32, 32), -1.0, dtype=np.float32)
        sim_2d[8:16, 8:16] = 0.8
        views = demo.render_dino_views(
            base,
            sim_2d,
            {"tracking_stage": "part", "step": 10, "t_s": 5.0, "peak": 0.8, "locked": True},
            active_template_rgb=tpl,
            template_subtitle="roof (D2)",
            just_switched=True,
            pip_corner="bottom_right",
        )
        self.assertEqual(views["front_rgb"].shape, (demo.VIEW_H, demo.VIEW_W, 3))

    def test_project_front_depth_cloud_and_tune_demo_runtime_scene(self):
        rgb = np.full((60, 80, 3), 120, dtype=np.uint8)
        depth = np.full((60, 80), 20.0, dtype=np.float32)
        cam_rot = np.eye(3, dtype=np.float64)  # facing North (+X NED), horizontal
        pts_enu, cols = demo.project_front_depth_cloud(
            rgb=rgb,
            depth_arr=depth,
            cam_pos_ned=[10.0, 20.0, -30.0],
            cam_rot=cam_rot,
            fov_deg=90.0,
            stride=4,
        )
        self.assertEqual(pts_enu.shape, (15 * 20, 3))
        self.assertEqual(cols.shape, (15 * 20, 3))
        # Center points look +North (ENU +Y) around 20 + 20? No, N=10+20=30, E=20, Up=30.
        self.assertTrue(float(pts_enu[:, 1].mean()) > 25.0)
        self.assertAlmostEqual(float(pts_enu[:, 2].mean()), 30.0, delta=1.0)

        scene = {
            "actors": [
                {
                    "robot-config": {
                        "sensors": [
                            {
                                "id": "Chase",
                                "capture-interval": 0.033,
                                "capture-settings": [
                                    {"image-type": 0, "width": 1920, "height": 1080, "streaming-enabled": False}
                                ],
                            },
                            {
                                "id": "FrontCamera",
                                "capture-interval": 0.033,
                                "capture-settings": [
                                    {"image-type": 0, "width": 1920, "height": 1080, "streaming-enabled": True},
                                    {"image-type": 2, "width": 640, "height": 360, "streaming-enabled": False},
                                ],
                            },
                        ]
                    }
                }
            ]
        }
        tuned = demo.tune_demo_runtime_scene(scene)
        sensors = tuned["actors"][0]["robot-config"]["sensors"]
        self.assertAlmostEqual(sensors[0]["capture-interval"], 0.0667, places=4)
        self.assertAlmostEqual(sensors[1]["capture-interval"], 0.0667, places=4)
        self.assertTrue(sensors[0]["capture-settings"][0]["streaming-enabled"])
        self.assertTrue(sensors[0]["capture-settings"][0]["capture-enabled"])
        self.assertEqual((sensors[0]["capture-settings"][0]["width"], sensors[0]["capture-settings"][0]["height"]), (1280, 720))
        self.assertEqual((sensors[1]["capture-settings"][0]["width"], sensors[1]["capture-settings"][0]["height"]), (1280, 720))
        self.assertTrue(sensors[1]["capture-settings"][1]["streaming-enabled"])
        self.assertEqual((sensors[1]["capture-settings"][1]["width"], sensors[1]["capture-settings"][1]["height"]), (640, 360))

    def test_verify_demo_start_alignment_handles_720p_against_1080p_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl = np.full((1080, 1920, 3), 35, dtype=np.uint8)
            cv2.rectangle(tpl, (700, 420), (1220, 820), (190, 160, 90), -1)
            cv2.circle(tpl, (960, 620), 110, (45, 90, 210), 10)
            cv2.line(tpl, (740, 460), (1180, 780), (235, 235, 235), 8)
            live_720p = cv2.resize(tpl, (1280, 720), interpolation=cv2.INTER_AREA)

            tpl_path = root / "round1_1080p.jpg"
            live_path = root / "round1_720p.jpg"
            cv2.imwrite(str(tpl_path), tpl)
            cv2.imwrite(str(live_path), live_720p)

            res = demo._verify_demo_start_alignment(
                tpl_path,
                {"jpg_path": str(live_path)},
                [0.35, 0.38, 0.65, 0.78],
            )
            self.assertTrue(res["passed"])
            self.assertGreater(res["whole_roi_correlation"], 0.9)
            self.assertEqual(res["reference_wh"], [1920, 1080])
            self.assertEqual(res["live_wh"], [1280, 720])

    def test_rerun_servo_recorder_decoupled_high_fps_stream_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            rrd_path = Path(tmp) / "decoupled_stream.rrd"
            rec = demo.RerunServoRecorder(rrd_path, target_label="Building_112")
            try:
                r1_rgb = np.full((180, 320, 3), 65, dtype=np.uint8)
                rec.log_static_context(
                    round1_rgb=r1_rgb,
                    whole_roi=[0.35, 0.4, 0.65, 0.75],
                    part_roi=[0.46, 0.48, 0.54, 0.56],
                )
                subscriptions: dict[str, object] = {}
                fake_client = Mock()
                fake_client.subscribe.side_effect = lambda topic, cb: subscriptions.setdefault(topic, cb)
                fake_drone = SimpleNamespace(
                    sensors={
                        "FrontCamera": {"scene_camera": "Drone1/FrontCamera/scene_camera"},
                        "Chase": {"scene_camera": "Drone1/Chase/scene_camera"},
                    }
                )
                rec.attach_streams(fake_client, fake_drone)
                rec.start_stream_recording(poll_hz=100.0)
                try:
                    sim = np.full((32, 32), -1.0, dtype=np.float32)
                    sim[8:24, 8:24] = 0.7
                    depth = np.full((90, 160), 35.0, dtype=np.float32)
                    for idx in range(6):
                        front_frame = np.full((180, 320, 3), 40 + idx * 15, dtype=np.uint8)
                        chase_frame = np.full((180, 320, 3), 50 + idx * 15, dtype=np.uint8)
                        subscriptions["Drone1/FrontCamera/scene_camera"](
                            "Drone1/FrontCamera/scene_camera", _make_fake_raw_msg(front_frame, time_stamp=1000 + idx * 100)
                        )
                        subscriptions["Drone1/Chase/scene_camera"](
                            "Drone1/Chase/scene_camera", _make_fake_raw_msg(chase_frame, time_stamp=2000 + idx * 100)
                        )
                        if idx in (1, 4):
                            rec.set_servo_overlay(
                                "Building_112",
                                {
                                    "step": 0 if idx == 1 else 1,
                                    "t_s": 0.1 * (idx + 1),
                                    "tracking_stage": "whole",
                                    "phase_cn": "视觉抵近",
                                    "sim_2d": sim,
                                    "cx": 0.0,
                                    "cy": 0.0,
                                    "peak": 0.7,
                                    "depth_m": 35.0,
                                    "eff_depth_m": 35.0,
                                    "alt_m": 45.0,
                                    "pose_ned": [660.0, 620.0, -45.0, 2.0],
                                    "locked": True,
                                    "rgb": front_frame,
                                    "depth_arr": depth,
                                },
                            )
                        time.sleep(0.03)
                    time.sleep(0.05)
                finally:
                    rec.stop_stream_recording()

                metrics = rec.metrics()
            finally:
                rec.close()

            self.assertEqual(metrics["front_frames_received"], 6)
            self.assertEqual(metrics["chase_frames_received"], 6)
            self.assertEqual(metrics["steps_logged"], 2)
            self.assertGreaterEqual(metrics["front_frames_logged"], 4)
            self.assertGreaterEqual(metrics["chase_frames_logged"], 4)
            self.assertTrue(rrd_path.is_file())
            self.assertGreater(rrd_path.stat().st_size, 5000)

    def test_prepare_demo_template_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r1_path = root / "round1_far.jpg"
            dmg_path = root / "damage_template.jpg"
            cv2.imwrite(str(r1_path), np.zeros((180, 320, 3), np.uint8))
            cv2.imwrite(str(dmg_path), np.zeros((64, 64, 3), np.uint8))
            sel_dir = root / "selector_round1"
            sel_dir.mkdir(parents=True)
            meta_path = sel_dir / "selector_metadata.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "roi_source": "lora_27b",
                        "image_path": str(r1_path),
                        "whole_target_roi_norm": [0.4, 0.45, 0.6, 0.75],
                        "damage_roi_norm": [0.47, 0.49, 0.53, 0.55],
                        "damage_template_path": str(dmg_path),
                        "has_suspected_damage": True,
                        "crop_source": "gdino_t025",
                        "located_part": "damaged roof section",
                        "lora_level": "D2",
                    }
                ),
                encoding="utf-8",
            )
            trace_dir = root / "preset_recheck"
            trace_dir.mkdir(parents=True)
            (trace_dir / "servo_trace.json").write_text(
                json.dumps({"part_tracking": {"reference_depth_m": 79.45}}), encoding="utf-8"
            )
            img, servo_input, meta = demo._prepare_demo_template(
                roi_source="cached",
                mission_cfg={"scene_config": "configs/simulation/scene_coastal_harbor.jsonc", "servo_defaults": {}},
                tgt={"target_id": "Building_112", "focus_part_request": "roof"},
                view_name="direct",
                r1_cap={"depth_arr": np.full((60, 80), 80.0, np.float32)},
                out_dir=root / "out",
                selector_metadata_path=meta_path,
            )
            self.assertEqual(img, r1_path)
            self.assertEqual(servo_input["template_roi"], [0.4, 0.45, 0.6, 0.75])
            self.assertAlmostEqual(servo_input["part_tracking"]["reference_depth_m"], 79.45)
            self.assertEqual(meta["lora_level"], "D2")

    def test_rerun_servo_recorder_saves_rrd_with_stage_switch_and_dual_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            rrd_path = Path(tmp) / "test_servo.rrd"
            rec = demo.RerunServoRecorder(rrd_path, target_label="Building_112")
            try:
                r1_rgb = np.full((180, 320, 3), 65, dtype=np.uint8)
                dmg_crop = np.full((80, 80, 3), 180, dtype=np.uint8)
                rec.log_static_context(
                    round1_rgb=r1_rgb,
                    whole_roi=[0.35, 0.4, 0.65, 0.75],
                    part_roi=[0.46, 0.48, 0.54, 0.56],
                    part_crop_rgb=dmg_crop,
                    located_part="damaged roof section",
                    lora_level="D2",
                    switch_depth_m=30.0,
                    stop_dist_m=8.0,
                    start_pos_ned=[677.0, 594.0, -71.5],
                    gt_part_center_ue=[642.5, 648.3, 26.5],
                    cloud_pts_enu=np.array([[648.0, 642.0, 26.5]], dtype=np.float32),
                    cloud_colors_rgb=np.array([[200, 120, 90]], dtype=np.uint8),
                    reference_depth_m=79.5,
                )

                subscriptions: dict[str, object] = {}
                fake_client = Mock()
                fake_client.subscribe.side_effect = lambda topic, cb: subscriptions.setdefault(topic, cb)
                fake_drone = SimpleNamespace(
                    sensors={
                        "FrontCamera": {"scene_camera": "Drone1/FrontCamera/scene_camera"},
                        "Chase": {"scene_camera": "Drone1/Chase/scene_camera"},
                    }
                )
                heard_front = []
                rec.set_front_listener("Building_112", lambda msg: heard_front.append(msg["time_stamp"]))
                rec.attach_streams(fake_client, fake_drone)
                subscriptions["Drone1/FrontCamera/scene_camera"](
                    "Drone1/FrontCamera/scene_camera", _make_fake_raw_msg(r1_rgb, time_stamp=100)
                )
                subscriptions["Drone1/Chase/scene_camera"](
                    "Drone1/Chase/scene_camera", _make_fake_raw_msg(r1_rgb, time_stamp=101)
                )
                self.assertEqual(heard_front, [100])

                sim_whole = np.full((32, 32), -1.0, dtype=np.float32)
                sim_whole[8:24, 8:24] = 0.62
                depth = np.full((90, 160), 42.0, dtype=np.float32)

                for step, (stage, d_m, t_s) in enumerate(
                    [("whole", 42.0, 1.0), ("whole", 31.0, 2.0), ("part", 28.0, 3.0), ("part", 9.0, 4.0)]
                ):
                    if step == 2:
                        rec.on_stage_switch(
                            "Building_112",
                            {"step": step, "t_s": 2.5, "stage": "part", "depth_m": 29.1, "pose_ned": [655.0, 630.0, -45.0]},
                        )
                    rec.set_servo_overlay(
                        "Building_112",
                        {
                            "step": step,
                            "t_s": t_s,
                            "tracking_stage": stage,
                            "phase_cn": "视觉抵近",
                            "sim_2d": sim_whole,
                            "cx": 0.02,
                            "cy": -0.05,
                            "raw_cx": 0.03,
                            "raw_cy": -0.04,
                            "search_roi": [0.35, 0.35, 0.65, 0.65],
                            "peak": 0.74,
                            "depth_m": d_m,
                            "raw_depth_m": d_m + 1.0,
                            "guard_depth_m": d_m - 1.5,
                            "eff_depth_m": d_m - 1.5,
                            "stop_dist_m": 8.0,
                            "alt_m": 40.0 - step * 3.0,
                            "pose_ned": [670.0 - step * 4.0, 610.0 + step * 5.0, -(40.0 - step * 3.0), 2.1],
                            "cmd_fwd": 1.2,
                            "cmd_right": 0.0,
                            "cmd_down": 0.4,
                            "cmd_yaw": -0.02,
                            "cbf_intervention": 0.12,
                            "locked": True,
                            "rgb": r1_rgb,
                            "depth_arr": depth,
                        },
                    )
                rec.set_servo_overlay("Building_112", None)
                rec.log_final_closeup(r1_rgb, label="dist=11.0m, clear=True")
                metrics = rec.metrics()
            finally:
                rec.close()

            self.assertTrue(rrd_path.is_file())
            self.assertGreater(rrd_path.stat().st_size, 5000)
            self.assertEqual(metrics["steps_logged"], 4)
            self.assertEqual(metrics["front_frames_received"], 1)
            self.assertEqual(metrics["chase_frames_received"], 1)
            self.assertTrue(metrics["stage_switched"])

    def test_visual_servo_emits_telemetry_and_stage_switch_to_rerun_recorder(self):
        with tempfile.TemporaryDirectory() as tmp:
            rrd_path = Path(tmp) / "servo_integration.rrd"
            r1_rgb = np.full((120, 160, 3), 70, dtype=np.uint8)
            rec = demo.RerunServoRecorder(rrd_path, target_label="part")
            rec.log_static_context(
                round1_rgb=r1_rgb,
                whole_roi=[0.2, 0.2, 0.8, 0.8],
                part_roi=[0.45, 0.45, 0.55, 0.55],
                switch_depth_m=12.0,
                stop_dist_m=6.5,
            )

            drone = Mock()
            drone.get_ground_truth_kinematics.return_value = {
                "pose": {"position": {"x": 0.0, "y": 0.0, "z": -20.0}, "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}},
            }
            drone.move_by_velocity_body_frame_async = AsyncMock()
            matcher = Mock()
            matcher.build_prototype.return_value = ("whole", 20)
            matcher.build_part_prototype.return_value = ("part", 4, 0.4)
            sim = np.full((32, 32), -1.0, dtype=np.float32)
            sim[10:22, 10:22] = 0.78
            matcher.query.return_value = (0.0, 0.0, 0.25, 0.78, sim)

            observations = [(1, 18.0), (2, 11.5), (3, 11.2), (4, 6.2), (5, 6.0)]
            pairs = [(t, None, t, np.full((60, 80), dist, dtype=np.float32)) for t, dist in observations]
            clock = [0.0]
            seq = iter(pairs)

            async def next_pair(*_args, **_kwargs):
                clock[0] += 0.5
                return next(seq, None)

            frames = Mock(next_pair=AsyncMock(side_effect=next_pair))
            try:
                with (
                    patch.object(servo, "ServoFrameBuffer", return_value=frames),
                    patch.object(servo, "decode_image", return_value=(r1_rgb, None)),
                    patch.object(servo, "decode_depth_msg", side_effect=lambda d: d),
                    patch.object(servo, "_quat_to_rot", return_value=None),
                    patch.object(servo, "_hover_zero", new_callable=AsyncMock),
                    patch.object(servo.asyncio, "sleep", new_callable=AsyncMock),
                    patch.object(servo, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0])),
                ):
                    result = asyncio.run(
                        servo.run_dino_visual_servo(
                            client=None,
                            drone=drone,
                            drone_id="Drone1",
                            target_id="part",
                            matcher=matcher,
                            template_image_path="unused",
                            servo_cfg={
                                "template_roi": [0.2, 0.2, 0.8, 0.8],
                                "part_tracking": {"part_roi": [0.45, 0.45, 0.55, 0.55], "reference_depth_m": 20.0},
                                "part_switch_depth_m": 12.0,
                                "stop_dist_m": 6.5,
                                "confirm_frames": 2,
                                "ema_alpha_depth": 1.0,
                                "evaluate_capture_quality": False,
                            },
                            collision_flags={},
                            recorder=rec,
                        )
                    )
                metrics = rec.metrics()
            finally:
                rec.close()

            self.assertEqual(result["stop_reason"], "range_confirmed")
            self.assertTrue(metrics["stage_switched"])
            self.assertEqual(metrics["steps_logged"], 5)
            self.assertTrue(rrd_path.is_file())
            self.assertGreater(rrd_path.stat().st_size, 5000)

    def test_launch_windows_ue_uses_map_and_mouse_flags_without_render_offscreen(self):
        ps_calls: list[str] = []

        def fake_run_ps(script: str, *, timeout_s: float = 20.0) -> str:
            ps_calls.append(script)
            return ""

        fake_conn = Mock()
        fake_conn.__enter__ = Mock(return_value=fake_conn)
        fake_conn.__exit__ = Mock(return_value=False)

        with (
            patch.object(demo, "_run_ps", side_effect=fake_run_ps),
            patch.object(demo.socket, "create_connection", return_value=fake_conn),
        ):
            demo.launch_windows_ue("172.21.192.1", map_name="CoastalHarbor", startup_timeout_s=5.0)

        launch_cmd = next(c for c in ps_calls if "Start-Process" in c)
        self.assertIn("/Game/CoastalHarbor/Maps/CoastalHarbor", launch_cmd)
        self.assertIn("DefaultViewportMouseCaptureMode=NoCapture", launch_cmd)
        self.assertNotIn("-RenderOffScreen", launch_cmd)

        defaults = demo.parse_args([])
        self.assertEqual(defaults.address, "172.21.192.1")
        self.assertAlmostEqual(defaults.capture_interval_s, 0.0667, places=4)
        self.assertEqual(defaults.dino_device, "auto")
        self.assertEqual(defaults.rgb_width, 1280)
        self.assertEqual(defaults.rgb_height, 720)


if __name__ == "__main__":
    unittest.main()
