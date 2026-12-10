"""Offline unit tests for src/visualization/rerun_replay.py and video clock logging."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from coordination.video_recorder import _transcode_h264_inplace  # noqa: E402
from harbor.recorder import HarborVideoRecorder  # noqa: E402
from visualization.rerun_replay import (  # noqa: E402
    _compute_video_time_offset_s,
    build_harbor_compare_rrd,
    build_harbor_entry_rrd,
    build_mission_showcase_rrd,
    build_opening_rrd,
    ned_to_enu,
    sanitize_depth_m,
)


class TestRerunReplay(unittest.TestCase):
    def test_ned_to_enu_and_sanitize_depth(self) -> None:
        self.assertEqual(ned_to_enu([10.0, 20.0, -30.0]), [20.0, 10.0, 30.0])
        self.assertEqual(ned_to_enu({"position": {"x": -5.0, "y": 8.0, "z": -12.0}}), [8.0, -5.0, 12.0])

        raw = np.array([[np.nan, 0.05, 15.5, 200.0], [1.0, np.inf, 42.0, -3.0]], dtype=np.float32)
        clean = sanitize_depth_m(raw, min_m=0.1, max_m=120.0)
        self.assertEqual(clean.dtype, np.float32)
        np.testing.assert_allclose(clean, [[0.0, 0.0, 15.5, 0.0], [1.0, 0.0, 42.0, 0.0]])

    def test_build_opening_rrd_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            flight = tmp_path / "control"
            (flight / "frames").mkdir(parents=True)
            (flight / "rviz").mkdir(parents=True)

            np.savez(
                flight / "rviz" / "rgbd-map.npz",
                points_enu_m=np.array([[0.0, 0.0, 10.0], [1.0, 1.0, 10.0]], dtype=np.float32),
                rgb=np.array([[200, 150, 100], [100, 150, 200]], dtype=np.uint8),
            )

            rows = []
            for i in range(3):
                img = np.full((64, 80, 3), 40 * (i + 1), dtype=np.uint8)
                cv2.imwrite(str(flight / "frames" / f"{i:04d}.png"), img)
                cv2.imwrite(str(flight / "frames" / f"{i:04d}-matching.png"), img)
                np.save(flight / "frames" / f"{i:04d}-depth.npy", np.full((32, 40), 40.0 - i * 10.0, dtype=np.float32))
                rows.append(
                    {
                        "step": i,
                        "time_s": 1.0 + i * 0.5,
                        "state": "ALIGN" if i < 2 else "ENTERED",
                        "pose": {"position": {"x": 10.0, "y": 20.0 + i, "z": -(60.0 - i * 15.0)}},
                        "horizontal_speed_mps": 0.2,
                        "down_speed_mps": 0.5 if i >= 1 else 0.0,
                        "error_ne_m": [0.4 - i * 0.1, 0.2],
                        "image": f"frames/{i:04d}.png",
                        "diagnostic": f"frames/{i:04d}-matching.png",
                        "depth": f"frames/{i:04d}-depth.npy",
                        "entry": {"roof_remaining_m": 10.0 - i * 9.0, "minimum_center_floor_range_m": 25.0 - i * 5.0},
                    }
                )
            (flight / "signals.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            cv2.imwrite(str(flight / "interior-observation.png"), np.full((64, 80, 3), 180, dtype=np.uint8))

            out_rrd = tmp_path / "opening.rrd"
            res = build_opening_rrd(flight, out_rrd)
            self.assertTrue(out_rrd.exists())
            self.assertEqual(res["frames"], 3)
            self.assertGreater(res["size_bytes"], 1000)
            self.assertTrue(res["has_map"])
            self.assertTrue(res["has_interior"])
            self.assertEqual(res["altitude_range_m"], [30.0, 60.0])

    def test_build_harbor_compare_rrd_with_pose_dob_and_clock(self) -> None:
        def make_run(root: Path, *, controller: str, final_alt: float, succeeded: bool,
                     stop_reason: str, video_height: int) -> None:
            tdir = root / "Building_098"
            tdir.mkdir(parents=True)
            video_path = tdir / "indoor_entry.mp4"
            video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, video_height))
            try:
                self.assertTrue(video.isOpened())
                video.write(np.full((video_height, 1280, 3), 80, dtype=np.uint8))
            finally:
                video.release()
            self.assertTrue(_transcode_h264_inplace(video_path))
            cv2.imwrite(str(tdir / "nadir_overview.jpg"), np.full((60, 80, 3), 120, dtype=np.uint8))
            cv2.imwrite(str(tdir / "nadir_breach_overlay.jpg"), np.full((60, 80, 3), 150, dtype=np.uint8))
            np.savez(tdir / "nadir_overview.npz", depth_m=np.full((30, 40), 20.0, dtype=np.float16))
            if succeeded:
                cv2.imwrite(str(tdir / "interior_forward.jpg"), np.full((60, 80, 3), 200, dtype=np.uint8))

            summary = {
                "controller": controller,
                "wind_ned_mps": [0.0, 18.0, 0.0],
                "targets": [
                    {
                        "target_id": "Building_098",
                        "nadir_capture": {
                            "cam_pos_ned": [-773.8, -90.8, -34.0],
                            "cam_rot_wxyz": [0.7071, 0.0, -0.7071, 0.0],
                            "drone_pos_ned": [-773.5, -90.5, -34.3],
                        },
                        "entry": {
                            "video": {
                                "start_wall_s": 1000.0,
                                "first_frame_wall_s": 1000.2,
                            }
                        },
                    }
                ],
            }
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            trace = {
                "controller": controller,
                "stop_reason": stop_reason,
                "succeeded": succeeded,
                "start_wall_s": 1003.7,
                "final_alt_m": final_alt,
                "final_pose_ned": [-774.0, -80.0 if not succeeded else -94.0, -final_alt],
                "trace": [
                    {
                        "step": i,
                        "t_s": i * 0.5,
                        "wall_s": 1003.7 + i * 0.5,
                        "pose_ned": [
                            -773.5 - i * 0.1,
                            -90.5 + (i * 2.0 if not succeeded else -i * 0.5),
                            -(34.0 - (i * 10.0 if succeeded else 0.0)),
                            0.0,
                        ],
                        "phase": "align" if i == 0 else "descend",
                        "alt_m": 34.0 - (i * 10.0 if succeeded else 0.0),
                        "detected": True,
                        "err_horiz_m": 4.0 - (i * 1.5 if succeeded else -0.5),
                        "cmd_body": [0.1, -0.8, 0.2 if succeeded else 0.0],
                        "cbf_intervention": 0.9 if controller == "cbf_qp" else None,
                        "dob_est_ned": [0.0, 0.3 * (i + 1), -0.02] if controller == "cbf_qp" else None,
                    }
                    for i in range(3)
                ],
            }
            (tdir / "opening_servo_trace.json").write_text(json.dumps(trace), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            base_dir = tmp_path / "baseline"
            meth_dir = tmp_path / "dob_cbf"
            make_run(base_dir, controller="baseline_p", final_alt=34.5, succeeded=False,
                     stop_reason="opening_lost", video_height=416)
            make_run(meth_dir, controller="cbf_qp", final_alt=6.0, succeeded=True,
                     stop_reason="interior_reached", video_height=360)

            out_rrd = tmp_path / "compare.rrd"
            res = build_harbor_compare_rrd(base_dir, meth_dir, out_rrd)
            self.assertTrue(out_rrd.exists())
            self.assertEqual(res["target_id"], "Building_098")
            self.assertEqual(res["baseline_steps"], 3)
            self.assertEqual(res["method_steps"], 3)
            self.assertTrue(res["has_videos"])
            self.assertTrue(res["has_point_cloud"])
            self.assertTrue(res["has_pose_traj"])
            self.assertTrue(res["has_dob_series"])
            self.assertAlmostEqual(res["video_time_offsets_s"]["method"], -3.5, places=2)
            self.assertGreater(res["size_bytes"], 1000)

    def test_video_clock_offset_and_recorder_timestamps(self) -> None:
        self.assertAlmostEqual(
            _compute_video_time_offset_s(
                {"entry": {"video": {"first_frame_wall_s": 100.5}}},
                {"start_wall_s": 104.0},
            ),
            -3.5,
            places=3,
        )
        self.assertEqual(_compute_video_time_offset_s({}, {"trace": []}), 0.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp4 = root / "Building_098" / "indoor_entry.mp4"
            rec = HarborVideoRecorder(mp4, fps=10, record_frame_times=True)
            rec.ingest_frame_bgr("front", np.zeros((60, 80, 3), dtype=np.uint8), timestamp=1)
            rec._recording_live = True
            rec.start()
            time.sleep(0.25)
            info = rec.stop()
            self.assertGreater(info["frames"], 0)
            self.assertTrue(info["h264_transcoded"])
            self.assertIsNotNone(info["start_wall_s"])
            self.assertIsNotNone(info["first_frame_wall_s"])
            self.assertGreaterEqual(info["first_frame_wall_s"], info["start_wall_s"] - 0.05)
            self.assertEqual(len(info["frame_wall_s"]), info["frames"])
            self.assertEqual(info["frame_wall_s"][0], info["first_frame_wall_s"])
            self.assertEqual(len(info["frame_monotonic_s"]), info["frames"])
            self.assertEqual(sorted(info["frame_monotonic_s"]), info["frame_monotonic_s"])
            capture = cv2.VideoCapture(str(mp4))
            try:
                ok, frame = capture.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (400, 1280, 3))
            finally:
                capture.release()

            summary = {"targets": [{"target_id": "Building_098", "entry": {"video": info}}]}
            (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            out_rrd = root / "entry.rrd"
            replay = build_harbor_entry_rrd(root, out_rrd)
            self.assertGreater(out_rrd.stat().st_size, mp4.stat().st_size)
            self.assertEqual(replay["timing_source"], "monotonic")
            self.assertAlmostEqual(replay["playback_duration_s"],
                                   info["frame_monotonic_s"][-1] - info["frame_monotonic_s"][0], delta=0.001)

    def test_harbor_video_renders_minimal_public_hud_and_front_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rec = HarborVideoRecorder(Path(td) / "clean.mp4", title="海港 · 部件抵近巡检", encode_h264=False)
            try:
                rec.set_status("SECRET_ID_999", "高空斜视抵近")
                rec.set_altitude(74.8)
                base_with_no_badge = rec._compose_frame()
                self.assertEqual(base_with_no_badge.shape, (400, 1280, 3))
                # Internal badges must remain hidden (zero pixel change).
                rec.set_badge("B:预设直飞")
                np.testing.assert_array_equal(rec._compose_frame(), base_with_no_badge)

                # Altitude updates change ONLY the 40 px header bar (right side).
                rec.set_altitude(29.5)
                alt_updated = rec._compose_frame()
                np.testing.assert_array_equal(alt_updated[40:], base_with_no_badge[40:])
                self.assertFalse(np.array_equal(alt_updated[:40, 1000:], base_with_no_badge[:40, 1000:]))

                chase = np.full((360, 640, 3), (30, 75, 120), dtype=np.uint8)
                front = np.full_like(chase, 80)
                rec.ingest_frame_bgr("chase", chase)
                rec.ingest_frame_bgr("front", front)
                rec.set_line_overlay({"has_roof_damage": False})
                clean_full = rec._compose_frame()
                clean = clean_full[40:]

                rec.set_line_overlay({"has_roof_damage": True, "damage_u_start": 0.25, "damage_u_end": 0.75})
                line_frame = rec._compose_frame()[40:]
                span = np.zeros(clean.shape[:2], dtype=bool)
                span[19:342, 799:1122] = True
                np.testing.assert_array_equal(line_frame[~span], clean[~span])
                np.testing.assert_array_equal(line_frame[20, 800], [40, 80, 255])
                np.testing.assert_array_equal(line_frame[340, 1120], [40, 80, 255])
                np.testing.assert_array_equal(line_frame[180, 960], clean[180, 960])
                rec.set_line_overlay({
                    "has_roof_damage": True, "damage_u_start": 0.25, "damage_u_end": 0.75,
                    "damage_bboxes_norm": [[0.25, 0.30, 0.75, 0.70]],
                })
                tight_frame = rec._compose_frame()[40:]
                np.testing.assert_array_equal(tight_frame[20, 800], clean[20, 800])
                np.testing.assert_array_equal(tight_frame[108, 800], [40, 80, 255])
                np.testing.assert_array_equal(tight_frame[252, 1120], [40, 80, 255])
                dmask = np.zeros((18, 32), dtype=bool)
                dmask[6:12, 10:20] = True
                rec.set_line_overlay({"has_roof_damage": True, "damage_mask": dmask})
                mask_frame = rec._compose_frame()[40:]
                self.assertGreater(mask_frame[180, 960, 2], clean[180, 960, 2])
                np.testing.assert_array_equal(mask_frame[20, 800], clean[20, 800])
                rec.set_line_overlay(None)

                gap = np.zeros((36, 64), dtype=bool)
                gap[8:15, 16:24] = True
                rec.set_servo_overlay("neutral_id", {"mode": "opening", "gap_mask": gap, "cx": 0.0, "cy": 0.0,
                                                      "locked": True, "badge": "屋面", "phase_cn": "垂直穿洞"})
                opening = rec._compose_frame()[40:]
                marker = np.zeros_like(span)
                marker[165:195, 945:975] = True
                tinted = marker.copy()
                tinted[80:150, 800:880] = True
                np.testing.assert_array_equal(opening[~tinted], clean[~tinted])
                self.assertGreater(opening[100, 820, 1], clean[100, 820, 1])
                self.assertGreater(opening[180, 960, 1], opening[180, 960, 2])

                rec.set_servo_overlay("neutral_id", {"mode": "dino", "cx": 0.0, "cy": 0.0, "locked": False,
                                                      "search_roi": [0.25, 0.25, 0.75, 0.75], "badge": "屋面",
                                                      "sim_2d": np.eye(8), "cmd_down": 1.5})
                dino = rec._compose_frame()[40:]
                roi = marker.copy()
                roi[89:92, 799:1121] = roi[268:271, 799:1121] = True
                roi[89:271, 799:802] = roi[89:271, 1118:1121] = True
                np.testing.assert_array_equal(dino[~roi], clean[~roi])
                self.assertGreater(dino[90, 960, 1], clean[90, 960, 1])
                self.assertGreater(dino[180, 960, 2], dino[180, 960, 1])

                # Off-center match draws center reference reticle + arrow pointing to target lock
                rec.set_servo_overlay("neutral_id", {"mode": "dino", "cx": 0.5, "cy": 0.0, "locked": True})
                offcenter = rec._compose_frame()[40:]
                # Center reticle vertical arm at (960, 174) and arrow midpoint at (1035, 180)
                self.assertGreater(offcenter[174, 960, 0], clean[174, 960, 0])
                self.assertGreater(offcenter[180, 1035, 2], clean[180, 1035, 2])
            finally:
                rec.stop()

    def test_recorder_monotonic_pacing_avoids_event_wait_and_preserves_realtime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "paced.mp4"
            rec = HarborVideoRecorder(mp4, fps=20, encode_h264=False, record_frame_times=True)
            rec.ingest_frame_bgr("front", np.zeros((60, 80, 3), dtype=np.uint8), timestamp=1)

            def _forbid_event_wait(*_args, **_kwargs):
                raise AssertionError("HarborVideoRecorder must not call Event.wait() (uses CLOCK_REALTIME on Linux)")

            rec._stop_event.wait = _forbid_event_wait  # type: ignore[method-assign]
            orig_compose = rec._compose_frame
            compose_calls = 0

            def _slow_once_compose():
                nonlocal compose_calls
                compose_calls += 1
                if compose_calls == 2:
                    time.sleep(0.18)
                return orig_compose()

            rec._compose_frame = _slow_once_compose  # type: ignore[method-assign]
            rec._recording_live = True
            rec.start()
            time.sleep(0.45)
            info = rec.stop()

            self.assertGreaterEqual(compose_calls, 4)
            self.assertGreaterEqual(info["duplicated_frames"], 2)
            self.assertGreaterEqual(info["max_frame_gap_s"], 0.16)
            self.assertAlmostEqual(info["duration_s"], info["live_duration_s"], delta=0.12)
            self.assertEqual(len(info["frame_monotonic_s"]), info["frames"])
            self.assertEqual(len(info["frame_wall_s"]), info["frames"])
            self.assertEqual(sorted(info["frame_monotonic_s"]), info["frame_monotonic_s"])

    def test_build_mission_showcase_rrd_task1_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ep = root / "captures" / "Vessel_027" / "direct"
            (ep / "selector_round1").mkdir(parents=True)
            (ep / "selector_midrange").mkdir(parents=True)
            mp4 = ep / "flight.mp4"
            rec = HarborVideoRecorder(mp4, fps=10, encode_h264=True, record_frame_times=True)
            rec.ingest_frame_bgr("front", np.full((60, 80, 3), 90, dtype=np.uint8), timestamp=1)
            rec._recording_live = True
            rec.start()
            time.sleep(0.35)
            vid_info = rec.stop()
            m0 = vid_info["frame_monotonic_s"][0]

            cv2.imwrite(str(ep / "round1_far.jpg"), np.full((120, 160, 3), 60, dtype=np.uint8))
            cv2.imwrite(str(ep / "round2_close.jpg"), np.full((120, 160, 3), 180, dtype=np.uint8))
            cv2.imwrite(str(ep / "selector_round1" / "selector_overlay.jpg"), np.full((120, 160, 3), 75, dtype=np.uint8))
            cv2.imwrite(str(ep / "selector_round1" / "whole_crop.jpg"), np.full((60, 80, 3), 100, dtype=np.uint8))
            cv2.imwrite(str(ep / "selector_midrange" / "selector_overlay.jpg"), np.full((120, 160, 3), 120, dtype=np.uint8))
            cv2.imwrite(str(ep / "selector_midrange" / "damage_template.jpg"), np.full((50, 60, 3), 160, dtype=np.uint8))
            (ep / "selector_midrange" / "selector_metadata.json").write_text(
                json.dumps({"lora_level": "D2", "lora_damage_level_zh": "重度毁伤", "located_part": "Cabin", "lora_basis": "甲板断裂"}, ensure_ascii=False),
                encoding="utf-8",
            )
            trace = {
                "midrange_reselect": {"step": 1, "depth_m": 29.8, "status": "triggered_switched"},
                "trace": [
                    {"step": 0, "t_s": 0.0, "monotonic_s": m0 + 0.05, "pose_ned": [0.0, 0.0, -50.0, 0.0], "alt_m": 50.0, "depth_m": 80.0, "peak": 0.82},
                    {"step": 1, "t_s": 0.1, "monotonic_s": m0 + 0.12, "pose_ned": [10.0, 0.0, -30.0, 0.1], "alt_m": 30.0, "depth_m": 29.8, "peak": 0.85},
                    {"step": 2, "t_s": 0.25, "monotonic_s": m0 + 0.25, "pose_ned": [20.0, 1.0, -10.0, 0.3], "alt_m": 10.0, "depth_m": 5.0, "peak": 0.91},
                ],
            }
            (ep / "servo_trace.json").write_text(json.dumps(trace), encoding="utf-8")
            summary = {
                "trials": [{
                    "target_id": "Vessel_027",
                    "view_regime": "direct",
                    "final_depth_m": 4.43,
                    "servo_stop_reason": "range_confirmed",
                    "verdict": "confirmed",
                    "final_lora_level": "D2",
                    "collisions": 0,
                    "vlm_plan_log": [{"latency_ms": 500.0, "result": {"target_type": "渔船", "recommended_maneuver": "direct_approach", "reasoning": "直接抵近"}}],
                    "vlm_assessment": {"result": {"lora_level": "D2", "lora_damage_level_zh": "重度毁伤", "observed_evidence": "甲板断裂"}},
                    "video": vid_info,
                }]
            }
            (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")

            out_rrd = root / "vessel027_showcase.rrd"
            res = build_mission_showcase_rrd(root, out_rrd)
            self.assertTrue(out_rrd.is_file())
            self.assertEqual(res["task_kind"], "task1")
            self.assertEqual(res["target_id"], "Vessel_027")
            self.assertEqual(res["timing_source"], "monotonic")
            self.assertEqual(res["trace_samples"], 3)
            self.assertGreaterEqual(res["visual_events"], 4)
            self.assertGreater(res["size_bytes"], mp4.stat().st_size)


if __name__ == "__main__":
    unittest.main()
