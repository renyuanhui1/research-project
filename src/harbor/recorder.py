"""Lightweight single-UAV Chase + FrontCamera MP4 recorder with clean public-facing HUD.

Renders a minimal 1280x400 dual-view frame:
- 40 px top bar showing ONLY task type (title), current stage (status), and live altitude (`高度 XX.X m`).
- Subtle view labels (`外部跟随` / `机载视角`) on each 640x360 panel.
- Pure geometric overlays on FrontCamera (search ROI, tracking crosshair, opening mask, damage span box).
- Zero internal target IDs, ablation badges, or coordinates.

Compatible with `coordination.visual_servo.run_dino_visual_servo` and
`run_opening_visual_servo` via `set_front_listener`, `set_status`, and
`set_servo_overlay` without double-subscribing `FrontCamera/scene_camera`.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common.sensors import decode_image
from coordination.video_recorder import _transcode_h264_inplace

TILE_W = 640
TILE_H = 360
HEADER_H = 40
FOOTER_H = 0
CANVAS_W = TILE_W * 2
CANVAS_H = HEADER_H + TILE_H

_FONT_CANDIDATES_BOLD = (
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/msyhbd.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
)
_FONT_CANDIDATES_REGULAR = (
    "C:/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)


@lru_cache(maxsize=16)
def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        try:
            if Path(path).is_file():
                return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _blank_panel() -> np.ndarray:
    return np.full((TILE_H, TILE_W, 3), (24, 28, 34), dtype=np.uint8)


def _draw_front_servo_overlay(tile: np.ndarray, overlay: dict[str, Any]) -> None:
    if overlay.get("mode") == "opening":
        gap_mask = overlay.get("gap_mask")
        if gap_mask is not None:
            mask = cv2.resize(np.asarray(gap_mask, dtype=np.uint8), (TILE_W, TILE_H),
                              interpolation=cv2.INTER_NEAREST) > 0
            tile[mask] = np.rint(tile[mask] * 0.78 + np.array([55, 215, 85]) * 0.22).astype(np.uint8)
    elif (roi := overlay.get("search_roi")) is not None:
        bounds = np.clip(roi, 0.0, 1.0).reshape(2, 2)
        (u0, v0), (u1, v1) = np.rint(bounds * [TILE_W - 1, TILE_H - 1]).astype(int)
        cv2.rectangle(tile, (u0, v0), (u1, v1), (145, 150, 155), 1, cv2.LINE_AA)

    # Subtle 1px center reference reticle on FrontCamera panel (alpha-blended)
    cx0, cy0 = TILE_W // 2, TILE_H // 2
    overlay_layer = tile.copy()
    cv2.line(overlay_layer, (cx0 - 8, cy0), (cx0 + 8, cy0), (220, 226, 232), 1, cv2.LINE_AA)
    cv2.line(overlay_layer, (cx0, cy0 - 8), (cx0, cy0 + 8), (220, 226, 232), 1, cv2.LINE_AA)

    cx, cy = overlay.get("cx"), overlay.get("cy")
    if cx is not None and cy is not None and np.isfinite([cx, cy]).all():
        u, v = np.rint((np.clip([cx, cy], -1.0, 1.0) + 1.0) * 0.5 * [TILE_W - 1, TILE_H - 1]).astype(int)
        color = (75, 235, 105) if overlay.get("locked") else (65, 180, 235)
        dist_px = math.hypot(int(u) - cx0, int(v) - cy0)
        if dist_px >= 12.0:
            scale = max(0.0, (dist_px - 12.0) / dist_px)
            tip_x = int(round(cx0 + (int(u) - cx0) * scale))
            tip_y = int(round(cy0 + (int(v) - cy0) * scale))
            tip_len = min(0.18, max(0.08, 8.0 / max(1.0, dist_px - 12.0)))
            cv2.arrowedLine(
                overlay_layer, (cx0, cy0), (tip_x, tip_y), (120, 235, 250), 1, cv2.LINE_AA, tipLength=tip_len,
            )
        cv2.addWeighted(overlay_layer, 0.72, tile, 0.28, 0.0, dst=tile)
        cv2.circle(tile, (u, v), 11, color, 2, cv2.LINE_AA)
        cv2.drawMarker(tile, (u, v), color, cv2.MARKER_CROSS, 17, 2, cv2.LINE_AA)
    else:
        cv2.addWeighted(overlay_layer, 0.72, tile, 0.28, 0.0, dst=tile)


@lru_cache(maxsize=8)
def _render_view_pill(label: str) -> tuple[np.ndarray, np.ndarray]:
    """Pre-render a subtle dark translucent label pill (BGR + alpha mask) for camera corners."""
    font = _load_font(13, bold=False)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bbox = probe.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 9, 4
    w, h = tw + pad_x * 2, th + pad_y * 2 + 2
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=5, fill=(14, 18, 26, 172))
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), label, font=font, fill=(236, 241, 248, 245))
    rgba = np.asarray(img, dtype=np.uint8)
    bgr = rgba[:, :, 2::-1].astype(np.float32)
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def _stamp_view_pill(tile: np.ndarray, label: str, x: int = 10, y: int = 10) -> None:
    bgr, alpha = _render_view_pill(label)
    ph, pw = bgr.shape[:2]
    roi = tile[y : y + ph, x : x + pw].astype(np.float32)
    tile[y : y + ph, x : x + pw] = np.rint(roi * (1.0 - alpha) + bgr * alpha).astype(np.uint8)


def _render_header(title: str, status: str, altitude_m: float | None) -> np.ndarray:
    img = Image.new("RGB", (CANVAS_W, HEADER_H), (18, 22, 30))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(17, bold=True)
    status_font = _load_font(15, bold=False)
    alt_font = _load_font(16, bold=False)

    x = 16
    if title:
        tb = draw.textbbox((0, 0), title, font=title_font)
        ty = (HEADER_H - (tb[3] - tb[1])) // 2 - tb[1]
        draw.text((x, ty), title, font=title_font, fill=(244, 247, 252))
        x += (tb[2] - tb[0]) + 14

    if status:
        if title:
            draw.line((x, 12, x, HEADER_H - 12), fill=(72, 86, 108), width=1)
            x += 14
        sb = draw.textbbox((0, 0), status, font=status_font)
        sy = (HEADER_H - (sb[3] - sb[1])) // 2 - sb[1]
        draw.text((x, sy), status, font=status_font, fill=(125, 211, 252))

    if altitude_m is not None and math.isfinite(altitude_m):
        alt_text = f"高度 {altitude_m:.1f} m"
        ab = draw.textbbox((0, 0), alt_text, font=alt_font)
        aw = ab[2] - ab[0]
        ay = (HEADER_H - (ab[3] - ab[1])) // 2 - ab[1]
        draw.text((CANVAS_W - 16 - aw - ab[0], ay), alt_text, font=alt_font, fill=(226, 232, 240))

    draw.line((0, HEADER_H - 1, CANVAS_W, HEADER_H - 1), fill=(44, 54, 72), width=1)
    return np.asarray(img, dtype=np.uint8)[:, :, ::-1].copy()


def _extract_altitude_from_pose(msg: dict[str, Any]) -> float | None:
    pos = msg.get("position")
    if pos is None and isinstance(msg.get("pose"), dict):
        pos = msg["pose"].get("position")
    if isinstance(pos, dict) and "z" in pos:
        z = float(pos["z"])
        if math.isfinite(z):
            return -z
    return None


class HarborVideoRecorder:
    """Real-time 1280x400 dual-view MP4 recorder with minimal public-facing HUD."""

    def __init__(
        self,
        output_path: Path | str,
        *,
        title: str = "无人机自主巡检",
        fps: int = 20,
        encode_h264: bool = True,
        record_frame_times: bool = False,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.title = title
        self.fps = int(fps)
        self.encode_h264 = bool(encode_h264)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (CANVAS_W, CANVAS_H))
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {self.output_path}")

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_wall_s: float | None = None
        self._first_frame_wall_s: float | None = None
        self._frame_wall_s: list[float] | None = [] if record_frame_times else None
        self._frame_monotonic_s: list[float] | None = [] if record_frame_times else None
        self._live_first_mono_s: float | None = None
        self._live_last_mono_s: float | None = None
        self._max_frame_gap_s: float = 0.0
        self._duplicated_frames: int = 0

        self._status = "准备中"
        self._badge = ""
        self._altitude_m: float | None = None
        self._header_cache_key: tuple[str, str, str] | None = None
        self._header_cache_img: np.ndarray | None = None
        self._servo_overlay: dict[str, Any] | None = None
        self._line_overlay: dict[str, Any] | None = None
        self._line_overlays_by_ts: dict[int, dict[str, Any]] = {}
        self._front_listeners: dict[str, Callable[[dict[str, Any]], None]] = {}

        self._latest_msg: dict[str, dict[str, Any]] = {}
        self._latest_ts: dict[str, int] = {}
        self._cached_tile: dict[str, np.ndarray] = {}
        self._cached_ts: dict[str, int] = {}
        self._rx_counts: dict[str, int] = {"chase": 0, "front": 0}
        self._frames_written = 0
        self._recording_live = False
        self._subscribed_topics: list[tuple[Any, str]] = []

    def set_title(self, title: str) -> None:
        with self._lock:
            self.title = title

    def set_status(self, _target_id: str, status: str) -> None:
        with self._lock:
            self._status = status

    def set_badge(self, badge: str) -> None:
        """Retained for caller compatibility; internal badges are intentionally never rendered."""
        with self._lock:
            self._badge = badge

    def set_altitude(self, altitude_m: float | None) -> None:
        with self._lock:
            self._altitude_m = float(altitude_m) if altitude_m is not None and math.isfinite(altitude_m) else None

    def set_servo_overlay(self, _target_id: str, overlay: dict[str, Any] | None) -> None:
        with self._lock:
            self._servo_overlay = dict(overlay) if overlay is not None else None

    def set_line_overlay(self, overlay: dict[str, Any] | None) -> None:
        with self._lock:
            if overlay is None:
                self._line_overlay = None
                self._line_overlays_by_ts.clear()
                return
            copied = dict(overlay)
            self._line_overlay = copied
            ts = copied.get("time_stamp")
            if ts is not None:
                self._line_overlays_by_ts[int(ts)] = copied
                while len(self._line_overlays_by_ts) > 16:
                    self._line_overlays_by_ts.pop(min(self._line_overlays_by_ts))

    def set_front_listener(self, target_id: str, callback: Callable[[dict[str, Any]], None] | None) -> None:
        with self._lock:
            if callback is None:
                self._front_listeners.pop(target_id, None)
            else:
                self._front_listeners[target_id] = callback

    def ingest_frame_bgr(self, cam_role: str, bgr: np.ndarray, timestamp: int = 0) -> None:
        resized = cv2.resize(bgr, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._cached_tile[cam_role] = resized
            self._cached_ts[cam_role] = int(timestamp)
            self._latest_ts[cam_role] = int(timestamp)
            self._rx_counts[cam_role] = self._rx_counts.get(cam_role, 0) + 1

    def attach_streams(self, client: Any, drone: Any) -> None:
        self.detach_streams()

        def make_cb(cam_role: str):
            def _cb(_topic: str, msg: dict[str, Any]) -> None:
                ts = int(msg.get("time_stamp", 0))
                listeners: list[Callable[[dict[str, Any]], None]] = []
                with self._lock:
                    self._latest_msg[cam_role] = msg
                    self._latest_ts[cam_role] = ts
                    self._rx_counts[cam_role] = self._rx_counts.get(cam_role, 0) + 1
                    if cam_role == "front":
                        listeners = list(self._front_listeners.values())
                for fn in listeners:
                    try:
                        fn(msg)
                    except Exception:
                        pass

            return _cb

        for cam_role, sensor_name in (("chase", "Chase"), ("front", "FrontCamera")):
            if sensor_name in drone.sensors and "scene_camera" in drone.sensors[sensor_name]:
                topic = drone.sensors[sensor_name]["scene_camera"]
                client.subscribe(topic, make_cb(cam_role))
                self._subscribed_topics.append((client, topic))

        robot_info = getattr(drone, "robot_info", None)
        if isinstance(robot_info, dict) and "actual_pose" in robot_info:
            pose_topic = robot_info["actual_pose"]

            def _on_pose(_topic: str, msg: dict[str, Any]) -> None:
                alt = _extract_altitude_from_pose(msg)
                if alt is not None:
                    with self._lock:
                        self._altitude_m = alt

            client.subscribe(pose_topic, _on_pose)
            self._subscribed_topics.append((client, pose_topic))

        get_kin = getattr(drone, "get_ground_truth_kinematics", None)
        if callable(get_kin):
            try:
                alt = _extract_altitude_from_pose(get_kin() or {})
                if alt is not None:
                    with self._lock:
                        self._altitude_m = alt
            except Exception:
                pass

        with self._lock:
            self._recording_live = True

    def detach_streams(self) -> None:
        with self._lock:
            self._recording_live = False
        for client, topic in self._subscribed_topics:
            try:
                client.unsubscribe(topic)
            except Exception:
                pass
        self._subscribed_topics.clear()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._started_wall_s = time.time()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="harbor-video-recorder", daemon=True)
        self._thread.start()

    def _refresh_tiles(self) -> None:
        to_decode: list[tuple[str, dict[str, Any], int]] = []
        with self._lock:
            for role, msg in list(self._latest_msg.items()):
                ts = self._latest_ts.get(role, -1)
                if ts != self._cached_ts.get(role, -2):
                    to_decode.append((role, msg, ts))
        for role, msg, ts in to_decode:
            try:
                rgb, _ = decode_image(msg)
                bgr = rgb[:, :, ::-1]
                resized = cv2.resize(bgr, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
                with self._lock:
                    self._cached_tile[role] = resized
                    self._cached_ts[role] = ts
            except Exception:
                pass

    def _compose_frame(self) -> np.ndarray:
        self._refresh_tiles()
        with self._lock:
            title = self.title
            status = self._status
            altitude_m = self._altitude_m
            servo_ov = dict(self._servo_overlay) if self._servo_overlay is not None else None
            front_ts = self._cached_ts.get("front")
            if self._line_overlays_by_ts and front_ts is not None:
                best_ts = min(self._line_overlays_by_ts, key=lambda ts: abs(ts - front_ts))
                line_ov = dict(self._line_overlays_by_ts[best_ts]) if abs(best_ts - front_ts) <= 250_000_000 else None
            else:
                line_ov = dict(self._line_overlay) if self._line_overlay is not None else None
            chase_tile = self._cached_tile.get("chase")
            front_tile = self._cached_tile.get("front")
            cached_key = self._header_cache_key
            cached_hdr = self._header_cache_img

        alt_key = f"{altitude_m:.1f}" if altitude_m is not None and math.isfinite(altitude_m) else ""
        hdr_key = (title, status, alt_key)
        if hdr_key == cached_key and cached_hdr is not None:
            header = cached_hdr
        else:
            header = _render_header(title, status, altitude_m)
            with self._lock:
                self._header_cache_key = hdr_key
                self._header_cache_img = header

        chase_tile = _blank_panel() if chase_tile is None else chase_tile.copy()
        if front_tile is None:
            front_tile = _blank_panel()
        else:
            front_tile = front_tile.copy()
            if line_ov is not None and line_ov.get("has_roof_damage"):
                damage_mask = line_ov.get("damage_mask")
                if damage_mask is not None:
                    mask_u8 = (cv2.resize(
                        np.asarray(damage_mask, dtype=np.uint8), (TILE_W, TILE_H),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0).astype(np.uint8)
                    mask_bool = mask_u8 > 0
                    if mask_bool.any():
                        front_tile[mask_bool] = np.rint(
                            front_tile[mask_bool] * 0.65 + np.array([38, 60, 245]) * 0.35
                        ).astype(np.uint8)
                        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(front_tile, contours, -1, (45, 78, 255), 1, cv2.LINE_AA)
                elif line_ov.get("damage_bboxes_norm"):
                    for box in line_ov["damage_bboxes_norm"]:
                        u0, v0, u1, v1 = [float(x) for x in box]
                        x0, x1 = np.clip(np.rint([u0 * TILE_W, u1 * TILE_W]), 0, TILE_W - 1).astype(int)
                        y0, y1 = np.clip(np.rint([v0 * TILE_H, v1 * TILE_H]), 0, TILE_H - 1).astype(int)
                        if x1 > x0 and y1 > y0:
                            cv2.rectangle(front_tile, (x0, y0), (x1, y1), (40, 80, 255), 2)
                else:
                    spans = line_ov.get("damage_u_spans") or [
                        [float(line_ov.get("damage_u_start", 0.0)), float(line_ov.get("damage_u_end", 0.0))]
                    ]
                    for span in spans:
                        u0, u1 = np.clip(np.rint(np.asarray(span, dtype=float) * TILE_W), 0, TILE_W - 1).astype(int)
                        if u1 > u0:
                            cv2.rectangle(front_tile, (u0, 20), (u1, TILE_H - 20), (40, 80, 255), 2)
            if servo_ov is not None:
                _draw_front_servo_overlay(front_tile, servo_ov)

        _stamp_view_pill(chase_tile, "外部跟随")
        _stamp_view_pill(front_tile, "机载视角")

        body = np.concatenate((chase_tile, front_tile), axis=1)
        body[:, TILE_W - 1 : TILE_W + 1] = (60, 72, 88)
        return np.vstack((header, body))

    def _sleep_monotonic(self, duration_s: float) -> None:
        """Sleep with relative monotonic timeouts so CLOCK_REALTIME jumps cannot stall recording."""
        deadline = time.monotonic() + max(0.0, float(duration_s))
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(0.01, remaining))

    def _loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        max_catchup = max(1, self.fps)
        next_tick: float | None = None
        prev_write_mono: float | None = None
        while not self._stop_event.is_set():
            with self._lock:
                live = self._recording_live
            if not live:
                next_tick = None
                prev_write_mono = None
                self._sleep_monotonic(period)
                continue

            frame = self._compose_frame()
            now_mono = time.monotonic()
            wall_s = time.time()
            if next_tick is None:
                next_tick = now_mono
                n_emit = 1
            else:
                behind = now_mono - next_tick
                n_emit = min(max_catchup, 1 + int(behind // period)) if behind >= period else 1

            with self._lock:
                if self._writer.isOpened():
                    if prev_write_mono is not None:
                        gap = now_mono - prev_write_mono
                        if gap > self._max_frame_gap_s:
                            self._max_frame_gap_s = gap
                    prev_write_mono = now_mono
                    if self._live_first_mono_s is None:
                        self._live_first_mono_s = now_mono
                    self._live_last_mono_s = now_mono
                    if self._first_frame_wall_s is None:
                        self._first_frame_wall_s = wall_s
                    prev_logged_mono = self._frame_monotonic_s[-1] if self._frame_monotonic_s else None
                    for idx in range(n_emit):
                        offset_back = (n_emit - 1 - idx) * period
                        ts_mono = now_mono - offset_back
                        if prev_logged_mono is not None and ts_mono < prev_logged_mono:
                            ts_mono = prev_logged_mono
                        if self._frame_monotonic_s is not None:
                            self._frame_monotonic_s.append(ts_mono)
                            prev_logged_mono = ts_mono
                        self._writer.write(frame)
                        if self._frame_wall_s is not None:
                            self._frame_wall_s.append(round(wall_s - offset_back, 6))
                        self._frames_written += 1
                    if n_emit > 1:
                        self._duplicated_frames += n_emit - 1

            next_tick += n_emit * period
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0.0:
                self._sleep_monotonic(sleep_s)
            elif (time.monotonic() - next_tick) > max_catchup * period:
                next_tick = time.monotonic()

    def stop(self) -> dict[str, Any]:
        self.detach_streams()
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=6.0)
            self._thread = None
        with self._lock:
            self._writer.release()
            frames = self._frames_written
            rx = dict(self._rx_counts)
            started_wall_s = self._started_wall_s
            first_frame_wall_s = self._first_frame_wall_s
            live_duration_s = (
                max(0.0, self._live_last_mono_s - self._live_first_mono_s)
                if (self._live_first_mono_s is not None and self._live_last_mono_s is not None)
                else 0.0
            )
            max_frame_gap_s = self._max_frame_gap_s
            duplicated_frames = self._duplicated_frames
        transcoded = _transcode_h264_inplace(self.output_path) if (self.encode_h264 and frames > 0) else False
        return {
            "path": str(self.output_path),
            "frames": frames,
            "duration_s": round(frames / max(1, self.fps), 2),
            "live_duration_s": round(live_duration_s, 2),
            "max_frame_gap_s": round(max_frame_gap_s, 4),
            "duplicated_frames": duplicated_frames,
            "fps": self.fps,
            "start_wall_s": round(started_wall_s, 3) if started_wall_s is not None else None,
            "first_frame_wall_s": round(first_frame_wall_s, 6) if first_frame_wall_s is not None else None,
            **({"frame_wall_s": self._frame_wall_s} if self._frame_wall_s is not None else {}),
            **({"frame_monotonic_s": self._frame_monotonic_s} if self._frame_monotonic_s is not None else {}),
            "rx_counts": rx,
            "h264_transcoded": transcoded,
            "has_baked_reticle": True,
        }
