"""Pure Godot simulator client, world, drone, and geometry types over framed TCP."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import IntEnum
import json
import logging
import math
import os
from pathlib import Path
import socket
import struct
import threading
import time
from types import SimpleNamespace

import commentjson
import cv2
import numpy as np

from common.paths import SIMULATION_DIR


_LOG = logging.getLogger("godot_sim")
_DEFAULT_INTERVAL = 1 / 15
_IMAGE_TYPES = {0: "scene_camera", 2: "depth_camera"}
_SCENES = {
    "airport": "SceneAirbase",
    "coastal_harbor": "CoastalHarbor",
    "texel_airport": "TexelAirport",
    "texel_harbor": "TexelHarbor",
}


class BoxAlignment(IntEnum):
    AXIS_ALIGNED = 0
    ORIENTED = 1


class ImageType(IntEnum):
    SCENE = 0
    DEPTH_PLANAR = 2


class Vector3(dict):
    def __init__(self, data=None, /, **kwargs):
        base = {"x": 0.0, "y": 0.0, "z": 0.0}
        if isinstance(data, dict):
            base.update(data)
        base.update(kwargs)
        super().__init__({k: float(base[k]) for k in ("x", "y", "z")})


class Quaternion(dict):
    def __init__(self, data=None, /, **kwargs):
        base = {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
        if isinstance(data, dict):
            base.update(data)
        base.update(kwargs)
        super().__init__({k: float(base[k]) for k in ("w", "x", "y", "z")})


class Pose(dict):
    def __init__(self, data=None, /, **kwargs):
        base = {"translation": Vector3(), "rotation": Quaternion(), "frame_id": "DEFAULT_ID"}
        if isinstance(data, dict):
            base.update(data)
        base.update(kwargs)
        base["translation"] = Vector3(base["translation"])
        base["rotation"] = Quaternion(base["rotation"])
        super().__init__(base)


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Return (w, x, y, z) for intrinsic ZYX NED roll/pitch/yaw in radians."""
    q = _quat((roll, pitch, yaw))
    return (q["w"], q["x"], q["y"], q["z"])


def resolve_sim_backend(backend: str | None = None) -> str:
    name = (backend if backend is not None else os.getenv("UAV_SIM_BACKEND", "godot")).strip().lower()
    if name != "godot":
        raise ValueError(f"Unsupported simulator backend on godot branch: {name!r} (only 'godot' is enabled)")
    return name


def get_sim_classes(backend: str | None = None) -> tuple[type, type, type]:
    """Return the Godot client, world and drone classes in construction order."""
    resolve_sim_backend(backend)
    return GodotSimClient, GodotWorld, GodotDrone


def add_sim_arguments(parser):
    parser.add_argument("--sim-backend", choices=("godot",),
                        default=os.getenv("UAV_SIM_BACKEND", "godot"), type=resolve_sim_backend)
    parser.add_argument("--godot-port", type=int, default=os.getenv("GODOT_SIM_PORT", "19890"))


def create_sim_session(backend="godot", address="172.21.192.1", port=None):
    """Construct an unconnected Godot client and world for an already expanded scene."""
    client_cls, world_cls, drone_cls = get_sim_classes(backend)
    client = client_cls(address, port=port)
    return client, world_cls(client), drone_cls


def _xyz(values):
    return dict(zip("xyz", map(float, values), strict=True))


def _quat(rpy):
    # Intrinsic ZYX rotation in NED, with scalar first.
    r, p, y = (v / 2 for v in rpy)
    cr, cp, cy = math.cos(r), math.cos(p), math.cos(y)
    sr, sp, sy = math.sin(r), math.sin(p), math.sin(y)
    return {"w": cr*cp*cy + sr*sp*sy, "x": sr*cp*cy - cr*sp*sy,
            "y": cr*sp*cy + sr*cp*sy, "z": cr*cp*sy - sr*sp*cy}


def _pose_args(pose):
    translation, q = pose["translation"], pose["rotation"]
    pos = [float(translation[k]) for k in "xyz"]
    norm = math.hypot(*(q[k] for k in "wxyz"))
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid quaternion")
    w, x, y, z = (q[k] / norm for k in "wxyz")
    sin_p = 2 * (w*y - z*x)
    if abs(sin_p) >= 1 - 1e-14:
        # Nadir camera: roll and yaw are coupled. Choose zero roll.
        return pos, [0., math.copysign(math.pi / 2, sin_p), 2 * math.atan2(z, w)]
    return pos, [math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)), math.asin(sin_p),
                 math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))]


def _read_exact(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = sock.recv_into(view)
        if not count:
            raise ConnectionError("Godot closed the connection mid-frame")
        view = view[count:]
    return bytes(data)


class GodotSimClient:
    def __init__(self, address="172.21.192.1", port=None):
        self.address = address
        self.port = int(os.getenv("GODOT_SIM_PORT", "19890") if port is None else port)
        self.socket_services = SimpleNamespace(recv_timeout=60000)
        self.socket_topics = SimpleNamespace(recv_buffer_size=24)
        self._socket = None
        self._io = threading.Lock()
        self._request_id = 0
        self._condition = threading.Condition()
        self._poller = None
        self._sources = {}
        self._callbacks = {}

    def connect(self):
        if self._socket is not None:
            raise RuntimeError("Godot client is already connected")
        self._socket = socket.create_connection((self.address, self.port), timeout=10)
        try:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.ping()
        except Exception:
            self.disconnect()
            raise

    def ping(self):
        return self._rpc("ping")[0]

    def get_topic_info(self):
        return list(self._sources.keys())

    def on_topic_info(self, callback):
        if callable(callback):
            callback(self.get_topic_info())

    def disconnect(self):
        # Interrupt a blocked poll before joining the worker.
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.unsubscribe_all()
        with self._io:
            if sock is not None:
                sock.close()
            self._socket = None
        self._sources.clear()

    def _rpc(self, cmd, **params):
        with self._io:
            sock = self._socket
            if sock is None:
                raise ConnectionError("Godot client is disconnected")
            self._request_id += 1
            data = json.dumps(dict(id=self._request_id, cmd=cmd, **params), allow_nan=False).encode()
            try:
                sock.settimeout(self.socket_services.recv_timeout / 1000)
                sock.sendall(struct.pack(">I", len(data)) + data)
                size, = struct.unpack(">I", _read_exact(sock, 4))
                if not 0 < size <= 16 * 1024**2:
                    raise ValueError(f"Invalid header length {size}")
                header = json.loads(_read_exact(sock, size))
                if not isinstance(header, dict) or header.get("id") != self._request_id:
                    raise ValueError("Unexpected Godot response ID")
                length = int(header.get("payload_len", 0))
                if not 0 <= length <= 256 * 1024**2:
                    raise ValueError(f"Invalid payload length {length}")
                payload = _read_exact(sock, length)
            except (OSError, ValueError, TypeError) as exc:
                # A truncated or timed-out frame leaves the stream unusable.
                sock.close()
                self._socket = None
                raise ConnectionError(f"Godot {cmd}: {exc}") from exc
        if not header.get("ok"):
            raise RuntimeError(f"Godot {cmd}: {header.get('error', 'request failed')}")
        return header, payload

    def subscribe(self, topic, callback, reliability=1.0):
        with self._condition:
            if topic not in self._sources:
                raise ValueError(f"Unknown Godot topic: {topic}")
            self._callbacks.setdefault(topic, []).append(callback)
            if self._poller is None:
                self._poller = threading.Thread(target=self._poll, name="godot-topics", daemon=True)
                self._poller.start()
            self._condition.notify()

    def unsubscribe(self, topics):
        with self._condition:
            for topic in [topics] if isinstance(topics, str) else topics:
                self._callbacks.pop(topic, None)
            self._condition.notify()

    def unsubscribe_all(self):
        with self._condition:
            self._callbacks.clear()
            worker, self._poller = self._poller, None
            self._condition.notify()
        if worker is not None and worker is not threading.current_thread():
            worker.join()

    def _poll(self):
        # One state request per drone and one capture per camera, so RGB and
        # depth retain the same exposure even when different consumers subscribe.
        due = {}
        while True:
            with self._condition:
                if self._poller is not threading.current_thread():
                    return
                groups = {}
                for topic, callbacks in self._callbacks.items():
                    drone, camera, kind = self._sources[topic]
                    groups.setdefault((drone, camera), {})[kind] = (topic, callbacks)
                if not groups:
                    self._condition.wait()
                    continue
                source = min(groups, key=lambda key: due.get(key, 0))
                now = time.monotonic()
                if due.get(source, 0) > now:
                    self._condition.wait(due[source] - now)
                    continue
                drone, camera = source
                streams = groups[source]
                due[source] = now + drone.interval(camera)
            try:
                messages = (drone.get_images(camera, sorted(streams)) if camera is not None
                            else drone.state_messages())
            except Exception:
                with self._condition:
                    if self._poller is threading.current_thread():
                        _LOG.exception("Godot topic poll failed")
                    if self._socket is None:
                        self._poller = None
                        return
                continue
            for kind, (topic, callbacks) in streams.items():
                if kind not in messages:
                    continue
                with self._condition:
                    if self._callbacks.get(topic) is not callbacks:
                        continue
                    listeners = callbacks.copy()
                for callback in listeners:
                    try:
                        callback(topic, messages[kind])
                    except Exception:
                        _LOG.exception("Subscriber failed for %s", topic)


def _scene_key(value):
    stem = Path(value).stem.lower().removeprefix("scene_")
    for key, scene_id in _SCENES.items():
        if stem.startswith((key, scene_id.lower())):
            return key
    raise ValueError(f"Unsupported Godot scene: {value}")


def _origin(config):
    origin = config.get("origin", {})

    def vector(name):
        value = origin.get(name, "0 0 0")
        return list(map(float, value.split() if isinstance(value, str) else value))

    return vector("xyz"), vector("rpy-deg")


@dataclass
class _Camera:
    rgb_size: tuple[int, int]
    depth_size: tuple[int, int]
    fov: float
    interval: float
    offset: list[float]
    rpy: list[float]

    @classmethod
    def from_sensor(cls, sensor):
        settings = {s["image-type"]: s for s in sensor.get("capture-settings", [])}
        rgb, depth = settings.get(0, {}), settings.get(2, {})
        offset, rpy = _origin(sensor)
        interval = float(sensor.get("capture-interval", _DEFAULT_INTERVAL))
        return cls((rgb.get("width", 1280), rgb.get("height", 720)),
                   (depth.get("width", 640), depth.get("height", 360)),
                   float(rgb.get("fov-degrees", depth.get("fov-degrees", 90))),
                   interval if interval > 0 else _DEFAULT_INTERVAL, offset, list(map(math.radians, rpy)))

    def extrinsics(self, header):
        # The bridge reports the body pose. Its stabilized mount follows yaw
        # only, including for the FRD-to-NED translation.
        yaw = header["rpy_rad"][2]
        c, s = math.cos(yaw), math.sin(yaw)
        f, r, d = self.offset
        n, e, down = header["pos_ned"]
        pos = _xyz((n + c*f - s*r, e + s*f + c*r, down + d))
        q = _quat((self.rpy[0], self.rpy[1], yaw + self.rpy[2]))
        return {**{"pos_" + k: v for k, v in pos.items()}, **{"rot_" + k: v for k, v in q.items()}}


class GodotWorld:
    def __init__(self, client, scene_config_name="", delay_after_load_sec=0,
                 sim_config_path=SIMULATION_DIR, sim_instance_idx=-1):
        self.client = client
        self.sim_config_path = Path(sim_config_path)
        self.sim_instance_idx = sim_instance_idx
        if scene_config_name:
            self.load_scene(scene_config_name, delay_after_load_sec)

    def load_scene(self, scene_config_dict, delay_after_load_sec=0, *, reload=True):
        directory = getattr(self, "sim_config_path", SIMULATION_DIR)
        config = scene_config_dict
        if isinstance(config, (str, Path)):
            path = Path(config)
            if not path.is_file():
                path = directory / path
            if not path.suffix:
                path = directory / f"scene_{_scene_key(config)}.jsonc"
            directory = path.parent
            config = commentjson.loads(path.read_text(encoding="utf-8"))
            config.setdefault("id", path.stem)
        key = _scene_key(config["id"])
        actors = []
        for actor in config.get("actors", []):
            robot = actor.get("robot-config")
            if isinstance(robot, str):
                path = directory / robot
                if not path.is_file():
                    path = SIMULATION_DIR / robot
                actor = {**actor, "robot-config": commentjson.loads(path.read_text(encoding="utf-8"))}
            actors.append(actor)
        self.client.unsubscribe_all()
        self.client._sources.clear()
        header, _ = self.client._rpc("load_scene", scene=key, reload=reload)
        self.sim_config = dict(config, actors=actors)
        self.parent_topic = f"/Sim/{config['id']}"
        self.home_geo_point = config.get("home-geo-point", {})
        if delay_after_load_sec:
            time.sleep(delay_after_load_sec)
        return header["scene"]

    def get_configuration(self):
        return self.sim_config

    def set_wind_velocity(self, v_x, v_y, v_z):
        self.client._rpc("set_wind", wind_ned=list(map(float, (v_x, v_y, v_z))))
        return True

    def get_wind_velocity(self):
        return tuple(self.client._rpc("get_wind")[0]["wind_ned"])

    def get_sim_time(self):
        return int(self.client.ping().get("sim_time_ns", 0))

    def list_actors(self):
        return [a.get("name", "") for a in getattr(self, "sim_config", {}).get("actors", [])]


def _image_messages(header, payload, types, extrinsics):
    rgb_len, depth_len = int(header["rgb_len"]), int(header["depth_len"])
    if min(rgb_len, depth_len) < 0 or rgb_len + depth_len != len(payload):
        raise RuntimeError("Inconsistent Godot image payload lengths")
    common = dict(time_stamp=int(header["sim_time_ns"]), **extrinsics)
    images = {}
    if 0 in types:
        w, h = int(header["rgb_w"]), int(header["rgb_h"])
        rgb = payload[:rgb_len]
        if header["rgb_format"] == "jpeg" and rgb:
            bgr = cv2.imdecode(np.frombuffer(rgb, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (h, w):
                raise RuntimeError("Invalid Godot JPEG")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
        elif header["rgb_format"] != "rgb8" or not rgb or len(rgb) != w*h*3:
            raise RuntimeError("Missing or invalid Godot RGB frame")
        images[0] = dict(common, width=w, height=h, encoding="RGB", data=rgb)
    if 2 in types:
        w, h = int(header["depth_w"]), int(header["depth_h"])
        depth = payload[rgb_len:]
        encoding = header["depth_encoding"]
        if not depth or len(depth) != w*h*{"16FC1": 2, "32FC1": 4}.get(encoding, 0):
            raise RuntimeError("Missing or invalid Godot depth frame")
        if encoding == "32FC1":
            with np.errstate(over="ignore"):
                depth = np.frombuffer(depth, "<f4").astype(np.float16).tobytes()
        images[2] = dict(common, width=w, height=h, encoding="16FC1", data=depth)
    return images


def _pose(state):
    return {"position": _xyz(state["pos_ned"]), "orientation": _quat(state["rpy_rad"])}


class GodotDrone:
    def __init__(self, client, world, name):
        self.client, self.world, self.name = client, world, name
        self.world_parent_topic = world.parent_topic
        self.parent_topic = f"{world.parent_topic}/robots/{name}"
        self.sensors_topic = f"{self.parent_topic}/sensors"
        self.robot_info = {k: f"{self.parent_topic}/{k}" for k in ("actual_pose", "collision_info")}
        self.sensors = {}
        self._cameras = {}
        self._initial_cameras = {}
        self._camera_lock = threading.Lock()
        self._last_collision = None
        self._motion_id = 0
        actors = world.get_configuration()["actors"]
        actor = next((a for a in actors if a.get("name") == name), None)
        if actor is None:
            raise ValueError(f"Missing drone {name!r} in scene config")
        pos, rpy = _origin(actor)
        self._rpc("spawn_drone", pos_ned=pos, yaw_deg=rpy[2])
        for kind, topic in self.robot_info.items():
            client._sources[topic] = (self, None, kind)
        for sensor in actor["robot-config"].get("sensors", []):
            cid = sensor["id"]
            if cid not in ("FrontCamera", "Chase"):
                continue
            camera = self._cameras[cid] = _Camera.from_sensor(sensor)
            self._initial_cameras[cid] = (list(camera.offset), list(camera.rpy))
            self._rpc("set_camera_pose", camera_id=cid, offset_frd=camera.offset, rpy_rad=camera.rpy)
            self.sensors[cid] = {}
            for setting in sensor.get("capture-settings", []):
                kind = setting["image-type"]
                if kind in _IMAGE_TYPES and setting.get("capture-enabled", True):
                    suffix = _IMAGE_TYPES[kind]
                    topic = f"{self.sensors_topic}/{cid}/{suffix}"
                    self.sensors[cid][suffix] = topic
                    client._sources[topic] = (self, cid, kind)

    def _rpc(self, cmd, **params):
        return self.client._rpc(cmd, drone_id=self.name, **params)[0]

    def interval(self, camera):
        sensor = self._cameras.get(camera or "FrontCamera")
        return sensor.interval if sensor else _DEFAULT_INTERVAL

    # Godot spawns an API-controlled, armed vehicle.
    def enable_api_control(self):
        return True

    def disable_api_control(self):
        return True

    def is_api_control_enabled(self):
        return True

    def arm(self):
        return True

    def disarm(self):
        return True

    def get_landed_state(self):
        state = self._rpc("get_state")
        return 0 if float(state["pos_ned"][2]) > -0.35 else 1

    def reset_camera_pose(self, camera_id):
        with self._camera_lock:
            camera = self._cameras[camera_id]
            offset, rpy = self._initial_cameras[camera_id]
            self._rpc("set_camera_pose", camera_id=camera_id, offset_frd=list(offset), rpy_rad=list(rpy))
            camera.offset, camera.rpy = list(offset), list(rpy)
        return True

    def set_pose(self, pose, reset_kinematics=True):
        pos, rpy = _pose_args(pose)
        self._rpc("set_pose", pos_ned=pos, rpy_rad=rpy, reset_kinematics=reset_kinematics)
        if reset_kinematics:
            self._motion_id += 1
        return True

    def set_camera_pose(self, camera_id, pose, wait_for_pose_update=True):
        offset, rpy = _pose_args(pose)
        with self._camera_lock:
            camera = self._cameras[camera_id]
            self._rpc("set_camera_pose", camera_id=camera_id, offset_frd=offset, rpy_rad=rpy)
            camera.offset, camera.rpy = offset, rpy
        return True

    def get_images(self, camera_id, image_type_ids):
        types = list(map(int, image_type_ids))
        if not types or not set(types).issubset(_IMAGE_TYPES):
            raise ValueError(f"Unsupported image types: {types}")
        with self._camera_lock:
            camera = self._cameras[camera_id]
            header, payload = self.client._rpc(
                "get_images", drone_id=self.name, camera_id=camera_id, types=types,
                rgb_size=camera.rgb_size, depth_size=camera.depth_size, fov_h_deg=camera.fov,
            )
            extrinsics = camera.extrinsics(header)
        return _image_messages(header, payload, types, extrinsics)

    def get_ground_truth_kinematics(self):
        state = self._rpc("get_state")
        velocity = _xyz(state["vel_ned"])
        return {"time_stamp": int(state["sim_time_ns"]), "pose": _pose(state),
                "twist": {"linear": velocity}, "linear_velocity": velocity}

    def state_messages(self):
        state = self._rpc("get_state")
        messages = {"actual_pose": dict(_pose(state), time_stamp=int(state["sim_time_ns"]))}
        hit = state["collision"]
        # All three tasks count callbacks. Godot retains the last hit in state.
        if hit["has_collided"] and hit["time_stamp"] != self._last_collision:
            self._last_collision = hit["time_stamp"]
            messages["collision_info"] = dict(hit, position=_xyz(hit["pos_ned"]))
        return messages

    def cancel_last_task(self):
        self._motion_id += 1
        self._rpc("cancel_task")
        return True

    async def _motion(self, cmd, callback, *, duration=0., reached=None, timeout=0., heading=None, **params):
        """Dispatch on the first await. The returned task tracks completion."""
        self._motion_id += 1
        token = self._motion_id
        deadline = time.monotonic() + timeout

        async def wait_until(predicate):
            while token == self._motion_id:
                state = await asyncio.to_thread(self._rpc, "get_state")
                if token != self._motion_id or predicate(state):
                    return
                if time.monotonic() >= deadline:
                    self.cancel_last_task()
                    return
                await asyncio.sleep(.04)

        # The bridge has separate heading and position modes. Align first if
        # the caller supplied a fixed heading, sharing the overall timeout.
        if heading is not None:
            await asyncio.to_thread(self._rpc, "rotate_to_yaw", yaw_rad=float(heading))
        else:
            await asyncio.to_thread(self._rpc, cmd, **params)

        async def finish():
            try:
                if heading is not None:
                    await wait_until(lambda s: abs(math.remainder(s["rpy_rad"][2] - heading, math.tau)) <= .01)
                    if token == self._motion_id:
                        await asyncio.to_thread(self._rpc, cmd, **params)
                if reached is not None:
                    await wait_until(reached)
                if duration > 0:
                    await asyncio.sleep(duration)
            except asyncio.CancelledError:
                if token == self._motion_id and self.client._socket is not None:
                    self.cancel_last_task()
                raise
            result = token == self._motion_id
            if callback is not None:
                callback(result)
            return result

        return asyncio.create_task(finish(), name=f"{self.name}/{cmd}")

    async def hover_async(self, callback=None):
        return await self._motion("hover", callback)

    async def takeoff_async(self, timeout_sec=20, callback=None):
        # The bridge has no takeoff command. Climb 3 m relative to spawn.
        state = await asyncio.to_thread(self._rpc, "get_state")
        n, e, d = state["pos_ned"]
        return await self.move_to_position_async(n, e, d - 3., 2., timeout_sec=timeout_sec, callback=callback)

    async def land_async(self, timeout_sec=20, callback=None):
        state = await asyncio.to_thread(self._rpc, "get_state")
        n, e, _ = state["pos_ned"]
        return await self.move_to_position_async(n, e, -0.25, 1.5, timeout_sec=timeout_sec, callback=callback)

    async def move_by_velocity_z_async(self, v_north, v_east, z, duration=0.001, yaw_control_mode=0,
                                       yaw_is_rate=True, yaw=0., callback=None):
        state = await asyncio.to_thread(self._rpc, "get_state")
        cur_d = float(state["pos_ned"][2])
        v_down = max(-3.0, min(3.0, (float(z) - cur_d) * 1.5))
        return await self._velocity("ned", (v_north, v_east, v_down), duration, yaw_is_rate, yaw, callback)

    async def move_to_position_async(self, north, east, down, velocity, timeout_sec=3e38,
                                     yaw_control_mode=0, yaw_is_rate=True, yaw=0., lookahead=-1.,
                                     adaptive_lookahead=1., callback=None):
        target = list(map(float, (north, east, down)))
        return await self._motion("move_to_position", callback, pos_ned=target, velocity=float(velocity),
                                  timeout=timeout_sec, heading=None if yaw_is_rate else yaw,
                                  reached=lambda s: math.dist(s["pos_ned"], target) <= 0.15)

    async def rotate_to_yaw_async(self, yaw, timeout_sec=3e38, margin=math.radians(5.), yaw_rate=0., callback=None):
        def reached(state):
            return abs(math.remainder(state["rpy_rad"][2] - yaw, math.tau)) <= min(0.01, margin)
        return await self._motion("rotate_to_yaw", callback, yaw_rad=float(yaw), timeout=timeout_sec, reached=reached)

    async def _velocity(self, frame, velocity, duration, yaw_is_rate, yaw, callback):
        return await self._motion("set_velocity", callback, frame=frame, v=list(map(float, velocity)),
                                  duration_s=float(duration), duration=duration,
                                  yaw_is_rate=bool(yaw_is_rate), yaw=float(yaw))

    async def move_by_velocity_async(self, v_north, v_east, v_down, duration=0.001, yaw_control_mode=0,
                                     yaw_is_rate=True, yaw=0., callback=None):
        return await self._velocity("ned", (v_north, v_east, v_down), duration, yaw_is_rate, yaw, callback)

    async def move_by_velocity_body_frame_async(self, v_forward, v_right, v_down, duration=0.001,
                                                yaw_control_mode=0, yaw_is_rate=True, yaw=0., callback=None):
        return await self._velocity("body", (v_forward, v_right, v_down), duration, yaw_is_rate, yaw, callback)
