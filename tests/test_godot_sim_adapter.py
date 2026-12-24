"""Exercise the Godot adapter over a real socket, including the task consumers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import socket
import socketserver
import struct
import sys
import threading
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.godot_sim import (
    GodotDrone, GodotSimClient, GodotWorld, create_sim_session, get_sim_classes, resolve_sim_backend,
)
from common.paths import SIMULATION_DIR
from common.sensors import decode, decode_image
from common.start_state import start_state_check
from coordination.visual_servo import NativeWindDriver, ServoFrameBuffer, _quat_to_rot
from harbor import indoor_entry, line_inspection, part_recheck
from harbor.recorder import HarborVideoRecorder


class Bridge:
    def __init__(self):
        self.requests = []
        self.scene = "airport"
        self.wind = [0., 0., 0.]
        self.collision = dict(has_collided=False, time_stamp=0, object_name="", pos_ned=[0., 0., 0.])
        self.vel = [0., 0., 0.]
        self.rgb = np.full((8, 12, 3), [210, 50, 24], np.uint8)
        self.depth = np.array([[2., 3.5, np.inf], [12., 7.25, 0.]])
        self.rgb_format = "jpeg"
        self.depth_encoding = "32FC1"
        self.freeze = False
        self.pending = None
        self.fault = None

    def requests_for(self, cmd):
        return [r for r in self.requests if r["cmd"] == cmd]

    def respond(self, req):
        self.requests.append(req)
        cmd = req["cmd"]
        response = dict(id=req["id"], ok=True)
        payload = b""
        if cmd == "ping":
            response.update(scene=self.scene, sim_time_ns=time.monotonic_ns())
        elif cmd == "load_scene":
            self.scene = req["scene"]
            response.update(scene=self.scene, target_count=3)
        elif cmd == "spawn_drone":
            self.pos = req["pos_ned"]
            self.rpy = [0., 0., math.radians(req["yaw_deg"])]
            response.update(drone_id=req["drone_id"])
        elif cmd == "set_pose":
            self.pos, self.rpy = req["pos_ned"], req["rpy_rad"]
        elif cmd == "set_wind":
            self.wind = req["wind_ned"]
        elif cmd == "get_wind":
            response["wind_ned"] = self.wind
        elif cmd in ("move_to_position", "rotate_to_yaw"):
            # The command ACK arrives before the simulated vehicle moves.
            self.pending = (time.monotonic() + .06, req)
        elif cmd in ("hover", "cancel_task", "set_velocity"):
            self.pending = None
        elif cmd == "get_state":
            if self.pending and time.monotonic() >= self.pending[0] and not self.freeze:
                move = self.pending[1]
                if move["cmd"] == "rotate_to_yaw":
                    self.rpy[2] = math.remainder(move["yaw_rad"], math.tau)
                else:
                    self.pos = move["pos_ned"]
                self.pending = None
            response.update(sim_time_ns=time.monotonic_ns(), pos_ned=self.pos, rpy_rad=self.rpy,
                            vel_ned=self.vel, collision=self.collision)
        elif cmd == "get_images":
            rgb = depth = b""
            if 0 in req["types"]:
                rgb = (cv2.imencode(".jpg", self.rgb[:, :, ::-1])[1].tobytes()
                       if self.rgb_format == "jpeg" else self.rgb.tobytes())
            if 2 in req["types"]:
                depth = self.depth.astype("<f2" if self.depth_encoding == "16FC1" else "<f4").tobytes()
            payload = rgb + depth
            response.update(sim_time_ns=time.monotonic_ns(), pos_ned=self.pos, rpy_rad=self.rpy,
                            rgb_format=self.rgb_format, rgb_len=len(rgb), rgb_w=self.rgb.shape[1], rgb_h=self.rgb.shape[0],
                            depth_encoding=self.depth_encoding, depth_len=len(depth), depth_w=self.depth.shape[1], depth_h=self.depth.shape[0],
                            payload_len=len(payload))
        elif cmd != "set_camera_pose":
            response.update(ok=False, error=f"Unknown command: {cmd}")
        if self.fault == "error":
            response.update(ok=False, error="模拟器错误")
        if self.fault == "id":
            response["id"] += 1
        if self.fault == "short_depth":
            response["depth_len"] -= 1
        return response, payload


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while prefix := self.rfile.read(4):
                length, = struct.unpack(">I", prefix)
                request = json.loads(self.rfile.read(length))
                self.rfile.read(request.get("payload_len", 0))
                response, data = self.server.bridge.respond(request)
                header = json.dumps(response, ensure_ascii=False).encode()
                frame = struct.pack(">I", len(header)) + header + data
                if self.server.bridge.fault == "eof":
                    self.request.sendall(frame[:8])
                    return
                # Split both the length and payload across writes.
                for chunk in (frame[:2], frame[2:14], frame[14:-3], frame[-3:]):
                    self.request.sendall(chunk)
        except ConnectionError:
            pass


@pytest.fixture
def server():
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as tcp:
        bridge = tcp.bridge = Bridge()
        bridge.port = tcp.server_address[1]
        thread = threading.Thread(target=tcp.serve_forever, args=(.01,))
        thread.start()
        try:
            yield bridge
        finally:
            tcp.shutdown()
            thread.join()


@pytest.fixture
def connected(server):
    client, world, cls = create_sim_session("godot", "127.0.0.1", server.port)
    client.connect()
    try:
        config = part_recheck._load_runtime_scene(
            SIMULATION_DIR / "scene_coastal_harbor.jsonc", capture_interval_s=.025,
        )
        world.load_scene(config)
        yield client, world, cls(client, world, "Drone1")
    finally:
        client.disconnect()


@pytest.mark.parametrize("module,extra", [
    (part_recheck, ["--mode", "verify-starts"]), (indoor_entry, []), (line_inspection, []),
])
def test_cli_backend_and_port(module, extra, monkeypatch):
    monkeypatch.delenv("UAV_SIM_BACKEND", raising=False)
    monkeypatch.delenv("GODOT_SIM_PORT", raising=False)
    args = ["--out", "unused", *extra]
    defaults = module.parse_args(args)
    assert (defaults.sim_backend, defaults.godot_port) == ("ue", 19890)
    import projectairsim
    assert get_sim_classes() == (projectairsim.ProjectAirSimClient, projectairsim.World, projectairsim.Drone)
    monkeypatch.setenv("UAV_SIM_BACKEND", "godot")
    monkeypatch.setenv("GODOT_SIM_PORT", "23456")
    env = module.parse_args(args)
    assert (env.sim_backend, env.godot_port) == ("godot", 23456)
    assert get_sim_classes() == (GodotSimClient, GodotWorld, GodotDrone)
    assert GodotSimClient().port == 23456
    explicit = module.parse_args([*args, "--sim-backend", "ue", "--godot-port", "23457"])
    assert (explicit.sim_backend, explicit.godot_port) == ("ue", 23457)
    with pytest.raises(ValueError):
        resolve_sim_backend("invalid")


@pytest.mark.parametrize("scene,expected", [
    ("scene_airport_multi6.jsonc", "airport"), ("CoastalHarbor", "coastal_harbor"),
    (SIMULATION_DIR / "scene_texel_airport.jsonc", "texel_airport"), ("texel_harbor", "texel_harbor"),
])
def test_world_config_paths_and_names(server, scene, expected):
    client = GodotSimClient("127.0.0.1", port=server.port)
    client.connect()
    try:
        assert client.ping()["scene"] == "airport"
        world = GodotWorld(client, scene)
        assert server.scene == expected
        actor = world.get_configuration()["actors"][0]
        assert isinstance(actor["robot-config"], dict)
        drone = GodotDrone(client, world, actor["name"])
        assert "scene_camera" in drone.sensors["Chase"]
        assert "depth_camera" in drone.sensors["FrontCamera"]
        assert server.requests_for("load_scene")[0]["reload"] is True
    finally:
        client.disconnect()


def test_spawn_pose_and_kinematics(connected, server):
    client, world, drone = connected
    assert drone.enable_api_control() and drone.arm()
    assert server.scene == "coastal_harbor"
    spawn, = server.requests_for("spawn_drone")
    assert spawn["pos_ned"] == [-390, -154, -1.5] and spawn["yaw_deg"] == -90
    cameras = {r["camera_id"]: r for r in server.requests_for("set_camera_pose")}
    assert cameras["Chase"]["offset_frd"] == [-3., 0., -1.5]
    assert cameras["Chase"]["rpy_rad"][1] == pytest.approx(math.radians(-26.5650511771))
    assert cameras["FrontCamera"]["rpy_rad"] == pytest.approx([0., -math.pi/6, 0.])
    assert drone.interval("FrontCamera") == .025
    assert drone.interval("Chase") == pytest.approx(.0333333)
    from projectairsim.types import Pose
    rpy = [.1, -.2, 2.9]
    quat = dict(zip("xyzw", Rotation.from_euler("xyz", rpy).as_quat()))
    pose = Pose(dict(translation=dict(x=1., y=2., z=-8.), rotation=quat))
    assert drone.set_pose(pose, reset_kinematics=False)
    assert server.requests_for("set_pose")[0]["reset_kinematics"] is False
    assert server.rpy == pytest.approx(rpy)
    server.vel = [.1, -.2, .3]
    state = drone.get_ground_truth_kinematics()
    assert state["pose"]["orientation"] == pytest.approx(quat)
    assert state["twist"]["linear"] == dict(x=.1, y=-.2, z=.3)
    assert isinstance(state["time_stamp"], int)
    assert start_state_check(state, dict(position_ned_m=[1., 2., -8.], yaw_deg=math.degrees(2.9),
                                         position_tolerance_m=.01, yaw_tolerance_deg=.01,
                                         speed_tolerance_mps=.5, tilt_tolerance_deg=12.))["passed"]
    assert world.set_wind_velocity(2., -1., .5)
    assert world.get_wind_velocity() == (2., -1., .5)


@pytest.mark.parametrize("rgb_format,depth_encoding", [("jpeg", "32FC1"), ("rgb8", "16FC1")])
def test_rpc_frames_and_capture_metadata(connected, server, rgb_format, depth_encoding, tmp_path):
    _, _, drone = connected
    server.rgb_format, server.depth_encoding = rgb_format, depth_encoding
    assert drone.set_camera_pose("FrontCamera", part_recheck._camera_pose(-90, x=1., y=2., z=.4))
    assert server.requests_for("set_camera_pose")[-1]["rpy_rad"] == pytest.approx([0., -math.pi/2, 0.])
    frames = drone.get_images("FrontCamera", [0, 2])
    request = server.requests_for("get_images")[-1]
    assert request["rgb_size"] == [1920, 1080] and request["depth_size"] == [640, 360]
    assert request["fov_h_deg"] == 90
    assert set(frames) == {0, 2}
    assert frames[0]["time_stamp"] == frames[2]["time_stamp"]
    assert frames[0]["encoding"] == "RGB" and frames[2]["encoding"] == "16FC1"
    assert all(isinstance(msg["data"], bytes) for msg in frames.values())
    np.testing.assert_allclose(decode_image(frames[0])[0], server.rgb, atol=2 if rgb_format == "jpeg" else 0)
    np.testing.assert_array_equal(decode(frames[2])[..., 0], server.depth)
    np.testing.assert_allclose(_quat_to_rot(frames[2]), Rotation.from_euler("xyz", [0, -90, -90],
                                                                         degrees=True).as_matrix(), atol=1e-12)
    capture = part_recheck._capture_rgbd(drone, "FrontCamera", tmp_path / "capture", require_usable=False)
    assert capture["cam_pos_ned"] == [-388., -155., -1.1]
    assert capture["time_stamp_rgb"] == capture["time_stamp_depth"]
    assert set(drone.get_images("FrontCamera", [2])) == {2}
    assert set(drone.get_images("Chase", [0])) == {0}


def test_motion_callbacks_double_await_and_cancellation(connected, server):
    _, _, drone = connected

    async def exercise():
        assert await part_recheck._await_task(lambda cb: drone.takeoff_async(timeout_sec=2, callback=cb))
        assert server.pos == [-390., -154., -4.5]
        results = []
        task = await drone.move_to_position_async(6, 7, -3, 2.5, timeout_sec=1, callback=results.append)
        assert isinstance(task, asyncio.Task) and not task.done()
        assert results == []
        assert await task is True and results == [True]
        assert server.pos == [6, 7, -3]
        assert await (await drone.rotate_to_yaw_async(2*math.pi + .6, timeout_sec=1))
        assert server.rpy[2] == pytest.approx(.6)
        scan = await drone.move_to_position_async(7, 8, -4, 2, yaw_is_rate=False, yaw=-1.2, timeout_sec=2)
        assert not scan.done()
        assert await scan
        assert server.pos == [7, 8, -4] and server.rpy[2] == pytest.approx(-1.2)
        assert await (await drone.hover_async())
        pulse = await drone.move_by_velocity_body_frame_async(2, -.5, 1, duration=.08, yaw=.3)
        assert isinstance(pulse, asyncio.Task) and not pulse.done()
        assert await pulse
        assert await part_recheck._await_task(
            lambda cb: drone.move_by_velocity_async(1, 2, 3, duration=.02, yaw_is_rate=False, yaw=-1, callback=cb)
        )
        body, ned = server.requests_for("set_velocity")
        assert (body["frame"], body["v"], body["duration_s"], body["yaw_is_rate"], body["yaw"]) == (
            "body", [2, -.5, 1], .08, True, .3)
        assert (ned["frame"], ned["v"], ned["duration_s"], ned["yaw_is_rate"], ned["yaw"]) == (
            "ned", [1, 2, 3], .02, False, -1)
        # Visual servo can dispatch a pulse without awaiting its completion.
        previous = await drone.move_by_velocity_async(0, 1, 0, duration=.1)
        assert await (await drone.hover_async())
        assert await previous is False
        server.freeze = True
        pending = await drone.move_to_position_async(0, 0, 0, 2)
        assert drone.cancel_last_task()
        assert await pending is False
        assert await part_recheck._await_task(
            lambda cb: drone.rotate_to_yaw_async(-1., timeout_sec=.05, callback=cb)
        ) is False
        assert len(server.requests_for("cancel_task")) == 2
        blocked = await drone.move_to_position_async(10, 20, -30, 2)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(blocked, timeout=.05)
        assert server.pending is None

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))


def test_topics_callbacks_unsubscribe_and_reload(connected, server):
    client, world, drone = connected
    topics = {**drone.robot_info, **drone.sensors["FrontCamera"]}
    seen = {key: [] for key in topics}
    events = {key: threading.Event() for key in topics}

    def listen(topic, msg):
        key = topic.split("/")[-1]
        seen[key].append(msg)
        events[key].set()

    for topic in topics.values():
        client.subscribe(topic, listen)
    for key in ("scene_camera", "depth_camera", "actual_pose"):
        assert events[key].wait(2)
    assert not seen["collision_info"]
    assert seen["actual_pose"][0]["position"]["z"] == -1.5
    assert decode_image(seen["scene_camera"][0])[0].shape == server.rgb.shape
    np.testing.assert_array_equal(decode(seen["depth_camera"][0])[..., 0], server.depth)
    server.collision = dict(has_collided=True, time_stamp=77, object_name="桥", pos_ned=[1, 2, 3])
    assert events["collision_info"].wait(2)
    for _ in range(3):
        events["actual_pose"].clear()
        assert events["actual_pose"].wait(2)
    assert len(seen["collision_info"]) == 1
    assert seen["collision_info"][0]["position"] == dict(x=1., y=2., z=3.)
    assert seen["collision_info"][0]["object_name"] == "桥"
    client.unsubscribe(topics["scene_camera"])
    client.unsubscribe([topics["depth_camera"], topics["actual_pose"], topics["collision_info"]])
    counts = {key: len(items) for key, items in seen.items()}
    time.sleep(.1)
    assert counts == {key: len(items) for key, items in seen.items()}
    client.subscribe(topics["actual_pose"], listen)
    world.load_scene("TexelAirport")
    n = len(seen["actual_pose"])
    time.sleep(.08)
    assert len(seen["actual_pose"]) == n
    assert GodotDrone(client, world, "Drone1").get_ground_truth_kinematics()["pose"]["position"]["z"] == -2.


def test_recorder_and_servo_share_synchronized_capture(connected, server, tmp_path):
    client, _, drone = connected
    recorder = HarborVideoRecorder(tmp_path / "sim.mp4", encode_h264=False)
    recorder.attach_streams(client, drone)
    buffer = ServoFrameBuffer(client, drone, "target", recorder=recorder)
    buffer.start()
    try:
        async def exercise():
            after = 0
            for _ in range(3):
                pair = await buffer.next_pair(after, timeout_s=2, max_skew_ns=0)
                assert pair is not None
                rt, rgb, dt, depth = pair
                assert rt == dt and rt > after
                assert rgb["encoding"] == "RGB" and depth["encoding"] == "16FC1"
                after = rt
        asyncio.run(exercise())
        assert recorder._altitude_m == 1.5
    finally:
        buffer.stop()
        stats = recorder.stop()
    assert stats["rx_counts"]["front"] >= 3 and stats["rx_counts"]["chase"] >= 1
    assert any(r["types"] == [0, 2] for r in server.requests_for("get_images"))


def test_concurrent_sensor_wind_and_rpc_traffic(connected, server):
    client, world, drone = connected
    buffer = ServoFrameBuffer(client, drone, "target")
    buffer.start()
    driver = NativeWindDriver(world, base_ned_mps=(1., 2., 0.), profile="sine", gust_amp_mps=.2, update_hz=40)

    def worker(index):
        for _ in range(25):
            if index == 0:
                assert len(world.get_wind_velocity()) == 3
            elif index == 1:
                assert drone.get_ground_truth_kinematics()["pose"]["position"]["x"] == -390
            elif index == 2:
                assert drone.get_images("FrontCamera", [0, 2])[0]["width"] == 12
            else:
                assert client.ping()["scene"] == "coastal_harbor"

    async def exercise():
        driver.start()
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [asyncio.get_running_loop().run_in_executor(pool, worker, i) for i in range(4)]
                await asyncio.gather(*futures)
            assert await buffer.next_pair(0, max_skew_ns=0)
            await asyncio.sleep(.1)
        finally:
            buffer.stop()
            await driver.stop()

    asyncio.run(exercise())
    assert len(driver.samples) >= 2 and world.get_wind_velocity() == (0., 0., 0.)
    client.disconnect()
    ids = [req["id"] for req in server.requests]
    assert ids == list(range(1, 1 + len(ids)))


@pytest.mark.parametrize("fault", ["id", "eof"])
def test_bad_stream_disconnects(connected, server, fault):
    client, _, _ = connected
    server.fault = fault
    with pytest.raises(ConnectionError):
        client.ping()
    with pytest.raises(ConnectionError, match="disconnected"):
        client.ping()


def test_consumes_error_payload_and_rejects_bad_lengths(connected, server):
    client, _, drone = connected
    server.fault = "error"
    with pytest.raises(RuntimeError, match="模拟器错误"):
        drone.get_images("FrontCamera", [0, 2])
    server.fault = "short_depth"
    with pytest.raises(RuntimeError, match="lengths"):
        drone.get_images("FrontCamera", [0, 2])
    server.fault = None
    assert client.ping()["scene"] == "coastal_harbor"


@pytest.mark.parametrize("module,mission,extra,output,key", [
    (part_recheck, part_recheck.DEFAULT_CONFIG, ["--mode", "verify-starts", "--views", "direct"],
     "starts_check.json", "starts"),
    (indoor_entry, indoor_entry.DEFAULT_INDOOR_CONFIG, ["--mode", "measure"], "summary.json", "targets"),
    (line_inspection, line_inspection.DEFAULT_LINE_CONFIG, [], "summary.json", "frames"),
])
def test_task_cli_through_capture(server, module, mission, extra, output, key, tmp_path, monkeypatch):
    """Use the default missions with one target or a two-point scan, without model services."""
    cfg = json.loads(mission.read_text())
    if "targets" in cfg:
        cfg["targets"] = cfg["targets"][:1]
    else:
        cfg["line_spec"]["sample_spacing_m"] = cfg["line_spec"]["s_max_m"]
    path = tmp_path / "mission.json"
    path.write_text(json.dumps(cfg))
    server.rgb = np.full((1080, 1920, 3), [180, 95, 22], np.uint8)
    server.depth = np.full((360, 640), 20., np.float32)
    # Leave the process-wide projectairsim logger intact.
    monkeypatch.setattr(module, "configure_client_log", lambda *_: None)
    module.main(["--config", str(path), "--out", str(tmp_path), "--sim-backend", "godot",
                 "--address", "127.0.0.1", "--godot-port", str(server.port), *extra])
    report = json.loads((tmp_path / output).read_text())
    assert len(report[key]) == (2 if key == "frames" else 1)
    assert server.requests_for("set_pose") and server.requests_for("get_images")
    assert list(tmp_path.rglob("*.npz"))


def test_lazy_world_and_relative_robot_jsonc(server, tmp_path):
    robot = tmp_path / "robot.jsonc"
    robot.write_text("""{
        // Distinct settings to detect accidental use of defaults.
        "sensors": [{"id": "FrontCamera", "type": "camera", "capture-interval": 0.125,
            "origin": {"xyz": "1 2 3", "rpy-deg": "10 -20 30"},
            "capture-settings": [
                {"image-type": 0, "width": 800, "height": 600, "fov-degrees": 73},
                {"image-type": 2, "width": 400, "height": 300}
            ]
        }]
    }""")
    path = tmp_path / "scene_airport_custom.jsonc"
    path.write_text(json.dumps({"actors": [{"name": "Scout", "robot-config": robot.name}]}))
    client = GodotSimClient("127.0.0.1", server.port)
    client.connect()
    try:
        world = GodotWorld.__new__(GodotWorld)
        world.client = client
        world.load_scene(path, reload=False)
        drone = GodotDrone(client, world, "Scout")
        assert server.scene == "airport"
        assert server.requests_for("load_scene")[0]["reload"] is False
        assert drone.interval("FrontCamera") == .125
        camera, = server.requests_for("set_camera_pose")
        assert camera["offset_frd"] == [1., 2., 3.]
        assert camera["rpy_rad"] == pytest.approx(np.deg2rad([10., -20., 30.]))
        drone.get_images("FrontCamera", [0, 2])
        frame, = server.requests_for("get_images")
        assert frame["rgb_size"] == [800, 600] and frame["depth_size"] == [400, 300]
        assert frame["fov_h_deg"] == 73
    finally:
        client.disconnect()
