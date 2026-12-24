"""Collect RGB-D views from Drone1 in the local UE Survey maps."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"src"))
from common.godot_sim import GodotDrone as Drone, GodotSimClient as ProjectAirSimClient, GodotWorld as World, Pose, Quaternion, Vector3
from common.runtime import configure_client_log
from common.sensors import decode_image
from capture.collect_part_views import decode_rpc_depth

def station(row,far):
    x,y,z=row["origin_ue_m"]
    bx,by,bz=row["limits_m"]
    size=max(bx[1]-bx[0],by[1]-by[0],bz[1]-bz[0])
    if row["category"]=="runway":size=24
    # The container stacks occupy the landward side of these quay bays.
    offset=53 if far else 33
    key=row["target_id"]
    if key in {"TXH_Vehicle_003","TXH_Vehicle_005","TXH_Vehicle_007","TXH_Crane_004","TXH_Crane_006"}:
        offset=-62 if far else -39
    if key=="TXH_Vehicle_005" and not far:
        offset=41
    if row["variant"]=="canal-narrowboat":
        offset=64 if far else 106
    if row["variant"]=="sailing-yacht":
        offset=47 if far else 76
    if row["category"]=="tower" or key=="TXH_Crane_003":
        size*=1.13
    # Frame the visible hull and folded sails together instead of aiming at the keel.
    if row["variant"]=="sailing-yacht" and row["severity"]=="D2":
        yaw=math.radians(row["yaw_deg"])
        shift=sum(by)*.34
        x-=math.sin(yaw)*shift
        y+=math.cos(yaw)*shift
        offset=135 if far else 165
    distance=max(4.2,size*(1.88 if far else 1.02))
    angle=math.radians(row["yaw_deg"]+offset)
    aim=z+(max(0,bz[0])+bz[1])*.5
    # UE and the simulator share local X/Y. Camera is mounted 0.3 m below Drone1.
    loc=[x+distance*math.cos(angle),y+distance*math.sin(angle),
         -(aim+distance*math.tan(math.radians(30))+.3)]
    yaw=angle+math.pi
    return Pose({"translation":Vector3(dict(zip("xyz",loc))),
                 "rotation":Quaternion(dict(w=math.cos(yaw/2),x=0,y=0,z=math.sin(yaw/2))),
                 "frame_id":"DEFAULT_ID"})

def record(drone,folder,stem,pose=None):
    if pose is not None:
        # Use the camera position reported by the simulator, not just the commanded pose.
        goal=pose.translation.to_list()
        goal[2]+=.3
    for attempt in range(12):
        if pose is not None:
            if attempt%3==0:
                high=Pose({"translation":Vector3({"x":goal[0],"y":goal[1],"z":-85}),
                           "rotation":pose.rotation,"frame_id":"DEFAULT_ID"})
                drone.set_pose(high,reset_kinematics=True)
                time.sleep(.32)
            drone.set_pose(pose,reset_kinematics=True)
        time.sleep(.58 if not attempt else .32)
        try:
            frames=drone.get_images("FrontCamera",[0,2])
        except RuntimeError as exc:
            if "Timeout waiting for new captured_images" in str(exc):continue
            raise
        a,b=frames[0],frames[2]
        if pose is not None and math.dist(goal,[a["pos_"+k] for k in "xyz"])>1.5:continue
        if a["time_stamp"]!=b["time_stamp"]:continue
        rgb,_=decode_image(a)
        depth=decode_rpc_depth(b)
        if rgb.std()<3:continue
        folder.mkdir(exist_ok=True,parents=True)
        if not cv2.imwrite(str(folder/(stem+".jpg")),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise OSError(folder)
        np.savez_compressed(folder/(stem+".npz"),depth_m=depth.astype(np.float32))
        return dict(view=stem,time_stamp=int(a["time_stamp"]),camera_ned=[a["pos_"+k] for k in "xyz"],
                    camera_xyzw=[a["rot_"+k] for k in "xyzw"])
    raise RuntimeError("No synchronized RGB-D for "+str(folder))

async def sample_motion(drone,out):
    drone.enable_api_control()
    drone.arm()
    await (await drone.takeoff_async())
    await (await drone.move_by_velocity_async(0,0,-3,3))
    motion=await drone.move_by_velocity_async(2,0,0,3)
    track=[]
    for i in range(3):
        track.append(record(drone,out/"motion",f"frame{i}"))
    await motion
    await (await drone.hover_async())
    (out/"motion"/"track.json").write_text(json.dumps(track,indent=2))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site",choices=["airport","harbor"])
    cli.add_argument("--address",required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--only",nargs="+")
    cli.add_argument("--motion",action="store_true")
    args=cli.parse_args()
    out=args.out/args.site
    out.mkdir(exist_ok=True,parents=True)
    configure_client_log(out)
    rows=json.loads((root/"configs/missions/texel_survey90.json").read_text())["targets"]
    prefix="TXA" if args.site=="airport" else "TXH"
    rows=[r for r in rows if r["target_id"].startswith(prefix) and (not args.only or r["target_id"] in args.only)]
    if not rows:cli.error("No matching subjects")
    client=ProjectAirSimClient(args.address)
    try:
        client.connect()
        client.socket_services.recv_timeout=45000
        world=World(client,f"scene_texel_{args.site}.jsonc",sim_config_path=str(root/"configs/simulation"),delay_after_load_sec=3)
        drone=Drone(client,world,"Drone1")
        if args.motion:
            asyncio.run(sample_motion(drone,out))
            return
        index=out/"frames.jsonl"
        frames={}
        if args.only and index.exists():
            for line in index.read_text().splitlines():
                frame=json.loads(line)
                frames[frame["target_id"],frame["view"]]=frame
        for row in rows:
            key=row["target_id"]
            for far in (True,False):
                view="far" if far else "near"
                result=record(drone,out/key,view,station(row,far))
                result.update(target_id=key,severity=row["severity"],variant=row["variant"],method="set_pose")
                frames[key,view]=result
                temp=index.with_suffix(".tmp")
                temp.write_text("".join(json.dumps(f)+"\n" for f in frames.values()))
                temp.replace(index)
            print("SURVEY",key,flush=True)
    finally:
        client.disconnect()

if __name__=="__main__":main()
