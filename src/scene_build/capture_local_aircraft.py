"""Capture the saved 24-aircraft display in a dedicated rendering UE process."""
import ast
import json
import sys
import time
import traceback
from pathlib import Path
import unreal as u

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
tree=ast.parse((BASE/'airport_local_aircraft.py').read_text(encoding='utf8'))
LAYOUT=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='LAYOUT' for t in n.targets))
CFG=json.loads((BASE/'local-aircraft-config.json').read_text())
ROOT=Path(CFG['results'])
OUT=ROOT/'ue-display'
OUT.mkdir(exist_ok=True)
rows=json.loads((ROOT/'display-verify.json').read_text())['actors']
source=json.loads((Path(CFG['source'])/'local-aircraft-geometry.json').read_text())
evidence={r['replacement']:r for r in source}
editor=u.get_editor_subsystem(u.UnrealEditorSubsystem)
actors={a.get_actor_label():a for a in u.get_editor_subsystem(u.EditorActorSubsystem).get_all_level_actors()}
jobs=[('display-overview',None,'grid')]
for r in rows:
    jobs.append((r['label']+'_overview',r,'overview'))
    if r['severity']!='D0':
        jobs.append((r['label']+'_detail',r,'detail'))
index=0
phase='pose'
now=time.monotonic()
views=[]
previous_image_stamp=0


def tick(_dt):
    global index,phase,now,previous_image_stamp
    try:
        if time.monotonic()-now<(2 if phase=='pose' else 1.5):
            return
        key,row,kind=jobs[index]
        file=OUT/(key+'.png')
        if phase=='pose':
            if kind=='grid':
                aim=u.Vector(31400,18500,0)
                eye=aim+u.Vector(13000,-19000,23000)
            else:
                a=actors[row['label']]
                center,extent=a.get_actor_bounds(False)
                span=max(extent.x,extent.y)
                aim=center
                eye=center+u.Vector(span*1.7,-span*2.1,span*1.9)
                if kind=='detail':
                    r=evidence[row['label']]
                    dx,dy,rx,ry,_=LAYOUT[row['model']][0]
                    sx,sy,_=r['dimensions_m']
                    factor=.65 if row['severity']=='D1' else 1
                    # UE's FBX scene conversion keeps X and mirrors Blender Y.
                    pos=a.get_actor_location()
                    aim=pos+u.Vector(dx*sx*100,-dy*sy*100,r['evidence']['local_skin_heights_m'][0]*100)
                    distance=max(340,max(rx*sx,ry*sy)*factor*420)
                    eye=aim+u.Vector(distance*.7,-distance*.62,distance*.85)
            editor.set_level_viewport_camera_info(eye,u.MathLibrary.find_look_at_rotation(eye,aim))
            views.append(dict(file=file.name,eye=list(eye.to_tuple()),aim=list(aim.to_tuple())))
            phase='capture'
        elif phase=='capture':
            previous_image_stamp=file.stat().st_mtime_ns if file.exists() else 0
            u.AutomationLibrary.take_high_res_screenshot(1200,800,file.as_posix(),delay=.3)
            phase='wait'
        elif file.exists() and file.stat().st_size>1000 and file.stat().st_mtime_ns>previous_image_stamp:
            index+=1
            if index==len(jobs):
                (OUT/'views.json').write_text(json.dumps(views,indent=2))
                u.unregister_slate_post_tick_callback(callback)
                u.SystemLibrary.quit_editor()
                return
            phase='pose'
        elif time.monotonic()-now>35:
            raise RuntimeError('Screenshot failed: '+key)
        else:
            return
        now=time.monotonic()
    except Exception:
        (OUT/'error.txt').write_text(traceback.format_exc())
        u.unregister_slate_post_tick_callback(callback)
        u.SystemLibrary.quit_editor()


u.AutomationLibrary.finish_loading_before_screenshot()
now=time.monotonic()
callback=u.register_slate_post_tick_callback(tick)
