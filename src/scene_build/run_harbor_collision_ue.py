"""Exclusive staged launcher for one validated harbor collision-only candidate."""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def windows(p):return subprocess.check_output(['wslpath','-w',str(p.resolve())],text=True).strip()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('inventory','diagnose','stage','test','apply','verify'))
    p.add_argument('--root',type=Path,default=Path('/mnt/d/research-staging/harbor-collision-20261202'))
    p.add_argument('--source',type=Path,default=Path('/mnt/d/research-staging/scene-readiness-20261202/collision-candidates-conservative'))
    p.add_argument('--project',type=Path,default=Path('/mnt/d/Program Files/Epic Games/Project_5.2/project_520/project_520.uproject'))
    p.add_argument('--editor',type=Path,default=Path('/mnt/d/Program Files/Epic Games/UE_5.2/Engine/Binaries/Win64/UnrealEditor.exe'))
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    lock=a.root/'ue-stage.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    try:
        done=subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',
            '$p=Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue;if($p){$p.Id};exit 0'],check=True,capture_output=True,text=True)
        assert not done.stdout.strip(),'Unreal Editor already running: '+done.stdout.strip()
        scripts=a.root/'scripts';results=a.root/'results';scripts.mkdir(exist_ok=True);results.mkdir(exist_ok=True)
        source=Path(__file__).with_name('harbor_collision_apply.py');ast.parse(source.read_text(encoding='utf8'));shutil.copy2(source,scripts/source.name)
        mapfile=a.project.parent/'Content/CoastalHarbor/Maps/CoastalHarbor.umap';before=sha(mapfile)
        frozen=scripts/'harbor-before.json'
        if a.mode=='inventory':
            assert not frozen.exists() and not (results/'scene-before.json').exists()
            shutil.copy2(Path(__file__).resolve().parents[2]/'data/metadata/scene_targets/coastal_harbor.json',frozen)
            shutil.copy2(mapfile,a.root/'CoastalHarbor-before-collision.umap')
            shutil.copy2(a.project.parent/'SourceArt/CoastalHarbor/ResearchRoster/targets.json',scripts/'windows-targets-before.json')
        assert frozen.exists()
        if a.mode in ('diagnose','stage','test','apply'):assert before==sha(a.root/'CoastalHarbor-before-collision.umap')
        if a.mode=='verify':assert before==json.loads((results/'apply-launcher.json').read_text())['map_after_sha256']
        run_id=uuid.uuid4().hex
        (scripts/'collision-config.json').write_text(json.dumps(dict(mode=a.mode,run_id=run_id,results=windows(results),source=windows(a.source))),encoding='utf8')
        evidence=results/(a.mode+'.json');error=results/(a.mode+'-error.json')
        if error.exists():error.rename(results/(a.mode+'-error-'+uuid.uuid4().hex+'.json'))
        log=results/(a.mode+'-'+run_id+'.log')
        level='/Engine/Maps/Entry' if a.mode in ('diagnose','stage') else '/Game/CoastalHarbor/Maps/CoastalHarbor'
        command=[str(a.editor),windows(a.project),level,'-nullrhi','-unattended','-nop4','-nosplash',
            '-ExecutePythonScript='+windows(scripts/source.name),'-abslog='+windows(log)]
        with (results/(a.mode+'-'+run_id+'-stdout.log')).open('w') as f:done=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        after=sha(mapfile)
        if a.mode!='apply':assert before==after,'Read-only stage changed map'
        if done.returncode or error.exists() or not evidence.exists():raise RuntimeError(error.read_text() if error.exists() else str(log))
        assert json.loads(evidence.read_text())['run_id']==run_id
        summary=dict(run_id=run_id,map_before_sha256=before,map_after_sha256=after,exit_code=done.returncode,log=str(log))
        (results/(a.mode+'-launcher.json')).write_text(json.dumps(summary,indent=2)+'\n')
        print('HARBOR_COLLISION_OK',a.mode,json.dumps(summary),flush=True)
    finally:lock.unlink()


if __name__=='__main__':main()
