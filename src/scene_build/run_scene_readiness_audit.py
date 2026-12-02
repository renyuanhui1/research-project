"""WSL launcher for read-only Airport/CoastalHarbor readiness measurements."""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(path):
    return subprocess.check_output(['wslpath','-w',str(path.resolve())],text=True).strip()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=('Airport','CoastalHarbor'))
    parser.add_argument('--line-siting',action='store_true',help='Airport fine runway/hardstand sampling; no FBX exports')
    parser.add_argument('--root',type=Path,default=Path('/mnt/d/research-staging/scene-readiness-20261202'))
    parser.add_argument('--project',type=Path,default=Path('/mnt/d/Program Files/Epic Games/Project_5.2/project_520/project_520.uproject'))
    parser.add_argument('--editor',type=Path,default=Path('/mnt/d/Program Files/Epic Games/UE_5.2/Engine/Binaries/Win64/UnrealEditor.exe'))
    args=parser.parse_args()
    if args.line_siting and args.scene!='Airport':parser.error('--line-siting requires Airport')
    args.root.mkdir(parents=True,exist_ok=True)
    lock=args.root/'ue-stage.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(fd)
    try:
        result=subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',
            '$p=Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue; if($p){$p | Select-Object -ExpandProperty Id}; exit 0'],
            check=True,capture_output=True,text=True)
        assert not result.stdout.strip(),'Unreal Editor already running: '+result.stdout.strip()
        run_id=uuid.uuid4().hex
        run=args.root/(args.scene+'-'+run_id)
        scripts=run/'scripts';results=run/'results';exports=run/'exports'
        for path in (scripts,results,exports):path.mkdir(parents=True)
        repo=Path(__file__).resolve().parents[2]
        source=Path(__file__).with_name('scene_readiness_audit.py')
        ast.parse(source.read_text(encoding='utf8'),filename=str(source))
        shutil.copy2(source,scripts/source.name)
        catalog=repo/'data/metadata/scene_targets'/('airport.json' if args.scene=='Airport' else 'coastal_harbor.json')
        frozen=scripts/'catalog.json';shutil.copy2(catalog,frozen)
        mapfile=args.project.parent/'Content'/args.scene/'Maps'/(args.scene+'.umap')
        before=digest(mapfile)
        config=dict(scene=args.scene,run_id=run_id,results=windows(results),exports=windows(exports),catalog=windows(frozen),line_siting=args.line_siting)
        (scripts/'readiness-config.json').write_text(json.dumps(config),encoding='utf8')
        logfile=results/'ue.log'
        command=[str(args.editor),windows(args.project),'/Game/'+args.scene+'/Maps/'+args.scene,
            '-nullrhi','-unattended','-nop4','-nosplash',
            '-ExecutePythonScript='+windows(scripts/source.name),'-abslog='+windows(logfile)]
        with (results/'stdout.log').open('w') as output:
            completed=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
        after=digest(mapfile)
        evidence=results/(args.scene+'-audit.json')
        error=results/(args.scene+'-error.json')
        assert before==after,'Read-only stage changed map'
        assert completed.returncode==0 and evidence.exists() and not error.exists(),str(error if error.exists() else logfile)
        data=json.loads(evidence.read_text(encoding='utf8'))
        assert data['run_id']==run_id and data['read_only'] and not data['map_saved']
        summary=dict(scene=args.scene,run_id=run_id,results=str(results),exports=str(exports),
            map_sha256=before,catalog_sha256=digest(frozen),source_script_sha256=digest(source),
            exit_code=completed.returncode,map_unchanged=True)
        (run/'launcher.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        (args.root/(args.scene+'-latest.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
        print('SCENE_READINESS_AUDIT_OK',json.dumps(summary),flush=True)
    finally:lock.unlink()


if __name__=='__main__':main()
