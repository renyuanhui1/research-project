"""WSL launcher for aircraft asset imports and distributed evaluation stages."""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path


def windows(path):
    return subprocess.check_output(['wslpath','-w',str(Path(path).resolve())],text=True).strip()


def evaluation_stage(args):
    repo=Path(__file__).resolve().parents[2]
    staging=args.staging/'evaluation'
    staging.mkdir(exist_ok=True)
    lock=staging/'ue-stage.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(fd)
    try:
        powershell='/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
        check=subprocess.run([powershell,'-NoProfile','-Command',
            "$p=Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue; if($p){$p | Select-Object -ExpandProperty Id}; exit 0"],
            capture_output=True,text=True,check=True)
        if check.stdout.strip():
            raise RuntimeError('Unreal Editor is already running: '+check.stdout.strip())
        scripts=staging/'scripts'
        results=staging/'results'
        scripts.mkdir(exist_ok=True)
        results.mkdir(exist_ok=True)
        for name in ('airport_evaluation.py','research_roster.py','airport_local_aircraft.py'):
            source_script=Path(__file__).parent/name
            ast.parse(source_script.read_text(encoding='utf8'),filename=name)
            shutil.copy2(source_script,scripts/name)
        for name,source in (('airport-evaluation-input.json',repo/'data/metadata/scene_targets/airport.json'),
                            ('airport-display-input.json',repo/'data/metadata/scene_targets/airport_appearance_display.json')):
            target=scripts/name
            # Freeze input identity before migration; subsequent verify must not
            # reinterpret the new 53-target catalog as the original 36 targets.
            if not target.exists():
                if args.mode!='evaluation-inventory':
                    raise RuntimeError('Missing migration baseline: '+str(target))
                catalog=json.loads(source.read_text(encoding='utf8'))
                if name=='airport-evaluation-input.json':
                    assert len(catalog['targets'])==36, 'Inventory requires the original pre-migration roster'
                shutil.copy2(source,target)
        run_id=uuid.uuid4().hex
        config=dict(mode=args.mode,source=windows(args.staging/'production-library'),
                    results=windows(results),run_id=run_id,quit=True)
        (scripts/'local-aircraft-config.json').write_text(json.dumps(config),encoding='utf8')
        map_file=args.project.parent/'Content/Airport/Maps/Airport.umap'
        before=hashlib.sha256(map_file.read_bytes()).hexdigest()
        if args.mode in ('evaluation-apply','evaluation-normalize'):
            backup=staging/('Airport-before-evaluation.umap' if args.mode=='evaluation-apply' else 'Airport-before-normalize.umap')
            if not backup.exists():
                shutil.copy2(map_file,backup)
            assert hashlib.sha256(backup.read_bytes()).hexdigest()==before, 'Map differs from backup'
            assert (results/'scene-before-evaluation.json').exists()
        evidence=results/(args.mode+'.json')
        error=results/(args.mode+'-error.json')
        if error.exists():
            error.rename(error.with_name(error.stem+'-'+str(time.time_ns())+error.suffix))
        capture=args.mode=='evaluation-capture'
        execution=('-ExecCmds=py '+windows(scripts/'airport_evaluation.py').replace('\\','/')) if capture else ('-ExecutePythonScript='+windows(scripts/'airport_evaluation.py'))
        log=results/(args.mode+'-'+run_id+'.log')
        command=[str(args.editor),windows(args.project),'/Game/Airport/Maps/Airport',
                 '-unattended','-nop4','-nosplash',execution,'-abslog='+windows(log)]
        if not capture:
            command.append('-nullrhi')
        with (results/(args.mode+'-'+run_id+'-stdout.log')).open('w') as output:
            completed=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
        if completed.returncode or error.exists() or not evidence.exists():
            if error.exists():
                print(error.read_text(encoding='utf8'))
            raise RuntimeError(f'UE {args.mode} failed; exit={completed.returncode}; log={log}')
        report=json.loads(evidence.read_text(encoding='utf8'))
        assert report['run_id']==run_id, 'Missing fresh result'
        after=hashlib.sha256(map_file.read_bytes()).hexdigest()
        if args.mode not in ('evaluation-apply','evaluation-normalize'):
            assert before==after, 'Read-only stage changed map'
        (results/(args.mode+'-launcher.json')).write_text(json.dumps(dict(run_id=run_id,
            map_before_sha256=before,map_after_sha256=after,exit_code=completed.returncode,log=str(log)),indent=2),encoding='utf8')
        print('UE_AIRPORT_EVALUATION_OK',args.mode,str(evidence),flush=True)
    finally:
        lock.unlink()


def visibility_stage(args):
    """Keep the new mesh revision separate from frozen migration evidence."""
    staging=Path('/mnt/d/research-staging/aircraft-visibility-20261202')
    scripts,results=staging/'scripts',staging/'results'
    scripts.mkdir(parents=True,exist_ok=True)
    results.mkdir(exist_ok=True)
    lock=staging/'ue-stage.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(fd)
    try:
        check=subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',
            '$p=Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue; if($p){$p | Select-Object -ExpandProperty Id}; exit 0'],
            check=True,capture_output=True,text=True)
        assert not check.stdout.strip(), 'Unreal Editor is already running: '+check.stdout.strip()
        mode=args.mode.removeprefix('visibility-')
        for name in ('airport_visibility_apply.py','research_roster.py'):
            source=Path(__file__).parent/name
            ast.parse(source.read_text(encoding='utf8'),filename=name)
            shutil.copy2(source,scripts/name)
        baseline=scripts/'airport-before.json'
        if not baseline.exists():
            assert mode=='inventory', 'Start with visibility-inventory'
            shutil.copy2(Path(__file__).resolve().parents[2]/'data/metadata/scene_targets/airport.json',baseline)
        map_file=args.project.parent/'Content/Airport/Maps/Airport.umap'
        before=hashlib.sha256(map_file.read_bytes()).hexdigest()
        backup=staging/'Airport-before-visibility.umap'
        if mode=='inventory' and not backup.exists():shutil.copy2(map_file,backup)
        if mode=='apply':
            previous=results/'apply-launcher.json'
            if previous.exists():
                prior=json.loads(previous.read_text(encoding='utf8'))
                assert prior['map_after_sha256']==before, 'Map differs from last verified revision'
                assert (results/'scene-after.json').exists() and (results/'apply.json').exists()
                iteration=staging/('Airport-before-refinement-'+before[:12]+'.umap')
                if not iteration.exists():shutil.copy2(map_file,iteration)
                assert hashlib.sha256(iteration.read_bytes()).hexdigest()==before
            else:
                assert hashlib.sha256(backup.read_bytes()).hexdigest()==before, 'Map differs from revision backup'
        run_id=uuid.uuid4().hex
        config=dict(mode=mode,run_id=run_id,results=windows(results),
            local_source=windows(staging/'local-library'),original_source=windows(staging/'original-library'))
        (scripts/'visibility-config.json').write_text(json.dumps(config),encoding='utf8')
        evidence,error=results/(mode+'.json'),results/(mode+'-error.json')
        if error.exists():error.rename(error.with_name(error.stem+'-'+str(time.time_ns())+error.suffix))
        capture=mode.startswith('capture')
        execution=('-ExecCmds=py '+windows(scripts/'airport_visibility_apply.py').replace('\\','/')) if capture else ('-ExecutePythonScript='+windows(scripts/'airport_visibility_apply.py'))
        level='/Engine/Maps/Entry' if mode=='import' else '/Game/Airport/Maps/Airport'
        log=results/(mode+'-'+run_id+'.log')
        command=[str(args.editor),windows(args.project),level,'-unattended','-nop4','-nosplash',execution,'-abslog='+windows(log)]
        if not capture:command.append('-nullrhi')
        with (results/(mode+'-'+run_id+'-stdout.log')).open('w') as output:
            completed=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
        if completed.returncode or error.exists() or not evidence.exists():
            if error.exists():print(error.read_text(encoding='utf8'))
            raise RuntimeError(f'Visibility {mode} failed: exit={completed.returncode}; log={log}')
        report=json.loads(evidence.read_text(encoding='utf8'))
        assert report['run_id']==run_id,'Missing fresh visibility evidence'
        after=hashlib.sha256(map_file.read_bytes()).hexdigest()
        if mode!='apply':assert before==after,'Read-only visibility stage changed map'
        (results/(mode+'-launcher.json')).write_text(json.dumps(dict(run_id=run_id,map_before_sha256=before,
            map_after_sha256=after,exit_code=completed.returncode,log=str(log)),indent=2),encoding='utf8')
        print('AIRCRAFT_VISIBILITY_OK',mode,flush=True)
    finally:
        lock.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('inventory','import','apply','verify','capture',
                        'evaluation-inventory','evaluation-apply','evaluation-verify','evaluation-capture',
                        'evaluation-surfaces','evaluation-normalize',
                        'visibility-inventory','visibility-import','visibility-apply','visibility-verify','visibility-capture','visibility-capture-before','visibility-surfaces'))
    parser.add_argument('--models',nargs='+',choices=('f-22','f-16','a-10','mig-29','su-35','su-57','f-15','f-35'))
    parser.add_argument('--staging',type=Path,default=Path('/mnt/d/research-staging/aircraft-textured-20261201'))
    parser.add_argument('--project',type=Path,default=Path('/mnt/d/Program Files/Epic Games/Project_5.2/project_520/project_520.uproject'))
    parser.add_argument('--editor',type=Path,default=Path('/mnt/d/Program Files/Epic Games/UE_5.2/Engine/Binaries/Win64/UnrealEditor.exe'))
    args=parser.parse_args()
    if args.mode.startswith('visibility-'):
        visibility_stage(args)
        return
    if args.mode.startswith('evaluation-'):
        if (Path('/mnt/d/research-staging/aircraft-visibility-20261202/results')/'apply.json').exists():
            parser.error('Aircraft geometry has been revised; use visibility-verify or visibility-capture, not the frozen migration verifier')
        evaluation_stage(args)
        return
    if args.mode != 'import' and (args.staging/'evaluation/results/evaluation-plan.json').exists():
        parser.error('The display has been migrated; use evaluation-verify or evaluation-capture')
    if args.mode=='import' and not args.models:
        parser.error('import requires --models')
    powershell='/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
    check=subprocess.run([powershell,'-NoProfile','-Command',
                          "Get-Process UnrealEditor -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
                         capture_output=True,text=True)
    if check.stdout.strip():
        raise RuntimeError('An UnrealEditor process is already running: '+check.stdout.strip())
    scripts=args.staging/'scripts'
    results=args.staging/'results'
    scripts.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    for name in ('airport_local_apply.py','research_roster.py','capture_local_aircraft.py','airport_local_aircraft.py'):
        shutil.copy2(Path(__file__).parent/name,scripts/name)
    config=dict(mode=args.mode,source=windows(args.staging/'production-library'),results=windows(results),quit=True)
    key=args.mode+('-'+'-'.join(args.models) if args.mode=='import' else '')
    config.update(models=args.models,report_key=key)
    (scripts/'local-aircraft-config.json').write_text(json.dumps(config))
    capture=args.mode=='capture'
    evidence=(results/'ue-display/views.json') if capture else results/('display-'+key+'.json')
    error=(results/'ue-display/error.txt') if capture else results/('display-'+key+'-error.json')
    previous_stamp=evidence.stat().st_mtime_ns if evidence.exists() else 0
    if error.exists():
        error.rename(error.with_name(error.stem+'-'+str(time.time_ns())+error.suffix))
    script='capture_local_aircraft.py' if capture else 'airport_local_apply.py'
    log=results/('display-'+key+'.log')
    level='/Engine/Maps/Entry' if args.mode=='import' else '/Game/Airport/Maps/Airport'
    execution=('-ExecCmds=py '+windows(scripts/script).replace('\\','/')) if capture else ('-ExecutePythonScript='+windows(scripts/script))
    command=[str(args.editor),windows(args.project),level,
             '-unattended','-nop4','-nosplash',execution,
             '-abslog='+windows(log)]
    if not capture:command.append('-nullrhi')
    with (results/('display-'+key+'-stdout.log')).open('w') as output:
        completed=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
    if (completed.returncode or error.exists() or not evidence.exists()
            or evidence.stat().st_mtime_ns<=previous_stamp):
        if error.exists():print(error.read_text())
        raise RuntimeError(f'UE {args.mode} failed; exit={completed.returncode}; log={log}')
    if capture:
        rows=json.loads(evidence.read_text())
        assert len(rows)==41
        assert all((evidence.parent/r['file']).stat().st_size>1000 for r in rows)
    print('UE_DISPLAY_STAGE_OK',args.mode,str(evidence),flush=True)


if __name__=='__main__':
    main()
