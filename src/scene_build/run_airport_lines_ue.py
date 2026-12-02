"""Exclusive Windows UE launcher for independent airport inspection-line assets."""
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


def validate_source(source):
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf8'))
    cold=json.loads((source.parent/(source.name+'-cold-verify.json')).read_text(encoding='utf8'))
    measured=json.loads((source/'measured-eave-profiles.json').read_text(encoding='utf8'))
    assert cold['verified']==len(manifest['assets'])==6
    assert measured['manifest_sha256']==sha(source/'manifest.json')
    for row in manifest['assets']:
        assert sha(source/row['fbx'])==row['fbx_sha256']
        assert next(r for r in cold['assets'] if r['name']==row['name'])['fbx_sha256']==row['fbx_sha256']
        if row['kind']=='hangar':assert next(r for r in measured['assets'] if r['name']==row['name'])['fbx_sha256']==row['fbx_sha256']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('inventory','siting','import','apply','extend','verify','capture'))
    p.add_argument('--root',type=Path,default=Path('/mnt/d/research-staging/airport-lines-20261202'))
    p.add_argument('--source',type=Path,default=Path('/mnt/d/research-staging/airport-lines-20261202/candidates-v8'))
    p.add_argument('--asset-revision',default='RevisionV8',help='Independent asset namespace; never overwrite prior meshes')
    p.add_argument('--recover-failed-save',metavar='SHA256',help='Exact current map hash from a recorded failed apply; retains failure and snapshot guards')
    p.add_argument('--project',type=Path,default=Path('/mnt/d/Program Files/Epic Games/Project_5.2/project_520/project_520.uproject'))
    p.add_argument('--editor',type=Path,default=Path('/mnt/d/Program Files/Epic Games/UE_5.2/Engine/Binaries/Win64/UnrealEditor.exe'))
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    if a.recover_failed_save:assert a.mode in ('import','apply'),'Recovery is only valid for import/apply'
    if a.mode in ('import','apply','extend','verify','capture'):validate_source(a.source)
    lock=a.root/'ue-stage.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    try:
        process=subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',
            '$p=Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue; if($p){$p | Select-Object -ExpandProperty Id}; exit 0'],check=True,capture_output=True,text=True)
        assert not process.stdout.strip(),'Unreal Editor already running: '+process.stdout.strip()
        scripts=a.root/'scripts';results=a.root/'results'
        scripts.mkdir(exist_ok=True);results.mkdir(exist_ok=True)
        source=Path(__file__).with_name('airport_lines_apply.py')
        ast.parse(source.read_text(encoding='utf8'))
        mapfile=a.project.parent/'Content/Airport/Maps/Airport.umap';before=sha(mapfile)
        frozen=scripts/'airport-before-lines.json'
        catalog=Path(__file__).resolve().parents[2]/'data/metadata/scene_targets/airport.json'
        if a.mode=='inventory':
            assert not frozen.exists() and not (results/'scene-before.json').exists(),'Line baseline already frozen'
            assert json.loads(catalog.read_text())['saved_map_sha256']==before
            shutil.copy2(catalog,frozen);shutil.copy2(mapfile,a.root/'Airport-before-lines.umap')
            shutil.copy2(a.project.parent/'SourceArt/Airport/ResearchRoster/targets.json',scripts/'windows-targets-before.json')
        assert frozen.exists()
        if a.mode in ('import','apply','extend'):
            previous=results/'apply-launcher.json'
            expected=json.loads(previous.read_text())['map_after_sha256'] if previous.exists() else sha(a.root/'Airport-before-lines.umap')
            if a.recover_failed_save:
                assert before==a.recover_failed_save
                assert (results/'apply-error.json').exists() and (results/'scene-after.json').exists()
            else:assert expected==before,'Map differs from last verified line stage'
            if previous.exists():
                archive=a.root/('before-refinement-'+before[:12])
                if not archive.exists():
                    archive.mkdir();shutil.copy2(mapfile,archive/'Airport.umap')
                    shutil.copytree(results,archive/'results');shutil.copytree(scripts,archive/'scripts')
        if a.mode in ('siting','verify','capture'):
            assert before==json.loads((results/'apply-launcher.json').read_text())['map_after_sha256']
        if a.mode=='capture':
            verified=json.loads((results/'verify-launcher.json').read_text())
            assert verified['map_after_sha256']==before,'Capture requires cold verification of this exact map'
            assert verified['run_id']==json.loads((results/'verify.json').read_text())['run_id']
            assert not (results/'verify-error.json').exists(),'Resolve failed cold verification before capture'
        if a.mode=='verify' and (results/'verify.json').exists():
            shutil.copy2(results/'verify.json',results/('verify-superseded-'+uuid.uuid4().hex+'.json'))
        shutil.copy2(source,scripts/source.name)
        run_id=uuid.uuid4().hex
        config=dict(mode=a.mode,run_id=run_id,results=windows(results),source=windows(a.source),asset_revision=a.asset_revision)
        (scripts/'lines-config.json').write_text(json.dumps(config),encoding='utf8')
        evidence=results/(a.mode+'.json');error=results/(a.mode+'-error.json')
        if error.exists():error.rename(results/(a.mode+'-error-'+uuid.uuid4().hex+'.json'))
        log=results/(a.mode+'-'+run_id+'.log')
        capture=a.mode=='capture'
        execute=('-ExecCmds=py '+windows(scripts/source.name).replace('\\','/')) if capture else '-ExecutePythonScript='+windows(scripts/source.name)
        level='/Engine/Maps/Entry' if a.mode=='import' else '/Game/Airport/Maps/Airport'
        command=[str(a.editor),windows(a.project),level,'-unattended','-nop4','-nosplash',execute,'-abslog='+windows(log)]
        if not capture:command.append('-nullrhi')
        with (results/(a.mode+'-'+run_id+'-stdout.log')).open('w') as f:
            done=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        after=sha(mapfile)
        if a.mode not in ('apply','extend'):assert before==after,'Read-only/import stage changed map'
        if done.returncode or error.exists() or not evidence.exists():
            raise RuntimeError(error.read_text() if error.exists() else f'UE stage failed {done.returncode}: {log}')
        data=json.loads(evidence.read_text());assert data['run_id']==run_id
        summary=dict(run_id=run_id,map_before_sha256=before,map_after_sha256=after,log=str(log),exit_code=done.returncode)
        (results/(a.mode+'-launcher.json')).write_text(json.dumps(summary,indent=2)+'\n')
        if a.mode=='extend':(results/'apply-launcher.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('AIRPORT_LINES_OK',a.mode,json.dumps(summary),flush=True)
    finally:lock.unlink()


if __name__=='__main__':main()
