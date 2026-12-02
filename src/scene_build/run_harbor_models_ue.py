"""WSL launcher for one exclusive harbor UE refinement stage.

Examples:
  python src/scene_build/run_harbor_models_ue.py inventory
  python src/scene_build/run_harbor_models_ue.py capture --phase before --representatives
  python src/scene_build/run_harbor_models_ue.py import
  python src/scene_build/run_harbor_models_ue.py import --assets HarborRefined_Awning
  python src/scene_build/run_harbor_models_ue.py apply
  python src/scene_build/run_harbor_models_ue.py verify
  python src/scene_build/run_harbor_models_ue.py capture --phase after

Apply and verify always run in separate editor processes. Inventory/capture do
not save the map. A staging lock and Windows process check reject concurrent UE
usage; another person's editor is never terminated.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path


DEFAULT_STAGING = Path('/mnt/d/research-staging/harbor-models-20261201')
DEFAULT_PROJECT = Path('/mnt/d/Program Files/Epic Games/Project_5.2/project_520/project_520.uproject')
DEFAULT_EDITOR = Path('/mnt/d/Program Files/Epic Games/UE_5.2/Engine/Binaries/Win64/UnrealEditor.exe')
POWERSHELL = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
MAP = '/Game/CoastalHarbor/Maps/CoastalHarbor'


def windows(path):
    return subprocess.check_output(['wslpath', '-w', str(Path(path).resolve())], text=True).strip()


def ensure_no_editor():
    query = ("$ErrorActionPreference='Stop'; "
             "@(Get-CimInstance Win32_Process -Filter \"Name = 'UnrealEditor.exe' OR Name = 'UnrealEditor-Cmd.exe'\") "
             '| Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress')
    result = subprocess.run([POWERSHELL, '-NoProfile', '-Command', query], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('Could not inspect UE processes: ' + result.stderr.strip())
    if result.stdout.strip() and result.stdout.strip() != '[]':
        raise RuntimeError('An Unreal Editor is already running; not starting another: ' + result.stdout.strip())


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('inventory', 'import', 'apply', 'verify', 'capture'))
    parser.add_argument('--assets', nargs='+', help='Import only the named manifest assets in this batch')
    parser.add_argument('--phase', choices=('before', 'after'), default='after')
    parser.add_argument('--representatives', action='store_true', help='Capture 12 damaged-object details')
    parser.add_argument('--targets', nargs='+', help='Restrict captures to these research target IDs')
    parser.add_argument('--staging', type=Path, default=DEFAULT_STAGING)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--editor', type=Path, default=DEFAULT_EDITOR)
    args = parser.parse_args()
    for path in (args.project, args.editor):
        if not path.is_file():
            parser.error('Missing file: ' + str(path))
    if args.mode != 'capture' and (args.representatives or args.targets):
        parser.error('--representatives/--targets only apply to capture')
    if args.assets and args.mode != 'import':
        parser.error('--assets only applies to import')
    results = args.staging / 'results'
    scripts = args.staging / 'ue-scripts'
    results.mkdir(parents=True, exist_ok=True)
    scripts.mkdir(parents=True, exist_ok=True)
    lock = args.staging / 'ue-stage.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError('Another harbor stage owns ' + str(lock) + '; inspect it before removing a stale lock')
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(dict(pid=os.getpid(), mode=args.mode, started=time.time()), handle)
        ensure_no_editor()
        source = args.staging / 'library'
        report_key = 'harbor-' + args.mode + ('-' + args.phase if args.mode == 'capture' else '')
        if args.mode == 'import' and args.assets:
            report_key += '-' + hashlib.sha256('\n'.join(sorted(args.assets)).encode()).hexdigest()[:10]
        if args.mode == 'capture' and args.targets:
            report_key += '-' + hashlib.sha256('\n'.join(sorted(args.targets)).encode()).hexdigest()[:10]
        report = results / (report_key + '.json')
        error = results / (report_key + '-error.json')
        previous_stamp = report.stat().st_mtime_ns if report.exists() else 0
        run_id = uuid.uuid4().hex
        script = Path(__file__).with_name('harbor_model_apply.py')
        truth = Path(__file__).resolve().parents[2] / 'data/metadata/scene_targets/coastal_harbor.json'
        shutil.copy2(script, scripts / script.name)
        shutil.copy2(truth, scripts / 'harbor-model-truth.json')
        config = dict(mode=args.mode, run_id=run_id, report_key=report_key,
                      source=windows(source), results=windows(results),
                      phase=args.phase, representatives=args.representatives, targets=args.targets, assets=args.assets)
        (scripts / 'harbor-model-config.json').write_text(json.dumps(config, indent=2), encoding='utf8')
        if error.exists():
            error.rename(error.with_name(error.stem + '-' + str(time.time_ns()) + error.suffix))
        map_file = args.project.parent / 'Content/CoastalHarbor/Maps/CoastalHarbor.umap'
        map_hash_before = sha256(map_file)
        backup = args.staging / 'CoastalHarbor-before.umap'
        if args.mode == 'apply':
            if not backup.is_file():
                parser.error('apply requires the independently created CoastalHarbor-before.umap backup')
            if not (results / 'harbor-scene-before.json').is_file():
                parser.error('apply requires a prior inventory')
        if args.mode == 'verify' and not (results / 'harbor-apply.json').is_file():
            parser.error('verify requires a prior successful apply')
        if args.mode == 'capture' and not (results / 'harbor-capture-views.json').is_file():
            parser.error('capture requires a prior inventory so before/after use identical world cameras')
        execution = ('-ExecCmds=py ' + windows(scripts / script.name).replace('\\', '/')) if args.mode == 'capture' else (
            '-ExecutePythonScript=' + windows(scripts / script.name))
        log = results / (report_key + '.log')
        level = '/Engine/Maps/Entry' if args.mode == 'import' else MAP
        command = [str(args.editor), windows(args.project), level, '-unattended', '-nop4', '-nosplash',
                   execution, '-abslog=' + windows(log)]
        if args.mode != 'capture':
            command.append('-nullrhi')
        launch = dict(run_id=run_id, mode=args.mode, command=command, started=time.time(),
                      map_sha256_before=map_hash_before, script_sha256=sha256(script))
        (results / (report_key + '-command.json')).write_text(json.dumps(launch, indent=2), encoding='utf8')
        with (results / (report_key + '-stdout.log')).open('w') as output:
            completed = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
        if (completed.returncode or error.exists() or not report.exists()
                or report.stat().st_mtime_ns <= previous_stamp):
            if error.exists():
                print(error.read_text(encoding='utf8'), flush=True)
            raise RuntimeError(f'UE {args.mode} failed; exit={completed.returncode}; log={log}')
        result = json.loads(report.read_text(encoding='utf8'))
        assert result['run_id'] == run_id, 'Evidence is not from this launch'
        if args.mode == 'capture':
            assert result['count'] == len(result['views']) > 0
            if not args.targets:
                assert result['count'] == (12 if args.representatives else 60)
            for view in result['views']:
                image = results / ('capture-' + args.phase) / view['file']
                assert image.stat().st_size > 1000, image
        elif args.mode == 'import':
            assert result['count'] == len(result['assets']) > 0
        else:
            assert result['count'] == len(result['actors']) == 36
        map_hash_after = sha256(map_file)
        if args.mode != 'apply':
            assert map_hash_before == map_hash_after, 'A read-only stage changed the saved map'
        launch.update(finished=time.time(), exit_code=completed.returncode,
                      map_sha256_after=map_hash_after, report=str(report))
        (results / (report_key + '-command.json')).write_text(json.dumps(launch, indent=2), encoding='utf8')
        print('HARBOR_MODELS_UE_OK', args.mode, result['count'], str(report), flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
