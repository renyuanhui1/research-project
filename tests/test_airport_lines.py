"""Offline invariants for independent airport task-3 scene assets."""
import ast
import json
import math
import runpy
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


class AirportLineTests(unittest.TestCase):
    def test_expected_placements_are_independent_and_separated(self):
        tree=ast.parse((ROOT/'src/scene_build/airport_lines_apply.py').read_text(encoding='utf8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='plans')
        namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<placements>','exec'),namespace)
        rows=namespace['plans']()
        self.assertEqual(len(rows),8)
        self.assertEqual(len({r[1] for r in rows}),8)
        self.assertTrue(all(r[1].startswith('沿线_') for r in rows))
        hangars=[r for r in rows if r[0].startswith('Hangar') or r[0]=='INTACT']
        self.assertEqual(len(hangars),4)
        self.assertAlmostEqual(hangars[2][2][1]-hangars[1][2][1]-60,12)
        third_start=hangars[3][2][1]-51.557498931884766*hangars[3][3][1]
        intact_end=hangars[2][2][1]+46.1349983215332*hangars[2][3][1]
        self.assertAlmostEqual(third_start-intact_end,14)
        self.assertAlmostEqual(hangars[3][2][0]-53.1*hangars[3][3][0],-170-53.1*.38)

    def test_capture_filenames_are_unique_when_actors_share_a_mesh(self):
        from types import SimpleNamespace
        tree=ast.parse((ROOT/'src/scene_build/airport_lines_apply.py').read_text(encoding='utf8'))
        plans=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='plans')
        capture=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='capture')
        stop=next(i for i,n in enumerate(capture.body) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='images' for t in n.targets))
        capture.body=capture.body[:stop]+[ast.Return(value=ast.Name(id='jobs',ctx=ast.Load()))]
        namespace={}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[plans,capture],type_ignores=[])),'<capture-jobs>','exec'),namespace)
        actors=[]
        for index,(_,label,_,_) in enumerate(namespace['plans']()):
            actors.append(SimpleNamespace(get_actor_label=lambda label=label:label,
                get_name=lambda index=index:f'Actor_{index}',
                get_actor_bounds=lambda _: (SimpleNamespace(to_tuple=lambda:(0,0,0)),None)))
        lines=[dict(line_id=name,surface_mode='eave',line_spec=dict(
            building_origin_ue_m=[0,0,0],axis_x_ue=[0,1,0],axis_y_ue=[-1,0,0],
            eave_z_ue_m=16,s_max_m=length)) for name,length in (
                ('AIRPORT-EAVE-LONG',80),('AIRPORT-EAVE-GAP',204),('AIRPORT-EXISTING-13-HANGAR-4321',97.7))]
        namespace.update(snapshot=lambda:{a.get_name():{} for a in actors},
            original_unchanged=lambda state:set(state),
            read=lambda name:dict(lines=lines) if name=='line-catalog.json' else {a.get_name():{} for a in actors},
            ACTORS=SimpleNamespace(get_all_level_actors=lambda:actors))
        jobs=namespace['capture']()
        self.assertEqual(len(jobs),43)
        self.assertEqual(len({job['file'] for job in jobs}),43)
        shared=[job['file'] for job in jobs if job['file'].startswith('Hangar_Line_Long-')]
        self.assertEqual(set(shared),{'Hangar_Line_Long-Actor_4-overview.png','Hangar_Line_Long-Actor_7-overview.png'})

    def test_current_original_roster_unchanged_in_size(self):
        catalog=json.loads((ROOT/'data/metadata/scene_targets/airport.json').read_text(encoding='utf8'))
        self.assertEqual(len(catalog['targets']),53)
        self.assertFalse(any(r['actor_label'].startswith('沿线_') for r in catalog['targets']))

    def test_line_truth_is_contiguous_and_axes_are_unit(self):
        path=ROOT/'data/metadata/scene_targets/airport_lines.json'
        self.assertTrue(path.exists(),'Publish independent line metadata after cold verification')
        data=json.loads(path.read_text(encoding='utf8'))
        self.assertTrue(data['independent_group'])
        self.assertEqual(data['original_roster_count'],53)
        self.assertFalse(data['flight_validated'])
        self.assertFalse(data['depth_sensor_validated'])
        self.assertEqual(len(data['lines']),6)
        self.assertEqual(len({r['line_id'] for r in data['lines']}),6)
        self.assertEqual(sum(r.get('readonly_existing',False) for r in data['lines']),1)
        self.assertEqual(data['new_actor_count'],8)
        self.assertEqual(len(data['saved_map_sha256']),64)
        self.assertNotEqual(data['saved_map_sha256'],data['frozen_aircraft_map_sha256'])
        for line in data['lines']:
            spec=line['line_spec'];truth=line['evaluation_gt'];segments=truth['segments']
            self.assertAlmostEqual(math.sqrt(sum(x*x for x in spec['axis_x_ue'])),1)
            self.assertAlmostEqual(math.sqrt(sum(x*x for x in spec['axis_y_ue'])),1)
            self.assertAlmostEqual(sum(x*y for x,y in zip(spec['axis_x_ue'],spec['axis_y_ue'])),0)
            last=spec['s_min_m']
            for segment in segments:
                self.assertAlmostEqual(segment['s_start_m'],last)
                self.assertGreater(segment['s_end_m'],segment['s_start_m'])
                last=segment['s_end_m']
            self.assertAlmostEqual(last,spec['s_max_m'])
            expected=[[s['s_start_m'],s['s_end_m']] for s in segments if s['state']=='damaged']
            self.assertEqual(truth['damage_intervals_m'],expected)
        intact=next(r for r in data['lines'] if r['line_id']=='AIRPORT-RUNWAY-INTACT')
        self.assertEqual(intact['evaluation_gt']['damage_intervals_m'],[])
        self.assertAlmostEqual(data['nadir_20m_rgb_gsd_cm'],2.083333333333333)
        self.assertAlmostEqual(data['nadir_20m_depth_gsd_cm'],6.25)

    def test_source_gate_rejects_missing_measurements_and_stale_hashes(self):
        module=runpy.run_path(str(ROOT/'src/scene_build/run_airport_lines_ue.py'))
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'candidate';source.mkdir()
            rows=[]
            for i in range(6):
                fbx=source/f'{i}.fbx';fbx.write_bytes(bytes([i]))
                rows.append(dict(name=str(i),fbx=fbx.name,fbx_sha256=module['sha'](fbx),kind='hangar' if i>=4 else 'runway'))
            manifest=source/'manifest.json';manifest.write_text(json.dumps(dict(assets=rows)))
            cold=source.parent/(source.name+'-cold-verify.json')
            cold.write_text(json.dumps(dict(verified=6,assets=rows)))
            with self.assertRaises(FileNotFoundError):module['validate_source'](source)
            measured=source/'measured-eave-profiles.json'
            measured.write_text(json.dumps(dict(manifest_sha256=module['sha'](manifest),assets=rows[4:])))
            module['validate_source'](source)
            (source/'0.fbx').write_bytes(b'changed')
            with self.assertRaises(AssertionError):module['validate_source'](source)
            (source/'0.fbx').write_bytes(bytes([0]))
            measured.write_text(json.dumps(dict(manifest_sha256='0'*64,assets=rows[4:])))
            with self.assertRaises(AssertionError):module['validate_source'](source)

    def test_new_eave_sample_moves_toward_building_not_outside(self):
        tree=ast.parse((ROOT/'src/scene_build/airport_lines_apply.py').read_text(encoding='utf8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eave_sample_xy')
        namespace={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<sample-coordinate>','exec'),namespace)
        start=[-170-53.1*.38,1100,0]
        sample=namespace['eave_sample_xy'](start,[0,1,0],[-1,0,0],10,-36)
        self.assertAlmostEqual(sample[0],-170-36*.38)
        self.assertAlmostEqual(sample[1],1110)
        self.assertGreater(sample[0],start[0])

    def test_truth_preflight_precedes_map_save(self):
        tree=ast.parse((ROOT/'src/scene_build/airport_lines_apply.py').read_text(encoding='utf8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='apply')
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call)]
        metadata=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='metadata')
        save=next(n for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='save_current_level')
        self.assertLess(metadata.lineno,save.lineno)

    def test_capture_requires_current_cold_verification(self):
        module=runpy.run_path(str(ROOT/'src/scene_build/run_airport_lines_ue.py'))
        from unittest.mock import patch
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);results=root/'results';scripts=root/'scripts'
            results.mkdir();scripts.mkdir()
            project=root/'project.uproject';mapfile=root/'Content/Airport/Maps/Airport.umap'
            mapfile.parent.mkdir(parents=True);mapfile.write_bytes(b'current-map')
            (scripts/'airport-before-lines.json').write_text('{}')
            (results/'apply-launcher.json').write_text(json.dumps(dict(map_after_sha256=module['sha'](mapfile))))
            (results/'verify-launcher.json').write_text(json.dumps(dict(map_after_sha256='old-map',run_id='old')))
            (results/'verify.json').write_text(json.dumps(dict(run_id='old')))
            from types import SimpleNamespace
            globals_=module['main'].__globals__
            with patch.dict(globals_,validate_source=lambda _:None),patch.object(sys,'argv',[
                    'launcher','capture','--root',str(root),'--project',str(project)]),patch.object(
                    globals_['subprocess'],'run',return_value=SimpleNamespace(stdout='')) as command:
                with self.assertRaisesRegex(AssertionError,'this exact map'):module['main']()
                self.assertEqual(command.call_count,1)  # Process-list check only; no UE launch.
            self.assertFalse((root/'ue-stage.lock').exists())


if __name__=='__main__':unittest.main()
