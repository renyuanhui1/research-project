"""Offline contract checks for the current saved airport evaluation roster."""
import ast
import json
import math
import runpy
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AirportEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ROOT/'data/metadata/scene_targets/airport.json').read_text(encoding='utf8'))
        cls.rows = cls.catalog['targets']
        cls.local = [r for r in cls.rows if r.get('source')=='local_textured_aircraft']

    def test_current_identities_and_counts(self):
        self.assertEqual(len(self.rows), 53)
        self.assertFalse(any(r['target_id'].endswith(('_D0','_D1','_D2','-D0','-D1','-D2')) for r in self.rows))
        for key in ('target_id','actor','actor_path','actor_label','collection_id'):
            self.assertEqual(len({r[key] for r in self.rows}), 53, key)
        self.assertEqual(Counter(r['category'] for r in self.rows),dict(aircraft=32,hangar=15,tower=6))
        self.assertEqual(Counter(r['severity'] for r in self.rows),dict(D0=12,D1=18,D2=23))
        self.assertFalse(any(r['target_id'].startswith('Survey_Aircraft_') for r in self.rows))
        self.assertEqual(self.catalog['evaluation_tag'],'ResearchTarget')

    def test_uniform_collection_labels(self):
        for category,label,count in (('aircraft','飞机',32),('hangar','机库',15),('tower','塔台',6)):
            selected=[r for r in self.rows if r['category']==category]
            self.assertEqual({r['collection_id'] for r in selected},{f'采集_{label}_{i:03}' for i in range(1,count+1)})
            for r in selected:
                self.assertEqual(r['actor_label'],r['collection_id'])
                self.assertEqual(r['assembly'][0],r['actor'])
                for i,actor in enumerate(r['assembly'][1:],1):
                    self.assertEqual(r['assembly_labels'][actor],r['collection_id']+f'_组件{i:02}')
        by_id={r['target_id']:r for r in self.rows}
        for n in range(10,15):
            self.assertEqual(by_id[f'Survey_Hangar_{n:02}']['collection_id'],f'采集_机库_{n+1:03}')
        for n in (3,4):
            self.assertEqual(by_id[f'Survey_Tower_{n:02}']['collection_id'],f'采集_塔台_{n+2:03}')

    def test_distributed_aircraft_and_explicit_pending_flight(self):
        self.assertEqual(len(self.local),24)
        self.assertEqual(Counter(r['severity'] for r in self.local),dict(D0=3,D1=9,D2=12))
        self.assertEqual(len({r['appearance_family'] for r in self.local}),8)
        zones={r['zone'] for r in self.local}
        self.assertEqual(len(zones),8)
        for zone in zones:
            self.assertEqual(
                Counter(r.get('geometry_grade_before_reclassification',r.get('d0_to_d1_balance',{}).get('previous_severity',r['severity']))
                        for r in self.local if r['zone']==zone),
                dict(D0=1,D1=1,D2=1),
            )
        for family in {r['appearance_family'] for r in self.local}:
            selected=[r for r in self.local if r['appearance_family']==family]
            self.assertEqual(len({r['zone'] for r in selected}),3)
            for i,a in enumerate(selected):
                for b in selected[i+1:]:
                    self.assertGreater(math.dist(a['xyz_m'][:2],b['xyz_m'][:2]),150)
        for row in self.local:
            self.assertTrue(row['evaluation_registered'])
            self.assertEqual(row['task_setup'],'pending')
            self.assertFalse(row['flight_validated'])
            self.assertFalse(row['physical_validation'])
            self.assertEqual(len(row['textures']),3)
            self.assertLess(abs(row['bottom_error_m']),.10)
            if row['severity']=='D0':
                self.assertEqual(row['damaged_parts'],[])
            for view in row['observation_views'].values():
                self.assertEqual(len(view['eye_m']),3)
                self.assertEqual(len(view['aim_m']),3)
                self.assertTrue(all(math.isfinite(v) for k in ('eye_m','aim_m') for v in view[k]))

    def test_revised_damage_geometry_contract(self):
        if not self.catalog.get('aircraft_visibility_revision'):
            self.skipTest('Visibility revision has not been applied')
        damaged=[r for r in self.rows if r['category']=='aircraft' and r['severity']!='D0']
        controls=[r for r in self.rows if r['category']=='aircraft' and r['severity']=='D0']
        self.assertEqual(len(damaged),27)
        self.assertEqual(len(controls),5)
        revision=self.catalog['aircraft_visibility_revision']
        self.assertEqual(revision['modified_aircraft'],22)
        self.assertEqual(revision['intact_aircraft_preserved'],10)
        self.assertEqual(revision['paired_images'],448)
        self.assertEqual(revision['views_per_aircraft'],7)
        self.assertEqual(revision['resolution'],[896,504])
        self.assertEqual(revision['horizontal_fov_deg'],90)
        self.assertFalse(revision['flight_validated'])
        self.assertFalse(revision['physical_validation'])
        self.assertEqual(len(self.catalog['saved_map_sha256']),64)
        added=[r for r in damaged if r.get('d0_to_d1_balance')]
        historical=[r for r in damaged if not r.get('d0_to_d1_balance')]
        self.assertEqual(len(historical),22)
        self.assertEqual({r['target_id'] for r in added},
                         {'Aircraft_009','Aircraft_014','Aircraft_018','Aircraft_025','Aircraft_032'})
        for row in added:
            self.assertEqual(row['geometry_revision'],'d0_to_d1_balance_20261203')
            self.assertEqual(row['severity'],'D1')
            self.assertNotIn('pre_upgrade_visibility_record',row)
            self.assertNotIn('geometry_revision',row['pre_delivery_geometry_record'])
            self.assertNotIn('visibility_assessment',row)
            self.assertNotIn('concrete_surface_samples',row)
            self.assertFalse(row['d0_to_d1_balance']['historical_aircraft_visibility_record'])
            self.assertEqual(len(row['appearance_upgrade']['screenshots']),3)
            self.assertTrue(row['damaged_parts'])
            self.assertEqual(row['visibility_validation'],'editor_views_only_not_UAV_or_depth_test')
            self.assertFalse(row['physical_validation'])
            self.assertFalse(row['flight_validated'])
        for row in historical:
            appearance=row.get('appearance_upgrade')
            delivered=bool(appearance and appearance.get('delivery_batch'))
            geometry=row['pre_delivery_geometry_record'] if delivered else row
            self.assertEqual(geometry['geometry_revision'],'aircraft_visibility_20261202')
            if delivered:
                delivery=next(d for d in self.catalog['appearance_deliveries'] if d['batch']==appearance['delivery_batch'])
                self.assertEqual(row['geometry_revision'],delivery['revision'])
                self.assertTrue(row['mesh_assets'][0].startswith(delivery['namespace']+'/'))
                self.assertFalse(appearance['geometry_identical_to_dec02_baseline'])
                self.assertTrue(appearance['assistant_visual_acceptance'])
                self.assertFalse(appearance['user_appearance_approval'])
                if row.get('overhead_polish'):
                    self.assertEqual(len(appearance['screenshots']),3)
                else:
                    self.assertGreaterEqual(len(appearance['screenshots']),4)
                self.assertEqual(row['visibility_review'],delivery['visual_review'])
                self.assertTrue(row['appearance_history'])
            elif appearance:
                self.assertTrue(appearance['source_mesh_before_upgrade'].startswith('/Game/Airport/AircraftVisibility/'))
                self.assertTrue(row['mesh_assets'][0].startswith('/Game/DisasterOverhaul20261202/Phase02Revision06/'))
                self.assertTrue(appearance['geometry_identical_to_dec02_baseline'])
                self.assertTrue(appearance['geometry_verification']['original_geometry_verified'])
                self.assertEqual(appearance['added_geometry'],0)
                self.assertEqual(len(appearance['screenshots']),3)
                self.assertEqual(row['visibility_validation'],'editor_views_only_not_UAV_or_depth_test')
                self.assertEqual(row['visibility_review'],self.catalog['appearance_revision']['visual_review'])
                self.assertTrue(row['appearance_review_limits'])
            else:
                self.assertTrue(row['mesh_assets'][0].startswith('/Game/Airport/AircraftVisibility/'))
            self.assertEqual(len(row['geometry_fbx_sha256']),64)
            self.assertTrue(row['damaged_parts'])
            self.assertEqual(row['task_setup'],'pending')
            self.assertFalse(row['flight_validated'])
            self.assertFalse(row['physical_validation'])
            self.assertEqual(len(row['inspection_point_m']),3)
            # The original seven-view geometry evidence remains historical;
            # the appearance-only revision has separate three-view evidence.
            visibility=row['pre_upgrade_visibility_record'] if appearance else row
            self.assertEqual(visibility['visibility_validation'],'editor_multiview_reviewed')
            self.assertEqual(visibility['visibility_review'],revision['visual_review'])
            assessment=visibility['visibility_assessment']
            self.assertEqual(assessment['target_id'],row.get('legacy_target_id',row['target_id']))
            self.assertEqual(assessment['reviewed_view_count'],7)
            self.assertTrue(assessment['visible_evidence'])
            self.assertTrue(assessment['limitations'])
            if row.get('source')=='local_textured_aircraft':
                evidence=geometry['geometry_evidence']
                original_grade=row.get('geometry_grade_before_reclassification',row['severity'])
                self.assertGreater(evidence['max_displacement_m'],.6 if original_grade=='D1' else 2.)
                self.assertGreater(min(evidence['opening_envelope_m'][0]),1.4)
                self.assertEqual(len(geometry['concrete_surface_samples']),25)
                for sample in geometry['concrete_surface_samples']:
                    hit=sample['hit']
                    if sample['rule']=='direct_concrete':
                        self.assertIn('boden_beton_',hit['material'])
                    else:
                        self.assertEqual(sample['rule'],'coplanar_marking_surrounded_by_concrete')
                        self.assertEqual(hit['material'],'/Game/Airport/Materials/MI_boden_main_fahrbahnmarkierung_gelb_0c72c7b1.MI_boden_main_fahrbahnmarkierung_gelb_0c72c7b1')
                        neighbours=sample['neighbours']
                        self.assertEqual(len(neighbours),4)
                        self.assertEqual(sample['neighbour_offset_cm'],[[200,0],[-200,0],[0,200],[0,-200]])
                        self.assertGreaterEqual(sum('boden_beton_' in n['material'] for n in neighbours),3)
                        for n in neighbours:
                            self.assertEqual(n['component'],hit['component'])
                            self.assertLess(abs(n['xyz_cm'][2]-hit['xyz_cm'][2]),2)
                            self.assertTrue('boden_beton_' in n['material'] or n['material']==hit['material'])
        for row in controls:
            self.assertFalse(row['mesh_assets'][0].startswith('/Game/Airport/AircraftVisibility/'))
            self.assertEqual(row['damaged_parts'],[])

    def test_apron_marking_rule_rejects_unknown_or_discontinuous_ground(self):
        tree=ast.parse((ROOT/'src/scene_build/airport_visibility_apply.py').read_text(encoding='utf8'))
        nodes=[n for n in tree.body if
               (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='APRON_MARKING' for t in n.targets)) or
               (isinstance(n,ast.FunctionDef) and n.name=='concrete_samples')]
        namespace={}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<ground-rule>','exec'),namespace)
        from types import SimpleNamespace
        center=extent=SimpleNamespace(x=0,y=0)
        def sample(material,component='apron',height=0):
            return dict(material=material,component=component,xyz_cm=[0,0,height])
        marking=sample(namespace['APRON_MARKING'])
        concrete=sample('boden_beton_02')
        def run(centre,neighbours):
            calls=iter([value for _ in range(25) for value in [centre,*neighbours]])
            namespace['ground_hit']=lambda *_:next(calls)
            return namespace['concrete_samples'](center,extent,[],'test')
        accepted=run(marking,[concrete,concrete,concrete,marking])
        self.assertEqual(len(accepted),25)
        for neighbours in ([concrete,concrete,marking,marking],
                           [concrete,concrete,concrete,sample('grass')],
                           [concrete,concrete,concrete,sample('boden_beton_02','other')],
                           [concrete,concrete,concrete,sample('boden_beton_02',height=2.1)]):
            with self.assertRaises(AssertionError):run(marking,neighbours)
        with self.assertRaises(AssertionError):run(sample('unknown_marking'),[concrete]*4)
        with self.assertRaises(AssertionError):run(None,[concrete]*4)

    def test_visibility_build_can_select_only_one_damage_grade(self):
        # Exercise the real CLI branch without loading Blender or generating
        # geometry: a D1-only refinement must not rebuild the paired D2 asset.
        import sys
        from unittest.mock import patch
        tree=ast.parse((ROOT/'src/scene_build/airport_damage_visibility.py').read_text(encoding='utf8'))
        cli=next(n for n in tree.body if isinstance(n,ast.If) and
                 isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and
                 n.test.left.id=='__name__')
        calls=[]
        namespace=dict(__name__='__main__',sys=sys,Path=Path,
                       PLANS={'f-16':{}},build=lambda *args:calls.append(args))
        with patch.object(sys,'argv',['blender','--','old','out','f-16','--grades','D1']):
            exec(compile(ast.Module(body=[cli],type_ignores=[]),'<visibility-cli>','exec'),namespace)
        self.assertEqual(calls,[(Path('old'),Path('out'),['f-16'],['D1'])])
        calls.clear()
        with patch.object(sys,'argv',['blender','--','old','out','f-16']):
            exec(compile(ast.Module(body=[cli],type_ignores=[]),'<visibility-cli>','exec'),namespace)
        self.assertEqual(calls,[(Path('old'),Path('out'),['f-16'],['D1','D2'])])

    def test_airport_export_does_not_resurrect_retired_targets(self):
        module=runpy.run_path(str(ROOT/'src/scene_build/research_roster_plan.py'))
        self.assertEqual(module['airport'](),self.rows)


if __name__=='__main__':
    unittest.main()
