"""Published appearance metadata contracts; no UE, staging or model execution."""
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REVISION='disaster_appearance_phase2_revision06_20261203'
NAMESPACE='/Game/DisasterOverhaul20261202/Phase02Revision06/'


def load(name):
    return json.loads((ROOT/'data/metadata/scene_targets'/name).read_text(encoding='utf8'))


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    separators=(',',':')).encode('utf8')).hexdigest()


class SceneAppearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airport=load('airport.json')
        cls.harbor=load('coastal_harbor.json')
        cls.lines=load('airport_lines.json')

    def test_revision_and_current_map_bindings(self):
        for catalog in (self.airport,self.harbor):
            revision=catalog['appearance_revision']
            self.assertEqual(revision['revision'],REVISION)
            self.assertEqual(revision['modified_targets'],22)
            current=revision['map_sha256']
            if catalog['scene']=='CoastalHarbor':
                folders=catalog['folder_revision']
                self.assertEqual(current,folders['before_map_sha256'])
                self.assertNotEqual(folders['before_map_sha256'],folders['map_sha256'])
                current=folders['map_sha256']
            for delivery in catalog.get('appearance_deliveries',[]):
                self.assertEqual(delivery.get('previous_catalog_map_sha256',delivery['before_map_sha256']),current)
                self.assertTrue(delivery['assistant_visual_acceptance'])
                self.assertFalse(delivery['user_appearance_approval'])
                self.assertFalse(delivery['physical_validation'])
                self.assertFalse(delivery['flight_validated'])
                self.assertEqual(delivery['modified_targets'],len(delivery['target_ids']))
                self.assertEqual(len(delivery['manifest_sha256']),64)
                self.assertEqual(len(delivery['cold_verification_sha256']),64)
                self.assertEqual(len(delivery['capture_sha256']),64)
                current=delivery['map_sha256']
            if catalog['scene']=='Airport':
                outliner=catalog['outliner']
                self.assertEqual(current,outliner['before_map_sha256'])
                current=outliner['map_sha256']
            self.assertEqual(current,catalog['saved_map_sha256'])
            self.assertEqual(len(revision['map_sha256']),64)
            self.assertEqual(len(revision['generation_manifest_sha256']),64)
            self.assertFalse(revision['flight_validated'])
            self.assertFalse(revision['physical_validation'])
        self.assertEqual(self.lines['saved_map_sha256'],self.airport['saved_map_sha256'])
        self.assertEqual(self.lines['generation_manifest_sha256'],
                         self.airport['appearance_revision']['generation_manifest_sha256'])
        self.assertEqual(self.lines['generation_manifest_sha256'],
                         self.harbor['appearance_revision']['generation_manifest_sha256'])
        scope=self.airport['aircraft_visibility_evidence_scope']
        self.assertEqual(scope['current_appearance_map_sha256'],self.airport['saved_map_sha256'])
        self.assertEqual(scope['geometry_frozen_map_sha256'],self.lines['frozen_aircraft_map_sha256'])
        self.assertNotEqual(scope['geometry_frozen_map_sha256'],self.airport['saved_map_sha256'])

    def test_harbor_folder_only_revision_keeps_historical_appearance(self):
        folders=self.harbor['folder_revision']
        self.assertEqual(folders['revision'],'harbor_target_groups_20261203')
        self.assertEqual(folders['changed_properties'],['folder'])
        self.assertEqual(folders['changed_actors'],45)
        self.assertEqual(folders['total_actors'],1641)
        self.assertEqual(folders['formal_targets'],36)
        self.assertEqual(folders['supplemental_targets'],9)
        self.assertEqual(len(self.harbor['targets']),
                         folders['formal_targets']+folders['supplemental_targets'])
        self.assertEqual(folders['formal_folder'],'Harbor/采集与抵近目标/正式评测目标')
        self.assertEqual(folders['supplemental_folder'],'Harbor/采集与抵近目标/补充采集目标')
        self.assertTrue(folders['cold_reopen_verified'])
        self.assertFalse(folders['appearance_changed'])
        self.assertFalse(folders['user_appearance_approval'])
        self.assertEqual(folders['before_snapshot_sha256'],
                         '32f4e1a82fc3c8873d0c7ecb851dbb6ef07e349e6abadb67415f40c7cd60fe28')
        self.assertEqual(folders['after_snapshot_sha256'],
                         '77789d18ead7d0e526e58dbc3dd498d0d4a16e1f6e4af13963a63cf88a3fe9fb')
        self.assertEqual(len(folders['save_run_id']),32)
        self.assertEqual(len(folders['cold_verify_run_id']),32)
        verification=self.harbor['verification']
        self.assertEqual(verification['cold_saved_map'],folders['cold_verification'])
        self.assertEqual(verification['capture_map_sha256'],
                         self.harbor['appearance_revision']['map_sha256'])
        self.assertEqual(verification['capture_scope'],
                         'historical_R6_appearance_before_folder_only_save')
        self.assertNotEqual(verification['cold_saved_map'],
                            self.harbor['appearance_revision']['cold_verification'])

    def test_protected_roster_records_match_preupgrade_fingerprints(self):
        # Canonical hashes were calculated from frozen pre-apply inputs, not
        # current output: all protected fields, not just mesh or IDs, are bound.
        for catalog,scene,count,expected in (
            (self.airport,'Airport',26,'7ad6e843577399298bf6b86d1ff8beb8702528998659ad67ffbebda90cbb4d3e'),
            (self.harbor,'CoastalHarbor',9,'cd1f6e8899938e9312030413a4b32ce3ca280df4a98740cd4fc9bad1b11e2b2d')):
            merged=set(catalog.get('merged_supplemental_targets',[]))
            protected=[r for r in catalog['targets'] if r['target_id'] not in merged and (
                       r['severity']=='D0'
                       or (scene=='Airport' and r['category']!='aircraft')
                       or r['target_id']=='Building_095')]
            self.assertEqual(len(protected),count)
            self.assertEqual(canonical_sha(protected),expected)

    def test_modified_targets_keep_identity_family_and_separate_evidence(self):
        images=[]
        for catalog in (self.airport,self.harbor):
            changed=[r for r in catalog['targets'] if 'appearance_upgrade' in r]
            self.assertEqual(len(changed),33 if catalog['scene']=='CoastalHarbor' else 27)
            for row in changed:
                upgrade=row['appearance_upgrade']
                if upgrade.get('delivery_batch'):
                    delivery=next(d for d in catalog['appearance_deliveries'] if d['batch']==upgrade['delivery_batch'])
                    self.assertIn(row['target_id'],delivery['target_ids'])
                    self.assertTrue(row['mesh_assets'][0].startswith(delivery['namespace']+'/'))
                    self.assertEqual(upgrade['revision'],delivery['revision'])
                    self.assertEqual(row['appearance_revision'],delivery['revision'])
                    self.assertTrue(upgrade['assistant_visual_acceptance'])
                    self.assertFalse(upgrade['user_appearance_approval'])
                    self.assertFalse(upgrade['geometry_identical_to_dec02_baseline'])
                    self.assertTrue(row['appearance_history'])
                    historical=row['appearance_history'][0]
                    if row.get('d0_to_d1_balance'):
                        self.assertEqual(historical['severity'],'D0')
                        self.assertEqual(historical['mesh_assets'],[row['d0_to_d1_balance']['source_mesh']])
                    elif row.get('overhead_polish',{}).get('previous_appearance') is None and row.get('overhead_polish'):
                        self.assertEqual(historical['mesh_assets'],[row['overhead_polish']['source_mesh']])
                    else:
                        self.assertTrue(historical['mesh_assets'][0].startswith(NAMESPACE))
                        self.assertEqual(historical['revision'],REVISION)
                    self.assertTrue(row['pre_delivery_geometry_record'])
                else:
                    self.assertTrue(row['mesh_assets'][0].startswith(NAMESPACE))
                    self.assertEqual(upgrade['revision'],REVISION)
                    self.assertEqual(row['appearance_revision'],REVISION)
                self.assertEqual(len(row['appearance_fbx_sha256']),64)
                self.assertTrue(upgrade['synthetic_appearance_not_calibrated_damage'])
                self.assertEqual(row['task_setup'],'pending')
                self.assertFalse(row['flight_validated'])
                self.assertFalse(row['physical_validation'])
                self.assertTrue(row['appearance_review_limits'])
                shots=upgrade['screenshots']
                views={Path(p).stem.rsplit('_',1)[-1] for p in shots}
                if row.get('overhead_polish') or row.get('d0_to_d1_balance'):
                    self.assertEqual(len(shots),3)
                    self.assertTrue(all(any(Path(p).stem.endswith('_'+v) for p in shots)
                                        for v in ('near','overhead_30m','overhead_45m')))
                elif upgrade.get('delivery_batch'):
                    self.assertGreaterEqual(len(shots),4)
                    self.assertTrue({'near','collect30','collect45'}.issubset(views))
                else:
                    self.assertEqual(len(shots),3)
                    self.assertEqual(views,{'near','collect30','collect45'})
                images.extend(shots)
        self.assertEqual(len(images),len(set(images)))
        self.assertEqual(len(self.harbor['targets']),45)
        self.assertEqual(Counter(r['severity'] for r in self.harbor['targets']),
                         {'D0':8,'D1':16,'D2':21})
        by_id={r['target_id']:r for r in self.harbor['targets']}
        expected={'Vessel_002':'skiff','Vessel_026':'speedboat','Vessel_032':'fishing_trawler',
                  'Vessel_034':'skiff','Vessel_037':'skiff','Vessel_035':'tugboat',
                  'Vessel_038':'tugboat','Vessel_027':'tugboat','Vehicle_069':'delivery_van',
                  'Vehicle_084':'delivery_van','Vehicle_092':'dump_truck','Vehicle_099':'dump_truck'}
        for target,family in expected.items():
            self.assertEqual(by_id[target]['appearance_family'],family)
        speedboat=by_id['Vessel_026']
        self.assertIn('原有开放驾驶区不作为新增破口',speedboat['evidence'])
        speedboat_limits=(speedboat['appearance_history'][0]['appearance_review_limits']
                          if speedboat['appearance_upgrade'].get('delivery_batch') else speedboat['appearance_review_limits'])
        self.assertTrue(any('45 m' in s and 'glare' in s for s in speedboat_limits))
        for target in ('Building_071','Building_085','Vessel_032'):
            row=by_id[target]
            limits=(row['appearance_history'][0]['appearance_review_limits']
                    if row['appearance_upgrade'].get('delivery_batch') else row['appearance_review_limits'])
            self.assertTrue(any('stylized' in s for s in limits))
        for target in ('Vehicle_092','Vehicle_099'):
            self.assertTrue(any('Rollover' in s for s in by_id[target]['appearance_review_limits']))
        for row in by_id.values():
            if 'appearance_upgrade' in row:
                self.assertNotIn('projected_missing_fraction',row)
                self.assertNotIn('fit_footprint',row)
                self.assertNotIn('appearance_refinement',row)

    def test_environment_preserves_other_247_records(self):
        environment=json.loads((ROOT/'data/metadata/coastal_harbor/targets.json').read_text(encoding='utf8'))
        changed={r['target_id']:r for r in self.harbor['targets'] if 'appearance_upgrade' in r}
        self.assertEqual(len(environment),280)
        protected=[r for r in environment if r['id'] not in changed]
        self.assertEqual(len(protected),247)
        self.assertEqual(canonical_sha(protected),
                         'b397e65c15505e5dc99553a90257caed91c89b587805685441859c92d98e6d7a')
        for row in environment:
            if row['id'] in changed:
                target=changed[row['id']]
                self.assertEqual(row['mesh_asset'],target['mesh_assets'][0])
                self.assertEqual(row['ue_actor_name'],target['actor'])
                self.assertLess(max(abs(a-b) for a,b in zip(row['xyz_m'],target['xyz_m'])),.05)
                self.assertEqual(row['visible_evidence'],target['evidence'])

    def test_balance_preserves_all_other_91_roster_records(self):
        ids={t['target_id'] for c in (self.harbor,self.airport)
             for t in c['targets'] if t.get('d0_to_d1_balance')}
        self.assertEqual(len(ids),13)
        protected=[t for c in (self.harbor,self.airport) for t in c['targets']
                   if t['target_id'] not in ids]+load('airport_runways.json')['targets']
        self.assertEqual(len(protected),91)
        for catalog,count in ((self.harbor,8),(self.airport,5)):
            changed=[t for t in catalog['targets'] if t.get('d0_to_d1_balance')]
            self.assertEqual(len(changed),count)
            for row in changed:
                self.assertEqual(row['severity'],'D1')
                self.assertEqual(row['d0_to_d1_balance']['previous_severity'],'D0')
                self.assertLessEqual(row['d0_to_d1_balance']['source_bounds_error_m'],.05)
                self.assertLessEqual(row['d0_to_d1_balance']['source_base_error_m'],.05)

    def test_line_profiles_keep_controls_gaps_and_finite_boundaries(self):
        catalog=self.lines
        self.assertEqual(catalog['revision'],REVISION)
        self.assertEqual(catalog['new_actor_count'],4)
        self.assertEqual(len(catalog['new_actors']),4)
        self.assertTrue(all(label.startswith('沿线_机库_') for label in catalog['new_actors']))
        self.assertEqual(catalog['folder'],'Airport/采集与抵近目标/沿线巡检目标/机库屋檐')
        self.assertEqual(len(catalog['lines']),6)
        protected=[r for r in catalog['lines'] if r['line_id'] in
                   ('AIRPORT-RUNWAY-INTACT','AIRPORT-EXISTING-13-HANGAR-4321')]
        self.assertEqual(canonical_sha(protected),
                         '7808a39b6cd03d05f7bf685c3042132496b68b46539ceaa8dcf32b0c1f6ea308')
        lines={r['line_id']:r for r in catalog['lines']}
        for name,length,craters in (('AIRPORT-RUNWAY-MAIN',200,4),('AIRPORT-RUNWAY-HELDOUT',120,3)):
            row=lines[name]
            self.assertEqual(row['line_spec']['s_max_m'],length)
            self.assertEqual(row['crater_count'],craters)
            self.assertEqual(len(row['evaluation_gt']['damage_intervals_m']),craters)
            self.assertEqual(row['interval_endpoint_resolution_m'],.1)
        self.assertEqual(lines['AIRPORT-EAVE-LONG']['line_spec']['s_max_m'],80)
        gap=lines['AIRPORT-EAVE-GAP']
        self.assertEqual(gap['line_spec']['s_max_m'],204)
        self.assertEqual([(s['s_start_m'],s['s_end_m']) for s in gap['evaluation_gt']['segments']
                          if s['state']=='gap'],[(60,72),(132,146)])
        self.assertIn(dict(state='intact',s_start_m=72,s_end_m=132),gap['evaluation_gt']['segments'])
        for row in catalog['lines']:
            segments=row['evaluation_gt']['segments'];cursor=row['line_spec']['s_min_m']
            for segment in segments:
                self.assertAlmostEqual(segment['s_start_m'],cursor)
                self.assertGreater(segment['s_end_m'],cursor)
                cursor=segment['s_end_m']
            self.assertAlmostEqual(cursor,row['line_spec']['s_max_m'])
            self.assertEqual(row['evaluation_gt']['damage_intervals_m'],
                             [[s['s_start_m'],s['s_end_m']] for s in segments if s['state']=='damaged'])
            if 'appearance_revision' in row:
                self.assertNotIn('design_intervals_m',row)
                self.assertFalse(row['geometry_collision_validated'])
                self.assertTrue(row['ue_collision_sampling']['finite_sample_check'])
                self.assertFalse(row['ue_collision_sampling']['continuous_swept_clearance_validated'])
        audit=catalog['geometry_audit']
        self.assertTrue(audit['mesh_identity_bounds_and_protected_actors_verified'])
        self.assertFalse(audit['continuous_swept_clearance_validated'])
        self.assertFalse(audit['collision_clearance_certificate'])


class WholeRunwayDeliveryTests(unittest.TestCase):
    def test_six_targets_reuse_existing_runways_and_road_sections(self):
        airport=load('airport.json');catalog=load('airport_runways.json')
        self.assertEqual(len(airport['targets']),53)
        self.assertEqual(catalog['parent_target_count'],6)
        self.assertEqual(catalog['new_actor_count'],10)
        self.assertEqual(catalog['restored_source_ground_actor_count'],14)
        self.assertEqual(catalog['hidden_superseded_whole_runway_actor_count'],14)
        self.assertTrue(catalog['no_airport_expansion'])
        self.assertFalse(catalog['existing_objects_moved'])
        self.assertTrue(catalog['original_ground_restored'])
        self.assertTrue(catalog['damage_children_are_not_targets'])
        self.assertTrue(catalog['independent_from_aircraft_hangar_tower_roster'])
        self.assertEqual(catalog['saved_map_sha256'],airport['saved_map_sha256'])
        targets=catalog['targets']
        self.assertEqual(Counter(t['severity'] for t in targets),{'D0':2,'D1':2,'D2':2})
        self.assertEqual(Counter(t['subtype'] for t in targets),
                         {'existing_runway':3,'existing_taxiway_segment':3})
        self.assertFalse({t['target_id'] for t in targets}&{t['target_id'] for t in airport['targets']})
        self.assertEqual(len({t['actor'] for t in targets}),6)
        for row in targets:
            self.assertEqual(row['category'],'paved_road')
            self.assertGreater(row['length_m'],250)
            self.assertGreaterEqual(row['width_m'],8)
            self.assertEqual(row['folder'],'Airport/采集与抵近目标/沿线巡检目标/道路巡检')
            if row['severity']=='D0':
                self.assertIsNone(row['mesh_asset'])
                self.assertIsNone(row['damage_actor'])
            else:
                self.assertTrue(row['mesh_asset'].startswith('/Game/AirportRepair20261203/Roads02/'))
                self.assertTrue(row['damage_actor'])
            self.assertEqual(len(row['screenshots']),3)
            self.assertEqual(row['child_ids'],[c['child_id'] for c in row['children']])
            self.assertFalse(row['ue_collision_validated'])
            self.assertFalse(row['physical_validation'])
            self.assertFalse(row['flight_validated'])
            self.assertEqual(row['geometry_mode'],
                             'surface_upheaval_legacy_relative_bowl_not_subsurface_excavation')
        self.assertFalse(catalog['user_appearance_approval'])
        self.assertTrue(catalog['assistant_visual_acceptance'])

    def test_severity_uses_whole_selected_road_damage_extent(self):
        targets=load('airport_runways.json')['targets']
        for subtype in ('existing_runway','existing_taxiway_segment'):
            grades={t['severity']:t for t in targets if t['subtype']==subtype}
            self.assertEqual(grades['D0']['damage_union_area_m2'],0)
            self.assertEqual(grades['D0']['children'],[])
            self.assertGreater(grades['D2']['damage_union_area_m2'],grades['D1']['damage_union_area_m2'])
            self.assertGreater(grades['D2']['damage_area_fraction'],grades['D1']['damage_area_fraction'])
            self.assertGreater(len(grades['D2']['children']),len(grades['D1']['children']))
        for row in targets:
            self.assertAlmostEqual(row['damage_union_area_m2']/row['parent_area_m2'],row['damage_area_fraction'])
            self.assertIn('not engineering',row['grading'])
            for child in row['children']:
                self.assertEqual(child['kind'],'legacy_crater_with_radiating_branch_cracks')
                self.assertGreater(child['scale'],0)

    def test_old_short_runway_profiles_are_historical_not_current_gt(self):
        lines=load('airport_lines.json');whole=load('airport_runways.json')
        historical_map=load('airport.json')['outliner']['before_map_sha256']
        retired={'AIRPORT-RUNWAY-MAIN','AIRPORT-RUNWAY-HELDOUT','AIRPORT-RUNWAY-INTACT'}
        self.assertEqual(set(lines['retired_line_ids']),retired)
        self.assertEqual(lines['historical_total_scene_actor_count'],7954)
        self.assertEqual(lines['total_scene_actor_count'],whole['total_scene_actor_count'])
        for path in sorted((ROOT/'configs/missions').glob('airport_line_*.json')):
            cfg=json.loads(path.read_text(encoding='utf8'))
            if cfg['neutral_id'] in retired:
                self.assertEqual(cfg['saved_map_sha256'],historical_map)
                self.assertIs(cfg['current_scene_compatible'],False)
                self.assertIs(cfg['current_evaluation_gt_available'],False)
                self.assertEqual(cfg['draft_status'],'retired_after_whole_runway_replacement')
            else:
                self.assertEqual(cfg['saved_map_sha256'],whole['saved_map_sha256'])
                self.assertIsNot(cfg.get('current_scene_compatible'),False)


if __name__=='__main__':
    unittest.main()
