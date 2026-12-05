import unittest

from harbor.far_template_pilot import inspection_min_alt_m


class InspectionMinAltitudeTests(unittest.TestCase):
    def test_roof_approach_preserves_top_clearance(self):
        for category in ("building", "aircraft", "vessel", "vehicle"):
            with self.subTest(category=category):
                row = {"category": category, "min_alt_m": 2.5}
                self.assertEqual(inspection_min_alt_m(row, 12.0), 12.75)

    def test_tower_side_approach_uses_apron_clearance(self):
        row = {"category": "tower", "min_alt_m": 2.6}
        self.assertEqual(inspection_min_alt_m(row, 57.27), 5.0)

    def test_higher_mission_floor_is_preserved(self):
        for category in ("building", "tower"):
            with self.subTest(category=category):
                row = {"category": category, "min_alt_m": 15.0}
                self.assertEqual(inspection_min_alt_m(row, 12.0), 15.0)
