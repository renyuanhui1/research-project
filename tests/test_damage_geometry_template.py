import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor.damage_geometry_template import (
    Capture, Placement, actor_rotation, bbox, difference_samples, ray_scene, region_from_difference,
)


def plane(x0, y0, x1, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [[a, b, c], [a, c, d]]


class DamageGeometryTests(unittest.TestCase):
    def test_surface_diff_localizes_removed_and_displaced_skin(self):
        unchanged = plane(-4, -4, 4, 4, 0)
        intact = np.array(unchanged + plane(1, 1, 3, 3, 3), dtype=np.float32)
        current = np.array(unchanged + plane(1, 1, 3, 3, 2), dtype=np.float32)
        sides = difference_samples(intact, current, ray_scene(intact), ray_scene(current), 0.1)
        self.assertAlmostEqual(sides[0][3], 4 / 68, places=3)
        self.assertAlmostEqual(sides[1][3], 4 / 68, places=3)

        placement = Placement(np.array([50, 60, 5]), actor_rotation([0, 0, 90]), np.array([2, 2, 2]), "test")
        points, gt = region_from_difference(sides, placement, bbox(current), include_visibility_samples=True)
        np.testing.assert_allclose(gt["part_center_ue_m"], [46, 64, 10], atol=0.08)
        np.testing.assert_allclose(gt["part_normal_ue"], [0, 0, 1], atol=0.05)
        self.assertAlmostEqual(gt["part_radius_m"], 2.0, delta=0.12)
        samples = gt["part_surface_samples_ue_m"]
        self.assertEqual(sum(map(len, samples.values())), len(points))
        np.testing.assert_allclose(np.asarray(samples["removed"])[:, 2], 11.0)
        np.testing.assert_allclose(np.asarray(samples["added"])[:, 2], 9.0)

    def test_unchanged_mesh_has_no_damage_region(self):
        mesh = np.array(plane(-2, -3, 4, 5, 1), dtype=np.float32)
        scene = ray_scene(mesh)
        sides = difference_samples(mesh, mesh, scene, scene, 0.01)
        placement = Placement(np.zeros(3), np.eye(3), np.ones(3), "test")
        with self.assertRaisesRegex(ValueError, "insufficient changed"):
            region_from_difference(sides, placement, bbox(mesh))

    def test_projection_uses_sim_camera_axes_and_rejects_foreground_occlusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            depth = np.full((20, 40), 12.0, dtype=np.float32)
            depth[5:8, 14:17] = 5.0
            np.savez(folder / "depth.npz", depth_m=depth)
            cap = Capture("fixture", folder / "rgb.jpg", folder / "depth.npz", np.zeros(3), np.eye(3), 200, 100)
            points = np.array([[10, -2, 2], [10, 2, -2], [10, 0, 0]])
            roi, coverage = cap.project(points)
            np.testing.assert_allclose(roi, [0.4, 0.3, 0.6, 0.7])
            self.assertEqual(coverage, 1.0)
            self.assertEqual(cap.project(-points), (None, 0.0))
            self.assertEqual(cap.visible_samples(points, tol=0.5).tolist(), [False, True, True])


if __name__ == "__main__":
    unittest.main()
