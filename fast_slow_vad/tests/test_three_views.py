import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers", "cv2")),
    "vision stack optional",
)
class ViewTests(unittest.TestCase):
    def test_grid_order_and_scale(self):
        import torch

        from three_views import spatial_maps, temporal_grid

        video = torch.arange(4.0).reshape(4, 1, 1, 1, 1).expand(4, 2, 3, 224, 224)
        result = temporal_grid(video, torch.tensor([1]))
        self.assertEqual(result[0, 0, ::112, ::112].tolist(), [[0.0, 1.0], [2.0, 3.0]])
        affinity = torch.zeros(4, 35, 2)
        affinity[0, 0, 0] = 3
        affinity[3, 24, 1] = 3
        maps = spatial_maps(affinity, torch.tensor([0, 3]))
        self.assertEqual(tuple(maps.shape), (2, 1, 224, 224))
        self.assertTrue(torch.isfinite(maps).all())
        self.assertAlmostEqual(float(maps[0, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(maps[1, 0, -1, -1]), 1.0)
