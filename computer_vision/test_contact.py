import unittest

import numpy as np

from .contact import Limb, validate_route
from .score import score


class ContactTests(unittest.TestCase):
    def test_persistence_release_and_occlusion(self):
        limb = Limb()
        masks = {3: np.int32([[0, 0], [10, 0], [10, 10], [0, 10]])}

        def step(t, x):
            return limb.update(t, None if x is None else np.array([x, 5.0]), 3, masks)

        self.assertEqual(step(0, 5), ("free", None))
        self.assertEqual(step(0.13, 5), ("contact", 3))
        self.assertEqual(step(0.17, 40), ("contact", 3))
        self.assertEqual(step(0.35, 40), ("free", None))
        step(0.45, 5)
        step(0.55, 5)
        self.assertEqual(step(0.7, 5), ("free", None))
        self.assertEqual(step(0.84, 5), ("contact", 3))
        self.assertEqual(step(0.86, None), ("unknown", None))
        self.assertEqual(step(0.88, 5), ("free", None))

    def test_route_identity_and_endpoints(self):
        wall = {"wall_id": "a", "holds": [{"id": i} for i in range(3)]}
        route = {
            "wall_id": "a",
            "hold_ids": [0, 1, 2],
            "start_ids": [0, 1],
            "finish_ids": [2],
        }
        self.assertEqual(validate_route(wall, route), ({0, 1, 2}, {0, 1}, {2}))
        for invalid in [
            {"wall_id": "b"},
            {"finish_ids": [0]},
            {"hold_ids": [1, 2]},
            {"hold_ids": [0, 1, 2, 4]},
        ]:
            with self.assertRaises(ValueError):
                validate_route(wall, route | invalid)

    def test_wrong_hold_counts_as_miss_and_false_positive(self):
        result = score(np.array([1, 3, -3, -1, 2]), np.array([1, 2, -1, 4, -2]))
        self.assertEqual(result["correct"], 1)
        self.assertAlmostEqual(result["f1"], 1 / 3)
