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


class RegressionTests(unittest.TestCase):
    def test_manual_holds_participate_without_changing_original(self):
        from .contact import route_wall

        wall = {"width": 100, "height": 80, "holds": [], "wall_id": "a"}
        rect = {"id": 1, "polygon": [[10, 20], [30, 20], [30, 40], [10, 40]]}
        route = {"wall_id": "a", "hold_ids": [1], "start_ids": [1], "manual": [rect]}
        expanded = route_wall(wall, route)
        self.assertEqual(validate_route(expanded, route), ({1}, {1}, set()))
        self.assertEqual(wall["holds"], [])
        with self.assertRaises(ValueError):
            route_wall(expanded, route)
        with self.assertRaises(ValueError):
            route_wall(wall, {"manual": [dict(rect, polygon=[[0, 100]] * 4)]})

    def test_index_preserves_contact_and_release(self):
        from .contact import WallMasks

        masks = {
            i: np.int32([[0, 0], [10, 0], [10, 10], [0, 10]]) + [i * 100, 0]
            for i in range(5)
        }
        masks = {i: p.astype(np.int32) for i, p in masks.items()}
        indexed = WallMasks(masks)
        a, b = Limb(), Limb()
        for n, x in enumerate([5, 5, 5, 50, 50, 50, 205, 205, 205, 205]):
            pt = np.array([x, 5.0])
            self.assertEqual(
                a.update(n * 0.1, pt, 4, masks), b.update(n * 0.1, pt, 4, indexed)
            )

    def test_compact_annotation_labels_and_wall_contacts(self):
        from .score import annotations

        truth = annotations([["lh2", "1", "2"], ["rf w", "0", "1"]], 3, 3)
        self.assertEqual(truth[0].tolist(), [-1, 2, 2])
        self.assertEqual(truth[3].tolist(), [-2, -2, -1])
        with self.assertRaises(ValueError):
            annotations([["lh 9", "0", "1"]], 3, 3)

    def test_crop_coordinates_and_full_frame_recovery(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from .contact import Pose

        def result(x, y):
            boxes = Mock()
            boxes.xywh.cpu.return_value.numpy.return_value = np.array(
                [[x, y, 100.0, 140.0]]
            )
            boxes.__len__ = Mock(return_value=1)
            points = Mock()
            landmarks = [[0, 0, 0.1] for _ in range(17)]
            landmarks[0] = [x, y, 0.9]
            landmarks[5] = [x, y - 20, 0.9]
            landmarks[11] = [x, y + 20, 0.9]
            points.cpu.return_value.tolist.return_value = [landmarks]
            return SimpleNamespace(boxes=boxes, keypoints=SimpleNamespace(data=points))

        pose = Pose.__new__(Pose)
        pose.model = Mock()
        pose.device = None
        pose.center = np.array([300.0, 300.0])
        pose.torso = (pose.center, 40)
        pose.span = 100
        pose.last = 0
        pose.model.predict.side_effect = [
            [result(112, 112)],
            [SimpleNamespace(keypoints=None)],
            [result(302, 299)],
        ]
        image = np.zeros((600, 600, 3), np.uint8)
        first = pose.read(image, 0.04)
        self.assertEqual(list(first), [0, 5, 11])
        np.testing.assert_equal(first[0], [300, 300])
        np.testing.assert_equal(pose.read(image, 0.08)[0], [302, 299])
        self.assertEqual(pose.model.predict.call_args.args[0].shape, image.shape)

    def test_pooled_score_weights_contacts(self):
        from .compare_contacts import pooled

        rows = [
            {"correct": 1, "predicted": 1, "annotated": 1},
            {"correct": 0, "predicted": 3, "annotated": 3},
        ]
        self.assertEqual(pooled(rows)["f1"], 0.25)
