import unittest
from unittest.mock import patch

import numpy as np

from computer_vision.auto_route import RouteDetector
from computer_vision.contact import identity_cost, raised_hand
from computer_vision.wall import classify


class TrackingRegressionTests(unittest.TestCase):
    def test_foreground_person_cannot_replace_distant_climber(self):
        previous = (np.array([210, 225]), 42)
        self.assertTrue(np.isinf(identity_cost(previous, (previous[0], 135), 0.1)))
        self.assertTrue(np.isinf(identity_cost(previous, (np.array([80, 600]), 44), 2)))
        self.assertTrue(
            np.isfinite(identity_cost(previous, (np.array([220, 230]), 40), 0.1))
        )

    def test_only_raised_wrist_votes(self):
        joints = {
            5: np.array([0, 10]),
            11: np.array([0, 60]),
            9: np.array([0, 5]),
            10: np.array([0, 70]),
        }
        self.assertTrue(raised_hand(joints, 9))
        self.assertFalse(raised_hand(joints, 10))
        self.assertFalse(raised_hand({}, 9))

    def test_muted_green_and_shadowed_neutrals(self):
        polygon = np.int32([[0, 0], [15, 0], [15, 15], [0, 15]])
        for bgr, expected in [
            ((82, 96, 90), "green"),
            ((58, 62, 60), "grey"),
            ((25, 25, 25), "black"),
        ]:
            self.assertEqual(
                classify(np.full((16, 16, 3), bgr, np.uint8), polygon), expected
            )

    def test_muted_green_on_warm_wall_and_saturated_yellow(self):
        image = np.full((36, 36, 3), (171, 179, 187), np.uint8)
        polygon = np.int32([[10, 10], [25, 10], [25, 25], [10, 25]])
        image[10:26, 10:26] = (84, 95, 96)
        self.assertEqual(classify(image, polygon), "green")
        image[10:26, 10:26] = (0, 220, 220)
        self.assertEqual(classify(image, polygon), "yellow")

    def test_majority_recovers_without_unbroken_streak(self):
        colours = ["blue", "green", "red", "green", "green", "red", "green"]
        detector = RouteDetector(
            [{"id": i, "colour": c} for i, c in enumerate(colours)]
        )
        for i in range(len(colours)):
            for tick in range(9):
                detector.update({"left_hand": ("contact", i)}, i + tick / 10)
        self.assertEqual(detector.confirmed, "green")

    def test_pan_extends_only_current_attempt_and_preserves_ids(self):
        from webapp.main import Attempt

        wall = {"holds": [], "width": 200, "height": 120}
        hold = {
            "id": 7,
            "colour": "green",
            "polygon": [[15, 20], [35, 20], [35, 40], [15, 40]],
        }
        with (
            patch("webapp.main.Pose"),
            patch("webapp.main.pose_model"),
            patch("webapp.main.segmenter"),
            patch("webapp.main.detect", return_value=[hold]),
        ):
            attempt = Attempt(wall, None, None, True)
            attempt.detector.confirmed = "green"
            attempt.ids = set()
            frame = np.zeros((120, 200, 3), np.uint8)
            transform = np.float64([[1, 0, 80], [0, 1, 0], [0, 0, 1]])
            added = attempt.extend_wall(frame, transform, {}, 3)
            self.assertEqual(added[0]["polygon"][0], [-65, 20])
            self.assertIn(added[0]["id"], attempt.ids)
            self.assertEqual(attempt.extend_wall(frame, transform, {}, 6), [])
            self.assertEqual(wall["holds"], [])
