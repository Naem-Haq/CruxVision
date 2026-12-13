import unittest

import numpy as np

from computer_vision.auto_route import RouteDetector
from computer_vision.climb import Climb
from computer_vision.contact import LIMBS, Limb, WallMasks
from webapp.main import hold_visibility, visible_contacts


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        square = np.int32([[40, 40], [60, 40], [60, 60], [40, 60]])
        self.masks = WallMasks({1: square, 2: square + [65, 0], 3: square + [47, 0]})
        self.joints = {9: np.array([46, 50]), 10: np.array([54, 50])}
        self.states = {limb: Limb() for limb in LIMBS}

    def test_outside_and_torso_occlusion(self):
        torso = {5: (30, 30), 6: (70, 30), 12: (70, 70), 11: (30, 70)}
        self.assertEqual(
            hold_visibility(self.masks, np.eye(3), torso, 100, 100),
            {1: "occluded", 2: "out-of-frame", 3: "uncertain"},
        )
        self.assertEqual(hold_visibility(self.masks, None, {}, 100, 100)[1], "uncertain")

    def test_hidden_finish_and_off_route_hold_do_not_score(self):
        finish = Climb(set(), {1})
        finish.update(0, {"left_hand": ("contact", 9)})
        off_route = Climb(set(), set())
        off_route.update(0, {"left_hand": ("contact", 9)}, {9})
        detector = RouteDetector([{"id": 1, "colour": "purple"}])
        for n in range(1, 16):
            t = n / 10
            contacts, possible = visible_contacts(
                self.states, t, self.joints, self.masks, 100, {1: "occluded"}
            )
            self.assertEqual(possible["left_hand"], {"hold": 1, "reason": "occluded"})
            finish.update(t, contacts)
            off_route.update(t, contacts, {9})
            detector.update(contacts, t)
        self.assertIsNone(finish.completed)
        self.assertEqual(off_route.off, set())
        self.assertFalse(detector.seen)
        for n in range(16, 32):
            t = n / 10
            contacts, _ = visible_contacts(
                self.states, t, self.joints, self.masks, 100, {1: "visible"}
            )
            finish.update(t, contacts)
            off_route.update(t, contacts, {9})
            detector.update(contacts, t)
        self.assertIsNotNone(finish.completed)
        self.assertEqual(off_route.off, {1})
        self.assertEqual(detector.seen, {1})
