import unittest

import cv2
import numpy as np

from .contact import LIMBS, Limb, WallMasks, estimate
from .registration import features, register, wall_joints


class RegistrationTests(unittest.TestCase):
    def test_motion_loss_and_recovery(self):
        image = np.random.default_rng(42).integers(
            0, 256, (640, 480, 3), dtype=np.uint8
        )
        ref = features(image)
        self.assertIsNone(register(ref, np.zeros_like(image), {}))
        self.assertIsNone(
            register(
                ref,
                np.random.default_rng(7).integers(0, 256, image.shape, dtype=np.uint8),
                {},
            )
        )
        matrix = np.float64(
            [[1.08, -0.06, 22], [0.06, 1.08, -41], [0.0001, -0.00004, 1]]
        )
        moved = cv2.warpPerspective(image, matrix, (480, 640))
        moved[180:350, 100:230] = 0
        fitted = register(ref, moved, {})
        self.assertIsNotNone(fitted)
        hand = cv2.perspectiveTransform(np.float32([[[300, 400]]]), matrix)[0, 0]
        joints = wall_joints(fitted, {9: hand})
        np.testing.assert_allclose(joints[9], [300, 400], atol=2)
        masks = WallMasks(
            {71: np.int32([[295, 395], [305, 395], [305, 405], [295, 405]])}
        )
        states = {name: Limb() for name in LIMBS}
        for t in (0, 0.1, 0.2):
            contacts = estimate(states, t, joints, masks, 640)
        self.assertEqual(contacts["left_hand"][1], 71)
        self.assertEqual(wall_joints(None, {9: hand}), {})

    def test_local_patch_cannot_anchor_whole_wall(self):
        image = np.zeros((640, 480, 3), np.uint8)
        image[100:180, 100:180] = np.random.default_rng(4).integers(
            0, 256, (80, 80, 3), dtype=np.uint8
        )
        self.assertIsNone(register(features(image), image, {}))
