import unittest

import cv2
import numpy as np

from .contact import LIMBS, Limb, WallMasks, estimate
from .registration import features, register, wall_joints


class RegistrationTests(unittest.TestCase):
    def test_photo_search_uses_later_overlapping_frame(self):
        from unittest.mock import patch
        from webapp.main import search_references

        scene = np.random.default_rng(16).integers(0, 256, (360, 1000, 3), dtype=np.uint8)
        opening, bridge, photo = [scene[:, x:x + 480] for x in (0, 250, 500)]
        wall = {"width": 480, "height": 360, "wall_id": "test", "holds": []}
        views = [(features(opening), np.eye(3))]
        self.assertIsNone(register(views[0][0], photo, {}))
        with patch("webapp.main.segmenter"), patch("webapp.main.detect", return_value=[]):
            _, updated, matches = search_references(
                wall, views, [cv2.imencode(".png", photo)[1].tobytes()],
                [cv2.imencode(".png", frame)[1].tobytes() for frame in (opening, bridge)],
            )
        self.assertEqual(matches, [1])
        projected = cv2.perspectiveTransform(np.float32([[[550, 170]]]), updated[1][1])
        np.testing.assert_allclose(projected[0, 0], [50, 170], atol=2)

    def test_overlapping_photo_recovers_hold_after_pan(self):
        from unittest.mock import patch
        from fastapi import HTTPException
        from webapp.main import add_reference, match_view

        scene = np.random.default_rng(16).integers(0, 256, (360, 1000, 3), dtype=np.uint8)
        opening, photo, end = [scene[:, x:x+480] for x in (0, 250, 500)]
        wall = {"width": 480, "height": 360, "wall_id": "test", "holds": []}
        base = [(features(opening), np.eye(3))]
        self.assertIsNone(match_view(base, end, {})[0])
        hold = {"id": 1, "polygon": [[300,100],[320,100],[320,120],[300,120]], "colour": "red"}
        with patch("webapp.main.segmenter"), patch("webapp.main.detect", return_value=[hold]):
            merged, views = add_reference(wall, base, cv2.imencode(".png", photo)[1].tobytes())
        matrix, index = match_view(views, end, {})
        self.assertEqual(index, 1)
        point = np.float32([[merged["holds"][0]["polygon"][0]]])
        np.testing.assert_allclose(cv2.perspectiveTransform(point, matrix)[0,0], [50,100], atol=2)
        self.assertFalse(wall["holds"])
        with self.assertRaises(HTTPException) as rejected:
            add_reference(wall, base, cv2.imencode(".png", np.zeros_like(photo))[1].tobytes())
        self.assertEqual(rejected.exception.status_code, 422)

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
