import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from computer_vision.prepare import polygon
from computer_vision.wall import classify, export


class VisionTests(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(
            polygon([(-1, 0), (10, 0), (10, 5)], 10, 10), "0 0 0 1 0 1 0.5"
        )
        with self.assertRaises(ValueError):
            polygon([(1, 1)] * 3, 10, 10)

    def test_mask_and_red_wrap(self):
        poly = np.int32([[2, 2], [16, 2], [2, 16]])
        for hue, expected in [
            (179, "red"),
            (1, "red"),
            (30, "yellow"),
            (60, "green"),
            (115, "blue"),
        ]:
            hsv = np.full((20, 20, 3), (145, 255, 255), np.uint8)
            cv2.fillPoly(hsv, [poly], (hue, 200, 200))
            self.assertEqual(
                classify(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), poly), expected
            )

    def test_neutrals(self):
        for v, name in [(20, "black"), (120, "grey"), (225, "white")]:
            self.assertEqual(
                classify(
                    np.full((20, 20, 3), v, np.uint8),
                    np.int32([[0, 0], [19, 0], [0, 19]]),
                ),
                name,
            )

    def test_groups_and_empty_wall(self):
        with tempfile.TemporaryDirectory() as d:
            for names in [[], ["red", "blue", "red"]]:
                holds = [
                    {
                        "id": i + 1,
                        "colour": c,
                        "confidence": 0.8,
                        "polygon": [[0, 0], [5, 0], [0, 5]],
                    }
                    for i, c in enumerate(names)
                ]
                export(np.zeros((10, 10, 3), np.uint8), holds, Path(d))
                data = json.loads((Path(d) / "wall.json").read_text())
                self.assertEqual(
                    data["routes"], {"red": [1, 3], "blue": [2]} if names else {}
                )
                self.assertEqual(
                    (Path(d) / "wall.html").read_text().count("<polygon "), len(names)
                )
