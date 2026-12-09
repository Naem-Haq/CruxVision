import unittest

from .auto_route import RouteDetector


class AutoRouteTests(unittest.TestCase):
    def setUp(self):
        self.detector = RouteDetector(
            [
                {"id": i, "colour": c}
                for i, c in enumerate(["red"] * 4 + ["blue"] * 3 + ["unknown"])
            ]
        )
        self.t = 0

    def place(self, i, limb="left_hand", frames=9):
        for _ in range(frames):
            self.detector.update({limb: ("contact", i)}, self.t)
            self.t += 0.1

    def test_distinct_hands_only(self):
        self.place(4, frames=4)
        self.place(7)
        self.place(4, "left_foot")
        self.place(0)
        self.place(0, "right_hand")
        self.place(1)
        self.assertIsNone(self.detector.confirmed)
        self.place(2)
        self.assertEqual(self.detector.confirmed, "red")
        for i in [4, 5, 6]:
            self.place(i)
        self.assertEqual(self.detector.confirmed, "red")

    def test_third_vote(self):
        for i in [0, 4, 1]:
            self.place(i)
        self.assertIsNone(self.detector.confirmed)
        self.place(2)
        self.assertEqual(self.detector.confirmed, "red")

    def test_conflict_requires_streak(self):
        for i in [0, 1, 4, 5]:
            self.place(i)
        self.assertTrue(self.detector.status()["ambiguous"])
        self.place(6)
        self.assertEqual(self.detector.confirmed, "blue")
        self.assertTrue(self.detector.status()["recovered"])
