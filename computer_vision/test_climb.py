import unittest

from .climb import Climb


def contacts(left=None, right=None, foot=None):
    return {
        k: ("contact", v)
        for k, v in zip(
            ("left_hand", "right_hand", "left_foot"), (left, right, foot), strict=True
        )
        if v is not None
    }


class ClimbTests(unittest.TestCase):
    def test_start_finish_and_freeze(self):
        c = Climb({1}, {3, 4})
        c.update(0, contacts(2))
        self.assertIsNone(c.started)
        c.update(2, contacts(1, 1, 7), {1, 3, 4})
        for i in range(6):
            c.update(3 + i * 0.2, contacts(3, 4), {1, 3, 4})
        c.update(20, contacts(9))
        s = c.summary()
        self.assertEqual((s["started"], s["completed"], s["duration"]), (2, 4, 2))
        self.assertEqual(s["off"], [7])
        self.assertEqual(s["placements"], 5)
        self.assertEqual(len(s["holds"]), 4)

    def test_single_finish_shared_dwell_and_gap(self):
        c = Climb(set(), {2})
        for t in [0, 0.2, 0.4, 1.5, 1.7]:
            c.update(t, contacts(2, 2))
        self.assertIsNone(c.completed)
        self.assertEqual(c.summary()["holds"][0]["seconds"], 0.6)
        c.update(1.9, contacts(2))
        for i in range(6):
            c.update(2 + i * 0.2, contacts(2, 2))
        self.assertEqual(c.completed, 3)

    def test_unmarked_finish_and_trailing_footage(self):
        c = Climb(set(), set())
        c.update(0, contacts(foot=5))
        c.update(4, contacts(1))
        c.update(4.2, contacts(1))
        c.update(10, {})
        self.assertEqual(c.summary()["duration"], 0.2)
        self.assertIsNone(c.completed)
        self.assertEqual(c.summary()["placements"], 1)
