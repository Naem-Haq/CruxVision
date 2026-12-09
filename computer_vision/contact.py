"""Single-climber pose selection and time-based estimates of limb contact."""

from dataclasses import dataclass

import cv2
import numpy as np

LIMBS = {
    "left_hand": (9, 7),
    "right_hand": (10, 8),
    "left_foot": (15, 13),
    "right_foot": (16, 14),
}
BONES = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 5),
    (0, 6),
]


class Pose:
    def __init__(self, weights, device):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.device = device
        self.center = None
        self.last = -1

    def read(self, frame, time):
        result = self.model.predict(
            frame, imgsz=800, device=self.device, verbose=False, conf=0.3
        )[0]
        if result.keypoints is None or not len(result.boxes):
            return {}
        boxes = result.boxes.xywh.cpu().numpy()
        if self.center is None or time - self.last > 0.5:
            i = np.argmax(boxes[:, 2] * boxes[:, 3])
        else:
            distances = np.linalg.norm(boxes[:, :2] - self.center, axis=1)
            i = np.argmin(distances)
            if distances[i] > 0.25 * max(frame.shape[:2]):
                return {}
        self.center = boxes[i, :2]
        self.last = time
        return {
            j: np.array([x, y], float)
            for j, (x, y, c) in enumerate(result.keypoints.data[i].cpu().tolist())
            if c >= 0.4
        }


@dataclass
class Limb:
    point: object = None
    hold: int | None = None
    pending: int | None = None
    since: float = 0
    last: float = -1

    def update(self, t, point, radius, masks):
        if point is None or t - self.last > 0.35:
            self.point = self.hold = self.pending = None
            if point is None:
                return "unknown", None
        dt = max(0.001, t - self.last)
        previous = self.point
        self.point = (
            point
            if previous is None
            else previous + (point - previous) * (1 - np.exp(-dt / 0.055))
        )
        speed = 0 if previous is None else np.linalg.norm(self.point - previous) / dt
        self.last = t
        distances = {
            i: -cv2.pointPolygonTest(poly, tuple(map(float, self.point)), True)
            for i, poly in masks.items()
        }
        nearest = min(distances, key=distances.get, default=None)
        candidate = (
            nearest
            if distances.get(nearest, float("inf")) <= radius and speed < radius * 10
            else None
        )
        if (
            self.hold is not None
            and distances[self.hold] <= radius * 1.35
            and distances[self.hold] <= distances.get(nearest, 0) + radius * 0.35
        ):
            candidate = self.hold
        if candidate != self.pending:
            self.pending, self.since = candidate, t
        if t - self.since >= (0.12 if candidate is not None else 0.16):
            self.hold = candidate
        return ("contact" if self.hold is not None else "free"), self.hold


def estimate(states, t, joints, masks, height):
    lengths = [
        np.linalg.norm(joints[a] - joints[b])
        for a, b in [(5, 11), (6, 12)]
        if a in joints and b in joints
    ]
    torso = float(np.median(lengths)) if lengths else height * 0.09
    radius = max(4, torso * 0.24)
    contacts = {}
    for name, (tip, base) in LIMBS.items():
        point = joints.get(tip)
        if point is not None and base in joints:
            # Extrapolate slightly beyond wrists and ankles toward fingers and shoes.
            point = point + (point - joints[base]) * (0.28 if "hand" in name else 0.12)
        contacts[name] = states[name].update(t, point, radius, masks)
    return contacts


def validate_route(wall, route):
    if not route:
        return None, set(), set()
    if not wall.get("wall_id") or route.get("wall_id") != wall["wall_id"]:
        raise ValueError("Select the route from this wall's HTML map")
    ids, start, end = (
        set(route.get(k, [])) for k in ("hold_ids", "start_ids", "finish_ids")
    )
    if (
        not ids
        or not ids <= {h["id"] for h in wall["holds"]}
        or not (start | end) <= ids
        or start & end
    ):
        raise ValueError("Invalid route or endpoint IDs")
    return ids, start, end
