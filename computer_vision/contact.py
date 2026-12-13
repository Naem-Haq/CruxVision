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


def torso_geometry(joints):
    shoulders = [joints[k] for k in (5, 6) if k in joints]
    hips = [joints[k] for k in (11, 12) if k in joints]
    if not shoulders or not hips:
        return None
    shoulder, hip = np.mean(shoulders, axis=0), np.mean(hips, axis=0)
    return (shoulder + hip) / 2, max(8.0, np.linalg.norm(shoulder - hip))


def raised_hand(joints, wrist):
    geometry = torso_geometry(joints)
    return (
        geometry is not None
        and wrist in joints
        and joints[wrist][1] < geometry[0][1] - 0.12 * geometry[1]
    )


def identity_cost(previous, current, elapsed):
    """Reject abrupt changes in torso size, including cropped foreground people."""
    center, scale = previous
    point, size = current
    ratio = size / scale
    distance = np.linalg.norm(point - center) / scale
    if not 0.51 <= ratio <= 1.85 or distance > min(4, 0.95 + 3 * elapsed):
        return np.inf
    return distance + 2 * abs(np.log(ratio))


class Pose:
    """Track one climber and return visible COCO joints in current-frame pixels."""

    def __init__(self, weights, device, model=None):
        from ultralytics import YOLO

        self.model = model if model is not None else YOLO(weights)
        self.device = device
        self.center = None
        self.last = -1

        self.span = None
        self.torso = None

    def read(self, frame, time):
        # Use the previous body box to preserve joint detail on wide wall shots.
        h, w = frame.shape[:2]
        recent = self.center is not None and 0 <= time - self.last <= 0.5
        windows = []
        if self.center is not None and 0 <= time - self.last <= 4:
            # A distant climber can disappear in the full-frame detector.
            # Keep searching around the last reliable torso after a missed crop.
            margin = max(112, self.span * (0.83 if recent else 1.25))
            x, y = np.maximum(0, self.center - margin).astype(int)
            right, bottom = np.minimum([w, h], self.center + margin).astype(int)
            windows.append((x, y, right, bottom))
        windows.append((0, 0, w, h))
        if self.torso is not None and time - self.last > 0.5:
            # A second scale lets us recover small climbers above foreground traffic.
            windows.append((0, 0, w, min(h, max(w, round(h * 0.6)))))
        for x, y, right, bottom in dict.fromkeys(windows):
            result = self.model.predict(
                frame[y:bottom, x:right],
                imgsz=640 if (right - x, bottom - y) != (w, h) else 800,
                device=self.device,
                verbose=False,
                conf=0.3,
            )[0]
            if result.keypoints is None or not len(result.boxes):
                continue
            boxes = result.boxes.xywh.cpu().numpy().copy()
            boxes[:, :2] += [x, y]
            candidates = []
            for index, keypoints in enumerate(result.keypoints.data.cpu().tolist()):
                joints = {
                    joint: np.array([px + x, py + y], float)
                    for joint, (px, py, confidence) in enumerate(keypoints)
                    if confidence >= 0.35
                }
                torso = torso_geometry(joints)
                if torso is None:
                    continue
                reaching = any(raised_hand(joints, k) for k in (9, 10))
                if self.torso is None or time < self.last:
                    cost = (
                        -float(reaching)
                        - min(len(joints), 15) / 30
                        + torso[0][1] / h * 0.25
                    )
                else:
                    cost = identity_cost(self.torso, torso, time - self.last)
                    if time - self.last > 2:
                        if not reaching:
                            continue
                        # After a long gap allow a climber farther up the wall.
                        # Keep rejecting sudden increases in apparent body size.
                        previous_center, previous_size = self.torso
                        if (
                            torso[0][1] < previous_center[1]
                            and 0.35 * previous_size <= torso[1] <= 1.5 * previous_size
                        ):
                            cost = min(cost, 5.0 + torso[0][1] / h)
                if np.isfinite(cost):
                    candidates.append((cost, index, joints, torso))
            if not candidates:
                continue
            _, i, joints, self.torso = min(candidates, key=lambda item: item[0])
            self.center = self.torso[0]
            self.span = max(boxes[i, 2:].max(), self.torso[1] * 3)
            self.last = time
            return joints
        return {}


class WallMasks(dict):
    """Prune distant polygons before computing exact signed distances."""

    def __init__(self, masks):
        super().__init__(masks)
        self.ids = list(self)
        self.bounds = np.array(
            [cv2.boundingRect(poly) for poly in self.values()]
        ).reshape(-1, 4)

    def nearby(self, point, radius):
        x, y, w, h = self.bounds.T
        px, py = point
        keep = (
            (x <= px + radius)
            & (y <= py + radius)
            & (x + w >= px - radius)
            & (y + h >= py - radius)
        )
        return ((self.ids[k], self[self.ids[k]]) for k in np.flatnonzero(keep))


@dataclass
class Limb:
    """Smooth one limb and acquire or release a hold after sustained evidence."""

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
        nearby = (
            masks.nearby(self.point, 1.4 * radius)
            if isinstance(masks, WallMasks)
            else masks.items()
        )
        distances = {
            i: -cv2.pointPolygonTest(poly, tuple(map(float, self.point)), True)
            for i, poly in nearby
        }
        nearest = min(distances, key=distances.get, default=None)
        candidate = (
            nearest
            if distances.get(nearest, float("inf")) <= radius and speed < radius * 10
            else None
        )
        if (
            self.hold is not None
            and distances.get(self.hold, float("inf")) <= radius * 1.35
            and distances[self.hold] <= distances.get(nearest, 0) + radius * 0.35
        ):
            candidate = self.hold
        if candidate != self.pending:
            self.pending, self.since = candidate, t
        if t - self.since >= (0.12 if candidate is not None else 0.16):
            self.hold = candidate
        return ("contact" if self.hold is not None else "free"), self.hold


def estimate(states, t, joints, masks, height):
    """Classify limb contacts with joints and polygons in the same pixel space."""
    lengths = [
        np.linalg.norm(joints[a] - joints[b])
        for a, b in [(5, 11), (6, 12)]
        if a in joints and b in joints
    ]
    torso = float(np.median(lengths)) if lengths else height * 0.09
    radius = max(4, torso * 0.15)
    contacts = {}
    for name, (tip, _) in LIMBS.items():
        point = joints.get(tip)
        # Wrist positions are more stable than extrapolating along a bent forearm.
        # Estimate the shoe below the ankle even when the knee points sideways.
        if point is not None and "foot" in name:
            point = point + np.array([0, torso * 0.30])
        contacts[name] = states[name].update(t, point, radius, masks)
    return contacts


def route_wall(wall, route):
    """Apply user-drawn rectangles to a copy, keeping the detector map immutable."""
    if route is None:
        return wall
    if not isinstance(route, dict) or not isinstance(route.get("manual", []), list):
        raise TypeError("Invalid route file")
    holds = list(wall["holds"])
    used = {h["id"] for h in holds}
    for item in route.get("manual", []):
        if not isinstance(item, dict):
            raise TypeError("Invalid manual hold")
        i = item.get("id")
        points = item.get("polygon")
        if type(i) is not int or i < 1 or i in used:
            raise ValueError("Duplicate or invalid manual hold ID")
        if (
            not isinstance(points, list)
            or len(points) != 4
            or not all(
                isinstance(v, list)
                and len(v) == 2
                and all(type(n) is int for n in v)
                and 0 <= v[0] < wall["width"]
                and 0 <= v[1] < wall["height"]
                for v in points
            )
        ):
            raise ValueError("Manual hold outside wall")
        (x, y), _, (a, b), _ = points
        if x == a or y == b or points != [[x, y], [a, y], [a, b], [x, b]]:
            raise ValueError("Expected a nonempty manual rectangle")
        holds.append(
            {"id": i, "polygon": points, "colour": "manual", "confidence": None}
        )
        used.add(i)
    return {**wall, "holds": holds}


def validate_route(wall, route):
    if route is None:
        return None, set(), set()
    if not wall.get("wall_id") or route.get("wall_id") != wall["wall_id"]:
        raise ValueError("Select the route from this wall's HTML map")
    for key in ("hold_ids", "start_ids", "finish_ids"):
        values = route.get(key, [])
        if (
            not isinstance(values, list)
            or not all(type(v) is int for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("Expected unique integer hold IDs")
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
