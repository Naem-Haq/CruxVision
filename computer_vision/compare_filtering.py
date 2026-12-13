"""Compare contact filtering on the same recorded poses and wall maps."""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .contact import LIMBS, Limb, WallMasks, estimate
from .score import annotations, match, score


class InstantContact:
    """Assign the closest hold within the same spatial radius each frame."""

    def update(self, time, point, radius, masks):
        if point is None:
            return "unknown", None
        distances = {
            hold: cv2.pointPolygonTest(polygon, tuple(map(float, point)), True)
            for hold, polygon in masks.nearby(point, radius)
        }
        closest = max(distances, key=distances.get, default=None)
        if closest is not None and distances[closest] >= -radius:
            return "contact", closest
        return "free", None


def contact_subsets(rows, poses, truth, height):
    """Split labelled contacts by annotated occlusion and estimated limb speed."""
    occluded = np.zeros_like(truth, dtype=bool)
    for label, _, _, ranges in rows:
        limb = ["lh", "rh", "lf", "rf"].index(label[:2].lower())
        for interval in ranges.split(","):
            if interval.strip():
                start, _, end = interval.strip().partition("-")
                occluded[limb, int(start) : int(end or start) + 1] = True
    fast = np.zeros_like(truth, dtype=bool)
    measured = np.zeros_like(truth, dtype=bool)
    for index, (first, second) in enumerate(zip(poses, poses[1:]), start=1):
        elapsed = second["seconds"] - first["seconds"]
        if elapsed <= 0:
            continue
        for limb, joint in enumerate(("9", "10", "15", "16")):
            if joint in first["joints"] and joint in second["joints"]:
                displacement = np.subtract(second["joints"][joint], first["joints"][joint])
                fast[limb, index] = np.linalg.norm(displacement) >= 0.30 * height * elapsed
                measured[limb, index] = True
    labelled = truth >= 0
    return {
        "occluded": labelled & occluded,
        "visible": labelled & ~occluded,
        "fast_proxy": labelled & fast,
        "slower_proxy": labelled & measured & ~fast,
        "unmeasurable_speed": labelled & ~measured,
    }


def compare(attempt, clip, archive):
    wall = json.loads((attempt / "wall.json").read_text())
    with zipfile.ZipFile(archive) as source:
        boxes = json.loads(source.read(clip + "_routeAnnotation.json"))["holds"]
        rows = list(csv.reader(source.read(clip + "_holdUsage.csv").decode("utf-8-sig").splitlines()))[1:]
    poses = [json.loads(line) for line in (attempt / "pose.jsonl").read_text().splitlines()]
    frames = json.loads((attempt / "summary.json").read_text())["frames"]
    if [pose["frame"] for pose in poses] != list(range(frames)):
        raise ValueError(f"{clip} does not have one logged pose record per frame")
    truth = annotations(rows, frames, len(boxes))
    subsets = contact_subsets(rows, poses, truth, wall["height"])
    mapping = match(wall["holds"], boxes)
    masks = WallMasks({hold["id"]: np.int32(hold["polygon"]) for hold in wall["holds"]})
    results = {}
    for label, factory in (("instant", InstantContact), ("filtered", Limb)):
        states = {name: factory() for name in LIMBS}
        predicted = np.full_like(truth, -1)
        for index, pose in enumerate(poses):
            joints = {int(i): np.asarray(point) for i, point in pose["joints"].items()}
            contacts = estimate(states, pose["seconds"], joints, masks, wall["height"])
            for limb, name in enumerate(LIMBS):
                _, hold = contacts[name]
                if hold is not None:
                    predicted[limb, index] = mapping.get(hold, -3)
        results[label] = score(predicted, truth)
        results[label]["contact_subsets"] = {
            name: {"correct": int(((predicted == truth) & mask).sum()), "annotated": int(mask.sum())}
            for name, mask in subsets.items()
        }
    return {"frames": frames, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--archive", type=Path, default=Path("datasets/TheWayUp/dataset.zip"))
    args = parser.parse_args()
    clips = {clip: compare(args.attempts / clip, clip, args.archive) for clip in args.clips}
    pooled = {}
    for label in ("instant", "filtered"):
        counts = {
            key: sum(clip[label][key] for clip in clips.values())
            for key in ("correct", "predicted", "annotated")
        }
        tp, predicted, annotated = counts.values()
        pooled[label] = {
            **counts,
            "precision": tp / max(1, predicted),
            "recall": tp / max(1, annotated),
            "f1": 2 * tp / max(1, predicted + annotated),
            "contact_subsets": {},
        }
        for name in next(iter(clips.values()))[label]["contact_subsets"]:
            subset_counts = {
                key: sum(clip[label]["contact_subsets"][name][key] for clip in clips.values())
                for key in ("correct", "annotated")
            }
            pooled[label]["contact_subsets"][name] = {
                **subset_counts,
                "recall": subset_counts["correct"] / max(1, subset_counts["annotated"]),
            }
    print(json.dumps({"clips": clips, "pooled": pooled}, indent=2))


if __name__ == "__main__":
    main()
