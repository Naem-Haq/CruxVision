"""Score exact limb-to-hold assignments on a standard-resolution The Way Up clip."""

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from .contact import LIMBS, route_wall, validate_route


def match(holds, truth):
    pairs = []
    for hold in holds:
        points = np.asarray(hold["polygon"])
        lo, hi = points.min(0), points.max(0)
        for i, box in enumerate(truth):
            a, b = [
                np.array([box[k]["x"], box[k]["y"]])
                for k in ("topLeftCorner", "bottomRightCorner")
            ]
            overlap = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a)).prod()
            union = (hi - lo).prod() + (b - a).prod() - overlap
            if union and overlap / union >= 0.3:
                pairs.append((overlap / union, hold["id"], i))
    mapped = {}
    for _, pred, ref in sorted(pairs, reverse=True):
        if pred not in mapped and ref not in mapped.values():
            mapped[pred] = ref
    return mapped


def score(pred, truth):
    valid = truth != -2
    tp = int(((pred == truth) & (truth >= 0)).sum())
    positives = int(((pred != -1) & valid).sum())
    actual = int((truth >= 0).sum())
    return {
        "correct": tp,
        "predicted": positives,
        "annotated": actual,
        "precision": tp / max(1, positives),
        "recall": tp / max(1, actual),
        "f1": 2 * tp / max(1, positives + actual),
    }


def annotations(rows, frames, count):
    truth = np.full((4, frames), -1)
    for row in rows:
        if not row or not any(row):
            continue
        label = re.fullmatch(
            r"([lr][hf])\s*(\d+|w|\(wrong hold\))", row[0].strip().lower()
        )
        if not label:
            raise ValueError(f"Unknown limb annotation {row[0]!r}")
        limb, target = label.groups()
        start, end = map(int, row[1:3])
        value = int(target) if target.isdigit() else -2
        if value >= count or start < 0 or end < start:
            raise ValueError(f"Invalid annotation {row[:3]}")
        truth[["lh", "rh", "lf", "rf"].index(limb), start : end + 1] = value
    return truth


def evaluate(clip, wall_path, attempt, archive):
    wall = json.loads(wall_path.read_text())
    saved = attempt / "used-route.json"
    if saved.exists():
        selection = json.loads(saved.read_text())
        wall = route_wall(wall, selection)
        validate_route(wall, selection)
    summary = json.loads((attempt / "summary.json").read_text())
    if summary["wall_id"] != wall["wall_id"]:
        raise ValueError("Wall and attempt differ")
    with zipfile.ZipFile(archive) as z:
        boxes = json.loads(z.read(clip + "_routeAnnotation.json"))["holds"]
        rows = list(
            csv.reader(z.read(clip + "_holdUsage.csv").decode("utf-8-sig").splitlines())
        )[1:]
    truth = annotations(rows, summary["frames"], len(boxes))
    pred = np.full_like(truth, -1)
    mapping = match(wall["holds"], boxes)
    names = list(LIMBS)
    current = [-1] * 4
    cursor = 0
    for line in (attempt / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        frame = e["frame"]
        if not cursor <= frame < summary["frames"]:
            raise ValueError("Contact event outside ordered timeline")
        pred[:, cursor:frame] = np.asarray(current)[:, None]
        cursor = frame
        current[names.index(e["limb"])] = (
            mapping.get(e["hold_id"], -3) if e["hold_id"] is not None else -1
        )
    pred[:, cursor:] = np.asarray(current)[:, None]
    return {
        "clip": clip,
        "matched_boxes": len(mapping),
        "reference_boxes": len(boxes),
        "overall": score(pred, truth),
        "limbs": {n: score(pred[i], truth[i]) for i, n in enumerate(names)},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clip", help="Archive prefix, e.g. p3/orange")
    p.add_argument("wall", type=Path)
    p.add_argument("attempt", type=Path)
    p.add_argument("--archive", default="datasets/TheWayUp/dataset.zip")
    args = p.parse_args()
    report = evaluate(args.clip, args.wall, args.attempt, args.archive)
    result = json.dumps(report, indent=2)
    (args.attempt / "contacts-score.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
