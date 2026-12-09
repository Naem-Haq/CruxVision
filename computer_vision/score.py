"""Score exact limb-to-hold assignments on a standard-resolution The Way Up clip."""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from .contact import LIMBS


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clip", help="Archive prefix, e.g. p3/orange")
    p.add_argument("wall", type=Path)
    p.add_argument("attempt", type=Path)
    p.add_argument("--archive", default="datasets/TheWayUp/dataset.zip")
    args = p.parse_args()
    wall = json.loads(args.wall.read_text())
    summary = json.loads((args.attempt / "summary.json").read_text())
    if summary["wall_id"] != wall["wall_id"]:
        p.error("Wall and attempt differ")
    with zipfile.ZipFile(args.archive) as z:
        boxes = json.loads(z.read(args.clip + "_routeAnnotation.json"))["holds"]
        rows = list(
            csv.reader(
                z.read(args.clip + "_holdUsage.csv").decode("utf-8-sig").splitlines()
            )
        )[1:]
    mapping = match(wall["holds"], boxes)
    names = list(LIMBS)
    truth = np.full((4, summary["frames"]), -1)
    pred = truth.copy()
    for row in rows:
        limb, target = row[0].lower().split()
        i = ["lh", "rh", "lf", "rf"].index(limb)
        truth[i, int(row[1]) : int(row[2]) + 1] = (
            int(target) if target.isdigit() else -2
        )
    for line in (args.attempt / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        # An unmatched detection still counts as a prediction.
        pred[names.index(e["limb"]), e["frame"] :] = (
            mapping.get(e["hold_id"], -3) if e["hold_id"] is not None else -1
        )
    report = {
        "clip": args.clip,
        "matched_boxes": len(mapping),
        "reference_boxes": len(boxes),
        "overall": score(pred, truth),
        "limbs": {n: score(pred[i], truth[i]) for i, n in enumerate(names)},
    }
    result = json.dumps(report, indent=2)
    (args.attempt / "contacts-score.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
