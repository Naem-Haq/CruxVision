"""Score the HSV classifier on manually labelled, annotated hold crops."""

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .wall import classify


def evaluate(archive, labels):
    lighting = {
        "original": (1.0, 1.0, 1.0),
        "darkened": (0.65, 0.65, 0.65),
        "warm_cast": (0.80, 0.95, 1.12),
        "cool_cast": (1.12, 0.97, 0.80),
    }
    results = {name: defaultdict(Counter) for name in lighting}
    images = {}
    with zipfile.ZipFile(archive) as source, labels.open(newline="") as entries:
        annotations = json.loads(source.read("bh-annotation.json"))["_via_img_metadata"]
        regions = {item["filename"]: item["regions"] for item in annotations.values()}
        for row in csv.DictReader(entries):
            name, expected = row["image"], row["colour"]
            if not expected:
                continue
            if name not in images:
                data = np.frombuffer(source.read(f"bh/{name}"), np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                height, width = image.shape[:2]
                scale = min(1.0, 1600 / max(height, width))
                image = cv2.resize(image, (round(width * scale), round(height * scale)),
                                   interpolation=cv2.INTER_AREA)
                cases = {
                    case: np.clip(image.astype(np.float32) * factors, 0, 255).astype(np.uint8)
                    for case, factors in lighting.items()
                }
                images[name] = scale, cases
            scale, cases = images[name]
            shape = regions[name][int(row["region_index"])]["shape_attributes"]
            points = np.column_stack((shape["all_points_x"], shape["all_points_y"]))
            height, width = cases["original"].shape[:2]
            polygon = np.clip(np.rint(points * scale), [0, 0], [width - 1, height - 1]).astype(np.int32)
            for case, image in cases.items():
                results[case][expected][classify(image, polygon)] += 1
    counts = {}
    for case, matrix in results.items():
        total = sum(sum(row.values()) for row in matrix.values())
        correct = sum(row[expected] for expected, row in matrix.items())
        counts[case] = {"correct": correct, "total": total, "confusion": matrix}
    return {"source_images": len(images), "lighting_bgr_multipliers": lighting, "results": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("datasets/Kaggle-Hold-and-Route/dataset.zip"))
    parser.add_argument("--labels", type=Path, default=Path("docs/colour-evaluation-labels.csv"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.labels), indent=2))


if __name__ == "__main__":
    main()
