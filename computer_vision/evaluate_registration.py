"""Measure primary-plane alignment against hand-labelled video landmarks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .registration import features, register
from webapp.main import match_view


def video_frames(path, seconds, size):
    capture = cv2.VideoCapture(str(path))
    try:
        for time in seconds:
            capture.set(cv2.CAP_PROP_POS_MSEC, time * 1000)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode {path.name} at {time}s")
            yield time, cv2.resize(frame, size)
    finally:
        capture.release()


def evaluate(clips, labels):
    size = tuple(labels["canvas"])
    photo = cv2.imread(str(clips / labels["photo"]))
    if photo is None:
        raise ValueError(f"Missing reference photo {labels['photo']}")
    photo = cv2.resize(photo, size)
    photo_features = features(photo)
    results = []
    for spec in labels["clips"]:
        path, = [file for file in clips.glob("*.mp4") if file.name.endswith(spec["suffix"])]
        anchors = spec["anchors"]
        seconds = sorted({int(time) for values in anchors.values() for time in values})
        frames = dict(video_frames(path, seconds, size))
        opening = features(frames[0])
        photo_matrix = register(opening, photo, {}, photo_features)
        views = [(opening, np.eye(3))]
        paired = {"opening_only": views}
        if photo_matrix is not None:
            augmented = [*views, (photo_features, photo_matrix)]
            paired["opening_with_photo_fallback"] = augmented
            paired["photo_preferred"] = augmented
        scores = {}
        for mode, references in paired.items():
            index = int(mode == "photo_preferred")
            errors, samples = [], {}
            for time in seconds[1:]:
                matrix, index = match_view(references, frames[time], {}, index)
                sample = {"reference_index": index if matrix is not None else None, "errors_px": {}}
                if matrix is not None:
                    for anchor, observations in anchors.items():
                        if str(time) not in observations:
                            continue
                        point = cv2.perspectiveTransform(np.float32([[observations["0"]]]), matrix)
                        error = float(np.linalg.norm(point[0, 0] - observations[str(time)]))
                        sample["errors_px"][anchor] = error
                        errors.append(error)
                samples[time] = sample
            scores[mode] = {
                "frames_registered": sum(sample["reference_index"] is not None for sample in samples.values()),
                "anchors_scored": len(errors),
                "median_error_px": float(np.median(errors)) if errors else None,
                "max_error_px": max(errors, default=None),
                "samples": samples,
            }
        results.append({"clip": spec["suffix"], "photo_aligned": photo_matrix is not None, "modes": scores})
    return {"canvas": size, "clips": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=Path("datasets/Own Clips"))
    parser.add_argument("--labels", type=Path, default=Path("docs/handheld-anchor-labels.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.clips, json.loads(args.labels.read_text())), indent=2))


if __name__ == "__main__":
    main()
