"""Exercise the web analysis pipeline on private recordings without uploading them."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from webapp.main import Attempt, calibrate


def jpeg(image, quality):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def resize(frame):
    h, w = frame.shape[:2]
    scale = min(1, 1600 / max(w, h))
    return cv2.resize(frame, (round(w * scale), round(h * scale)))


def sharpness(frame):
    h, w = frame.shape[:2]
    green = cv2.resize(frame, (320, round(320 * h / w)))[:, :, 1]
    return np.abs(cv2.Laplacian(green, cv2.CV_32F)[1:-1, 1:-1]).mean()


def evaluate(path, output):
    capture = cv2.VideoCapture(str(path))
    candidates = []
    for ms in range(0, 2001, 500):
        capture.set(cv2.CAP_PROP_POS_MSEC, ms)
        ok, frame = capture.read()
        if ok:
            candidates.append(frame)
    capture.release()
    if not candidates:
        raise ValueError(f"Cannot decode {path}")
    wall, reference = calibrate(jpeg(resize(max(candidates, key=sharpness)), 90))
    attempt = Attempt(wall, None, reference, True)
    capture = cv2.VideoCapture(str(path))
    initial = len(wall["holds"])
    count = aligned = poses = 0
    confirmed_at = None
    output.mkdir(parents=True, exist_ok=True)
    try:
        with (output / "frames.jsonl").open("w", encoding="utf8") as log:
            while capture.grab():
                t = count / 10
                if capture.get(cv2.CAP_PROP_POS_MSEC) + 1 < t * 1000:
                    continue
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Decode failed at {t}")
                frame = resize(frame)
                result = attempt.frame(jpeg(frame, 86), t)
                aligned += result["projection"] is not None
                poses += len(result["joints"]) >= 5
                if confirmed_at is None and result["detection"]["confirmed"]:
                    confirmed_at = t
                record = {
                    key: result[key]
                    for key in (
                        "seconds",
                        "joints",
                        "contacts",
                        "projection",
                        "detection",
                    )
                }
                print(json.dumps(record), file=log)
                if count % 50 == 0:
                    for point in result["joints"].values():
                        cv2.circle(
                            frame, tuple(map(round, point)), 4, (255, 255, 0), -1
                        )
                    cv2.imwrite(str(output / f"{count:05d}.jpg"), frame)
                count += 1
    finally:
        capture.release()
    if count < 2:
        raise ValueError(f"No usable timestamp sequence in {path}")
    summary = {
        "clip": path.name,
        "samples": count,
        "aligned": aligned,
        "pose_samples": poses,
        "initial_holds": initial,
        "added_holds": len(attempt.wall["holds"]) - initial,
        "colour": attempt.detector.confirmed,
        "confirmed_at": confirmed_at,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/own-review"))
    args = parser.parse_args()
    clips = args.clips or sorted(Path("datasets/Own Clips").glob("*.mp4"))
    if not clips:
        parser.error("Provide video paths or populate datasets/Own Clips")
    for path in clips:
        evaluate(path, args.output / path.stem)
