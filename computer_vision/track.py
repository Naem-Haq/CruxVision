"""Run a webcam or recorded attempt against a calibrated wall."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .climb import Climb
from .contact import (
    BONES,
    LIMBS,
    Limb,
    Pose,
    WallMasks,
    estimate,
    route_wall,
    validate_route,
)
from .wall import detect, export


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def draw(frame, joints, states, masks, contacts, route, starts, ends, paused):
    active = {i for _, i in contacts.values() if i is not None}
    for i, poly in masks.items():
        colour = (
            (255, 255, 0)
            if i in starts
            else (200, 60, 255)
            if i in ends
            else (100, 220, 100)
        )
        if i in active:
            colour = (
                (0, 60, 255) if route is not None and i not in route else (0, 255, 255)
            )
        elif route is not None and i not in route:
            continue
        cv2.polylines(frame, [poly], True, colour, 3 if i in active else 1)
        if i in active:
            anchor = tuple(poly[0])
            cv2.putText(frame, str(i), anchor, 0, 0.45, (0, 0, 0), 3)
            cv2.putText(frame, str(i), anchor, 0, 0.45, colour, 1)
    for a, b in BONES:
        if a in joints and b in joints:
            cv2.line(
                frame, joints[a].astype(int), joints[b].astype(int), (255, 160, 20), 3
            )
    for j in joints.values():
        cv2.circle(frame, j.astype(int), 4, (245, 245, 245), -1)
    for row, (name, (status, i)) in enumerate(contacts.items()):
        off = i is not None and route is not None and i not in route
        colour = (0, 70, 255) if off else (0, 255, 255)
        if states[name].point is not None:
            cv2.circle(frame, states[name].point.astype(int), 7, colour, 2)
        label = (
            name.replace("_", " ")
            + ": "
            + (status if i is None else f"#{i}")
            + (" off route" if off else "")
        )
        cv2.putText(frame, label, (10, 25 + 23 * row), 0, 0.57, (0, 0, 0), 4)
        cv2.putText(frame, label, (10, 25 + 23 * row), 0, 0.57, colour, 1)
    if paused:
        cv2.putText(
            frame,
            "Contacts paused - realign wall, then press P",
            (10, 130),
            0,
            0.6,
            (0, 0, 255),
            2,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="Video path or camera index, e.g. 0")
    p.add_argument("--wall", type=Path)
    p.add_argument("--route", type=Path)
    p.add_argument("--output", type=Path, default=Path("runs/attempt"))
    p.add_argument("--pose", default="yolo11s-pose.pt")
    p.add_argument("--device", default=None)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--size", type=int, default=1600, help="Wall calibration resolution")
    p.add_argument(
        "--reference-frame",
        type=int,
        default=0,
        help="Use a clear video frame for calibration, then analyse from frame zero",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an earlier run in the output folder",
    )
    args = p.parse_args()
    if args.calibrate_only and (args.wall or args.route):
        p.error("Calibration creates a new map. Omit --wall and --route.")
    if args.route and not args.wall:
        p.error("--route requires its matching --wall")
    live = args.source.isdecimal()
    if args.reference_frame < 0 or (args.reference_frame and (live or args.wall)):
        p.error("--reference-frame needs a video without --wall")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    outputs = [] if args.wall else ["wall.json", "wall.html"]
    if not args.calibrate_only:
        outputs += [
            "events.jsonl",
            "pose.jsonl",
            "summary.json",
            "overlay.mp4",
            "used-route.json",
        ]
    if not args.overwrite and any((args.output / name).exists() for name in outputs):
        p.error(
            "This output already contains an analysis. Choose another --output or use --overwrite."
        )
    cap = cv2.VideoCapture(int(args.source) if live else args.source)
    writer = None
    try:
        ok, frame = cap.read()
        if not ok:
            p.error("Could not read the camera or video")
        h, w = frame.shape[:2]
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        if args.wall:
            wall = load(args.wall)
        else:
            reference = frame
            if args.reference_frame:
                other = cv2.VideoCapture(args.source)
                try:
                    if args.reference_frame >= other.get(
                        cv2.CAP_PROP_FRAME_COUNT
                    ) or not other.set(cv2.CAP_PROP_POS_FRAMES, args.reference_frame):
                        p.error("Cannot seek to reference frame")
                    read, reference = other.read()
                    if not read:
                        p.error("Cannot read reference frame")
                finally:
                    other.release()
            export(
                reference, detect(reference, device=args.device, size=args.size), out
            )
            wall = load(out / "wall.json")
        if args.calibrate_only:
            return
        if (w, h) != (wall["width"], wall["height"]):
            p.error("Wall dimensions differ. Calibrate from this source.")
        selection = load(args.route) if args.route else None
        try:
            wall = route_wall(wall, selection)
            route, starts, ends = validate_route(wall, selection)
        except (ValueError, TypeError) as exc:
            p.error(str(exc))
        (out / "used-route.json").write_text(json.dumps(selection, indent=2))
        masks = {item["id"]: np.int32(item["polygon"]) for item in wall["holds"]}
        masks = WallMasks(masks)
        if not masks:
            p.error("No holds detected. Recalibrate with a clearer frame.")
        pose = Pose(args.pose, args.device)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        if not live:
            writer = cv2.VideoWriter(
                str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )
            if not writer.isOpened():
                raise RuntimeError("Cannot create overlay.mp4")
        states = {name: Limb() for name in LIMBS}
        climb = Climb(starts, ends)
        previous = {}
        used = set()
        flagged = set()
        endpoint_times = {"start": None, "finish": None}
        paused = False
        n = visible = 0
        if not args.headless:
            cv2.namedWindow("CruxVision", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("CruxVision", int(w * min(1, 800 / h)), min(h, 800))
        start = time.monotonic()
        with (
            (out / "events.jsonl").open("w", encoding="utf8") as events,
            (out / "pose.jsonl").open("w", encoding="utf8") as poses,
        ):
            while ok:
                t = time.monotonic() - start if live else n / fps
                joints = pose.read(frame, t)
                poses.write(
                    json.dumps(
                        {
                            "frame": n,
                            "seconds": round(t, 4),
                            "joints": {
                                k: v.round(2).tolist() for k, v in joints.items()
                            },
                        }
                    )
                    + "\n"
                )
                visible += bool(joints)
                contacts = estimate(states, t, {} if paused else joints, masks, h)
                climb.update(t, contacts, route)
                for name, (status, i) in contacts.items():
                    if previous.get(name) == (status, i):
                        continue
                    previous[name] = (status, i)
                    event = {
                        "frame": n,
                        "seconds": round(t, 4),
                        "limb": name,
                        "status": status,
                        "hold_id": i,
                        "off_route": None
                        if i is None or route is None
                        else i not in route,
                        "endpoint": "start"
                        if i in starts
                        else "finish"
                        if i in ends
                        else None,
                    }
                    if i is not None:
                        used.add(i)
                        if event["off_route"]:
                            flagged.add(i)
                        role = event["endpoint"]
                        if role and "hand" in name and endpoint_times[role] is None:
                            endpoint_times[role] = event["seconds"]
                    events.write(json.dumps(event) + "\n")
                    events.flush()
                draw(
                    frame, joints, states, masks, contacts, route, starts, ends, paused
                )
                stats = climb.summary()
                duration = stats["duration"]
                label = stats["status"] + (
                    f"  {duration:.1f}s" if duration is not None else ""
                )
                cv2.putText(frame, label, (10, h - 48), 0, 0.62, (0, 0, 0), 4)
                cv2.putText(frame, label, (10, h - 48), 0, 0.62, (190, 255, 140), 1)
                if writer is not None:
                    writer.write(frame)
                n += 1
                if not args.headless:
                    elapsed = max(0.001, time.monotonic() - start)
                    cv2.putText(
                        frame,
                        f"{n / elapsed:.1f} FPS   P pause contacts   Q quit",
                        (10, h - 15),
                        0,
                        0.55,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imshow("CruxVision", frame)
                    key = cv2.waitKey(1) & 255
                    if (
                        key in (27, ord("q"))
                        or cv2.getWindowProperty("CruxVision", cv2.WND_PROP_VISIBLE) < 1
                    ):
                        break
                    if key == ord("p"):
                        paused = not paused
                if args.limit and n >= args.limit:
                    break
                ok, frame = cap.read()
        summary = {
            "climb": climb.summary(),
            "frames": n,
            "analysed_seconds": round(time.monotonic() - start if live else n / fps, 3),
            "estimated_hold_ids": sorted(used),
            "possible_off_route_ids": sorted(flagged) if route is not None else None,
            "first_hand_contact_seconds": endpoint_times,
            "frames_with_pose": visible,
            "processing_fps": round(n / (time.monotonic() - start), 2),
            "wall_id": wall.get("wall_id"),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(summary)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
