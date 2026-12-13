"""Same-origin browser application for the local CruxVision models."""

import hashlib
import json
import os
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from computer_vision.auto_route import RouteDetector
from computer_vision.climb import Climb
from computer_vision.contact import (
    LIMBS,
    Limb,
    Pose,
    WallMasks,
    estimate,
    raised_hand,
    route_wall,
    validate_route,
)
from computer_vision.prepare import ROOT
from computer_vision.registration import features, register, surface_ids, wall_joints
from computer_vision.wall import detect

app = FastAPI(title="CruxVision")
allowed_hosts = os.getenv("CRUX_HOSTS", "localhost,127.0.0.1").split(",")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
MAX_FRAME = 8 * 1024 * 1024
# Limit CPU contention between wall alignment, decoding, and pose preprocessing.
cv2.setNumThreads(min(8, cv2.getNumberOfCPUs()))
model_lock = Lock()
wall_features = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wall-features")
walls = OrderedDict()


def decode(data):
    if not data or len(data) > MAX_FRAME:
        raise ValueError("Frame must be under 8 MB.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape[:2]) > 4096:
        raise ValueError("Use a readable image up to 4096 pixels per side.")
    return image


@lru_cache(maxsize=1)
def segmenter():
    from ultralytics import YOLO

    weights = ROOT / "runs/holds/weights/best.pt"
    if not weights.is_file():
        raise FileNotFoundError(
            "Set up the trained hold checkpoint in runs/holds/weights/best.pt."
        )
    return YOLO(str(weights))


@lru_cache(maxsize=1)
def pose_model():
    from ultralytics import YOLO

    return YOLO(str(ROOT / "yolo11s-pose.pt"))


def calibrate(data):
    """Build a hold map and feature reference in the same image coordinates."""
    image = decode(data)
    with model_lock:
        holds = detect(image, size=1600, model=segmenter())
    height, width = image.shape[:2]
    wall_id = hashlib.sha256(data + json.dumps(holds).encode()).hexdigest()
    wall = {"wall_id": wall_id, "width": width, "height": height, "holds": holds}
    return wall, features(image)


@app.get("/api/health")
def health():
    return {"ready": (ROOT / "runs/holds/weights/best.pt").is_file()}


@app.get("/api/sample/{kind}")
def sample(kind: str):
    samples = {
        "photo": ("datasets/ClimbInst/validation/images/650.jpg", "image/jpeg"),
        "video": ("datasets/sample/p3/orange.mp4", "video/mp4"),
    }
    entry = samples.get(kind)
    if entry is None or not (ROOT / entry[0]).is_file():
        raise HTTPException(404, "Sample media is unavailable.")
    return FileResponse(ROOT / entry[0], media_type=entry[1])


@app.post("/api/wall")
async def wall(request: Request, parent: str = ""):
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_FRAME:
            raise HTTPException(413, "Frame must be under 8 MB.")
    try:
        # Store wall metadata on the event loop after inference completes.
        if parent:
            previous = walls.get(parent)
            if previous is None:
                raise HTTPException(404, "Wall calibration expired. Detect holds again.")
            result, reference = await run_in_threadpool(add_reference, *previous, bytes(data))
        else:
            result, base = await run_in_threadpool(calibrate, bytes(data))
            reference = [(base, np.eye(3))]
        return cache_wall(result, reference)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


def cache_wall(result, reference):
    wall_id = result["wall_id"]
    walls[wall_id] = (result, reference)
    walls.move_to_end(wall_id)
    if len(walls) > 24:
        walls.popitem(last=False)
    return result


@app.post("/api/wall/search")
async def search_wall(request: Request, parent: str, photos: int):
    previous = walls.get(parent)
    if previous is None:
        raise HTTPException(404, "Wall calibration expired. Detect holds again.")
    if not 1 <= photos <= 3:
        raise HTTPException(400, "Choose one to three wall photos.")
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > 32 * 1024 * 1024:
            raise HTTPException(413, "The calibration search is too large.")
    entries = []
    offset = 0
    while offset + 4 <= len(payload) and len(entries) < photos + 24:
        size = struct.unpack_from("<I", payload, offset)[0]
        offset += 4
        if not 0 < size <= MAX_FRAME or offset + size > len(payload):
            raise HTTPException(400, "Invalid calibration image.")
        entries.append(bytes(payload[offset:offset + size]))
        offset += size
    if offset != len(payload) or len(entries) <= photos:
        raise HTTPException(400, "Invalid calibration search.")
    try:
        result, views, matches = await run_in_threadpool(
            search_references, *previous, entries[:photos], entries[photos:]
        )
        return {"wall": cache_wall(result, views), "matches": matches}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


def match_view(views, image, joints, preferred=0, measured=None, surfaces=None):
    observed = measured if measured is not None else features(image)
    for index in [preferred, *(i for i in range(len(views)) if i != preferred)]:
        reference, wall_to_view = views[index]
        current = register(reference, image, joints, observed, surfaces)
        if current is not None:
            return current @ wall_to_view, index
    return None, preferred


def add_reference(wall, views, data):
    if len(views) >= 4:
        raise ValueError("Choose up to three wall photos.")
    image = decode(data)
    if image.shape[:2] != (wall["height"], wall["width"]):
        raise ValueError("Reference photos must use the calibration canvas dimensions.")
    observed = features(image)
    matrix, _ = match_view(views, image, {}, measured=observed)
    if matrix is None:
        # Matching a still photo can benefit from more detail than continuous
        # video tracking can afford. Keep the lightweight live descriptors.
        detailed = features(image, max_side=1600, limit=3000)
        matrix, _ = match_view(views, image, {}, measured=detailed)
    if matrix is None:
        raise HTTPException(422, "Insufficient overlap with the calibrated wall.")
    return merge_reference(wall, views, data, image, observed, matrix)


def search_references(wall, views, photos, frames):
    """Align photos through the wall map or a video frame already tied to it."""
    frame_features = []
    shape = (wall["height"], wall["width"])
    for data in frames:
        frame = decode(data)
        if frame.shape[:2] != shape:
            raise ValueError("Video frame dimensions changed during calibration.")
        frame_features.append((frame, features(frame)))
    pending = {}
    for index, data in enumerate(photos):
        image = decode(data)
        if image.shape[:2] != shape:
            raise ValueError("Reference photos must use the calibration canvas dimensions.")
        pending[index] = (image, features(image))
    matches = [None] * len(photos)
    options = [(reference, matrix, -1) for reference, matrix in views]
    while pending:
        linked = list(options)
        for index, (frame, measured) in enumerate(frame_features):
            matrix, _ = match_view(views, frame, {}, measured=measured)
            if matrix is not None:
                linked.append((measured, matrix, index))
        accepted = []
        for index, (image, observed) in pending.items():
            best = None
            for detailed in (False, True):
                measured = features(image, max_side=1600, limit=3000) if detailed else observed
                for reference, wall_to_frame, frame_index in linked:
                    inliers = []
                    photo_transform = register(reference, image, {}, measured, inliers=inliers)
                    if photo_transform is not None and (best is None or inliers[0] > best[0]):
                        best = (inliers[0], frame_index, photo_transform @ wall_to_frame)
                if best is not None:
                    break
            if best is not None:
                _, matches[index], transform = best
                wall, views = merge_reference(wall, views, photos[index], image, observed, transform)
                options.append((observed, transform, -1))
                accepted.append(index)
        if not accepted:
            break
        for index in accepted:
            del pending[index]
    return wall, views, matches


def merge_reference(wall, views, data, image, observed, matrix):
    inverse = np.linalg.inv(matrix)
    holds = list(wall["holds"])
    outlines = [np.int32(h["polygon"]) for h in holds]
    next_id = max((h["id"] for h in holds), default=0) + 1
    with model_lock:
        detected = detect(image, size=1600, model=segmenter())
    for hold in detected:
        points = cv2.perspectiveTransform(np.float32([hold["polygon"]]), inverse)[0]
        if not np.isfinite(points).all() or np.abs(points).max() > 8 * max(image.shape):
            continue
        poly = np.rint(points).astype(np.int32)
        area = cv2.contourArea(poly)
        centre = tuple(poly.mean(0))
        if area < 4 or any(cv2.pointPolygonTest(old, centre, True) >= -max(3, np.sqrt(area)*0.35) for old in outlines):
            continue
        holds.append({**hold, "polygon": poly.tolist(), "id": next_id})
        outlines.append(poly)
        next_id += 1
    key = hashlib.sha256(wall["wall_id"].encode() + data).hexdigest()
    return {**wall, "holds": holds, "wall_id": key}, [*views, (observed, matrix)]


class Attempt:
    """Keep calibration, pose identity and contact history for one connection."""

    def __init__(self, wall_map, selection, reference, automatic=False):
        self.views = reference if isinstance(reference, list) else [(reference, np.eye(3))]
        self.active_view = 0
        mapped = route_wall(wall_map, selection)
        self.wall = {**mapped, "holds": list(mapped["holds"])}
        self.last_scan = -10.0
        self.coverage = []
        self.ids, self.starts, self.finishes = validate_route(self.wall, selection)
        self.detector = RouteDetector(self.wall["holds"]) if automatic else None
        if automatic:
            self.ids = None
        self.masks = WallMasks(
            {h["id"]: np.int32(h["polygon"]) for h in self.wall["holds"]}
        )
        self.states = {name: Limb() for name in LIMBS}
        with model_lock:
            self.pose = Pose(None, None, model=pose_model())
        self.last = -1
        self.climb = Climb(self.starts, self.finishes)
        self.used = set()
        self.off = set()
        self.endpoints = {"start": None, "finish": None}
        self.unverified_samples = 0

    def extend_wall(self, image, matrix, joints, t):
        """Map newly visible wall areas back into the original coordinate system."""
        if self.detector is None or matrix is None or t - self.last_scan < 2:
            return []
        h, w = image.shape[:2]
        inverse = np.linalg.inv(matrix)
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        view = cv2.perspectiveTransform(corners[None], inverse)[0]
        if not cv2.isContourConvex(view):
            return []
        area = cv2.contourArea(view)
        if area < 1 or any(
            cv2.intersectConvexConvex(view, old)[0] > 0.84 * area
            for old in [corners, *self.coverage]
        ):
            return []
        self.last_scan = t
        with model_lock:
            detected = detect(image, size=1600, model=segmenter())
        self.coverage.append(view)
        added = []
        next_id = max(self.masks, default=0) + 1
        body = np.array(list(joints.values()))
        for hold in detected:
            pixels = np.float32(hold["polygon"])
            center = pixels.mean(0)
            if (
                len(body) >= 5
                and np.all(center >= body.min(0))
                and np.all(center <= body.max(0))
            ):
                continue
            poly = np.rint(cv2.perspectiveTransform(pixels[None], inverse)[0]).astype(
                np.int32
            )
            point = tuple(poly.mean(0))
            if (
                cv2.pointPolygonTest(corners, point, False) >= 0
                or cv2.contourArea(poly) < 4
            ):
                continue
            radius = max(3, np.sqrt(cv2.contourArea(poly)) * 0.35)
            if any(
                cv2.pointPolygonTest(old, point, True) >= -radius
                for old in self.masks.values()
            ):
                continue
            item = {**hold, "id": next_id, "polygon": poly.tolist(), "first_seen": t}
            self.masks[next_id] = poly
            self.wall["holds"].append(item)
            added.append(item)
            if item["colour"] != "unknown":
                self.detector.colours[next_id] = item["colour"]
                if self.ids is not None and item["colour"] == self.detector.confirmed:
                    self.ids.add(next_id)
            next_id += 1
        if added:
            self.masks = WallMasks(self.masks)
        return added

    def frame(self, data, t):
        """Process one JPEG at increasing media time and return its overlay and statistics."""
        start = perf_counter()
        if not np.isfinite(t) or t <= self.last:
            raise ValueError(
                "Timestamps must increase. Start a new analysis after seeking."
            )
        image = decode(data)
        h, w = image.shape[:2]
        if (w, h) != (self.wall["width"], self.wall["height"]):
            raise ValueError("Frame dimensions changed. Calibrate again.")
        pending_features = wall_features.submit(features, image)
        with model_lock:
            joints = self.pose.read(image, t)
        self.last = t
        surfaces = []
        matrix, self.active_view = match_view(
            self.views, image, joints, self.active_view, pending_features.result(), surfaces
        )
        secondary_ids = []
        secondary_matrix = None
        masks = self.masks
        if surfaces:
            surface = surfaces[0]
            wall_to_view = self.views[self.active_view][1]
            secondary_ids = surface_ids(self.masks, wall_to_view, surface)
            if secondary_ids:
                secondary_matrix = surface[0] @ wall_to_view
                # Put secondary-plane masks into the same space as the inverse-projected joints.
                to_wall = np.linalg.inv(matrix) @ secondary_matrix
                masks = WallMasks({**self.masks, **{
                    i: np.rint(cv2.perspectiveTransform(
                        np.float32([self.masks[i]]), to_wall
                    )[0]).astype(np.int32) for i in secondary_ids
                }})
        added = self.extend_wall(image, matrix, joints, t) if not secondary_ids else []
        if matrix is None:
            self.states = {name: Limb() for name in LIMBS}
        masks = masks if secondary_ids else self.masks
        visibility = hold_visibility(masks, matrix, joints, w, h)
        contacts, possible = visible_contacts(
            self.states, t, wall_joints(matrix, joints), masks, h, visibility
        )
        self.unverified_samples += sum(state in {"unknown", "possible"} for state, _ in contacts.values())
        if self.detector and self.ids is None:
            votes = {
                name: contacts[name]
                for name, (tip, _) in LIMBS.items()
                if name.endswith("_hand") and raised_hand(joints, tip)
            }
            self.detector.update(votes, t)
            if self.detector.confirmed:
                self.ids = {
                    i
                    for i, c in self.detector.colours.items()
                    if c == self.detector.confirmed
                }
        self.climb.update(
            t, contacts, self.ids, self.detector.colours if self.detector else None
        )
        for limb, (_, hold) in contacts.items():
            if hold is None:
                continue
            self.used.add(hold)
            if (
                self.ids is not None
                and hold not in self.ids
                and (self.detector is None or hold in self.detector.colours)
            ):
                self.off.add(hold)
            if "hand" in limb:
                for key, ids in (("start", self.starts), ("finish", self.finishes)):
                    if hold in ids and self.endpoints[key] is None:
                        self.endpoints[key] = t
        return {
            "added": added,
            "secondary": {"ids": secondary_ids, "projection": secondary_matrix.flatten().tolist()}
            if secondary_matrix is not None else None,
            "reference_index": self.active_view if matrix is not None else None,
            "projection": matrix.flatten().tolist() if matrix is not None else None,
            "climb": {**self.climb.summary(), "unverified_samples": self.unverified_samples},
            "detection": self.detector.status() if self.detector else None,
            "joints": {i: v.tolist() for i, v in joints.items()},
            "contacts": contacts,
            "possible_contacts": possible,
            "visibility": visibility,
            "used": len(self.used),
            "off": sorted(self.off),
            "endpoints": self.endpoints,
            "milliseconds": round((perf_counter() - start) * 1000),
            "seconds": t,
        }


def hold_visibility(masks, matrix, joints, width, height):
    """Estimate visibility in frame pixels from projected bounds and torso overlap."""
    if matrix is None or not masks:
        return dict.fromkeys(masks, "uncertain")
    bounds = masks.bounds
    top_left, bottom_right = bounds[:, :2], bounds[:, :2] + bounds[:, 2:]
    centres = (top_left + bottom_right) / 2
    points = np.stack((top_left, bottom_right, centres,
                       np.column_stack((top_left[:, 0], bottom_right[:, 1])),
                       np.column_stack((bottom_right[:, 0], top_left[:, 1]))), axis=1)
    projected = cv2.perspectiveTransform(points.reshape(1, -1, 2), matrix).reshape(-1, 5, 2)
    low, high = projected.min(axis=1), projected.max(axis=1)
    size = np.array([width, height])
    outside = np.any((high <= 0) | (low >= size), axis=1)
    clipped = np.any((low < 0) | (high >= size), axis=1)
    torso = [joints[i] for i in (5, 6, 12, 11) if i in joints]
    hull = cv2.convexHull(np.float32(torso)) if len(torso) >= 3 else None
    states = {}
    for index, hold in enumerate(masks.ids):
        state = "visible"
        if outside[index]:
            state = "out-of-frame"
        elif hull is not None and cv2.pointPolygonTest(hull, tuple(projected[index, 2]), False) >= 0:
            state = "occluded"
        elif clipped[index]:
            state = "uncertain"
        states[hold] = state
    return states


def visible_contacts(states, t, joints, masks, height, visibility):
    """Keep uncertain candidates for replay while excluding them from scored contacts."""
    contacts = estimate(states, t, joints, masks, height)
    possible = {}
    for limb, (status, hold) in contacts.items():
        pending = states[limb].pending
        candidate = pending if pending is not None else hold
        if candidate is None:
            continue
        evidence = visibility.get(candidate, "uncertain")
        if status != "contact" or hold != pending or evidence != "visible":
            contacts[limb] = ("possible", None)
            possible[limb] = {"hold": candidate, "reason": evidence if evidence != "visible" else "unsettled"}
            if evidence != "visible":
                states[limb] = Limb()
    return contacts, possible


@app.websocket("/api/track")
async def track(socket: WebSocket):
    host = socket.headers.get("host")
    if (
        host is None
        or host.split(":")[0] not in allowed_hosts
        or socket.headers.get("origin") not in {f"http://{host}", f"https://{host}"}
    ):
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        config = await socket.receive_json()
        if not isinstance(config, dict):
            raise TypeError("Invalid tracking configuration.")
        wall_map = walls.get(config["wall_id"])
        if wall_map is None:
            raise ValueError("Wall calibration expired. Calibrate again.")
        attempt = await run_in_threadpool(
            Attempt,
            wall_map[0],
            config.get("route"),
            wall_map[1],
            config.get("automatic") is True,
        )
        await socket.send_json({"ready": True})
        while True:
            packet = await socket.receive_bytes()
            if len(packet) < 9 or len(packet) > MAX_FRAME + 8:
                raise ValueError("Invalid tracking frame.")
            t = float(np.frombuffer(packet[:8], dtype="<f8")[0])
            result = await run_in_threadpool(attempt.frame, packet[8:], t)
            await socket.send_json(result)
    except WebSocketDisconnect:
        pass
    except (ValueError, KeyError, TypeError) as exc:
        await socket.send_json({"error": str(exc)})
        await socket.close(code=1008)


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
