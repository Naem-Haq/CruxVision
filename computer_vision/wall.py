"""Build an offline, selectable SVG wall map from a wall photograph."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink"]
EDGES = [6, 19, 36, 82, 99, 131, 153, 174]
COLOURS = NAMES + ["black", "grey", "white", "unknown"]


def classify(image, polygon):
    x, y, w, h = cv2.boundingRect(polygon)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [polygon - [x, y]], 255)
    inner = cv2.erode(
        mask,
        np.ones((3, 3), np.uint8),
        iterations=max(1, min(w, h) // 16),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    hsv = cv2.cvtColor(image[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
    pixels = hsv[(inner if inner.any() else mask) > 0]
    if len(pixels) < 5:
        return "unknown"
    hue, s, v = pixels.T
    vivid = (s >= 65) & (v >= 45)
    if vivid.mean() < 0.25:
        light = np.median(v)
        return "black" if light < 70 else "white" if light > 185 else "grey"
    votes = np.bincount(np.searchsorted(EDGES, hue[vivid], side="right") % 8)
    return NAMES[votes.argmax()] if votes.max() >= 0.45 * votes.sum() else "unknown"


def export(image, holds, output):
    output.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    groups = {}
    shapes = []
    for hold in holds:
        colour = hold["colour"]
        groups.setdefault(colour, []).append(hold["id"])
        points = " ".join(f"{x},{y}" for x, y in hold["polygon"])
        shapes.append(
            f'<polygon data-id="{hold["id"]}" data-c="{colour}" points="{points}"><title>#{hold["id"]} {colour} {hold["confidence"]:.0%}</title></polygon>'
        )
    wall_id = hashlib.sha256(image.tobytes() + json.dumps(holds).encode()).hexdigest()
    script = Path(__file__).with_name("route.js").read_text(encoding="utf8")
    (output / "wall.json").write_text(
        json.dumps(
            {
                "wall_id": wall_id,
                "width": w,
                "height": h,
                "holds": holds,
                "routes": groups,
            }
        ),
        encoding="utf8",
    )
    photo = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    options = "".join(
        f'<option value="{c}">{c} ({len(ids)})</option>'
        for c, ids in sorted(groups.items())
    )
    page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CruxVision wall map</title><style>
body{{background:#12191e;color:white;font:18px system-ui;text-align:center}}
select{{font:inherit;padding:.35em}}svg{{display:block;width:100%;height:84vh;margin-top:1em}}
polygon{{stroke:#aaff45;stroke-width:2;vector-effect:non-scaling-stroke;fill:#afff4533}}
polygon{{cursor:pointer}}polygon.off{{stroke:transparent;fill:transparent}}
polygon:hover{{stroke:white;fill:#ffffff55}}button{{font:inherit;padding:.35em}}polygon.start{{stroke:cyan;fill:#00ffff55;stroke-width:4}}polygon.finish{{stroke:#ff65cf;fill:#ff65cf55;stroke-width:4}}</style><body data-wall="{wall_id}">
<strong>CruxVision</strong> &nbsp; <label>Route colour <select id="route"><option value="">All ({len(holds)})</option>{options}</select></label>
<label>Edit <select id="mode"><option value="route">Route</option><option value="start">Start (cyan)</option><option value="finish">Finish (pink)</option></select></label> <button id="save">Save route</button>
<p>Choose an edit mode and tap holds to toggle them. Multiple starts and finishes are allowed. Changing colour resets the selection. <output></output></p>
<svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" href="data:image/jpeg;base64,{photo}"/>{"".join(shapes)}</svg>
<script>{script}</script>"""
    (output / "wall.html").write_text(page, encoding="utf8")
    print(output / "wall.html", {c: len(ids) for c, ids in groups.items()})


def detect(
    image, weights="runs/holds/weights/best.pt", conf=0.3, device=None, size=800
):
    from ultralytics import YOLO

    result = YOLO(weights).predict(
        image, imgsz=size, conf=conf, device=device, max_det=500
    )[0]
    holds = []
    if result.masks is not None:
        for points, score in zip(
            result.masks.xy, result.boxes.conf.tolist(), strict=True
        ):
            poly = np.rint(points).astype(np.int32)
            if len(poly) < 3 or cv2.contourArea(poly) < 1:
                continue
            poly = np.clip(poly, [0, 0], np.array(image.shape[1::-1]) - 1).astype(
                np.int32
            )
            holds.append(
                {
                    "id": len(holds) + 1,
                    "colour": classify(image, poly),
                    "confidence": round(score, 4),
                    "polygon": poly.tolist(),
                }
            )
    return holds


def main():

    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--weights", default="runs/holds/weights/best.pt")
    p.add_argument("--output", type=Path, default=Path("runs/wall"))
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--device", default=None)
    p.add_argument("--size", type=int, default=800)
    args = p.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        p.error("Cannot read wall photo")
    holds = detect(image, args.weights, args.conf, args.device, args.size)
    export(image, holds, args.output)


if __name__ == "__main__":
    main()
