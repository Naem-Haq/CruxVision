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
    # Chalk desaturates coloured holds. Require a consistent green excess
    # across interior pixels so isolated wall pixels cannot decide the colour.
    b, g, r = (
        image[y : y + h, x : x + w][(inner if inner.any() else mask) > 0]
        .astype(float)
        .T
    )
    green = g - np.maximum(b, r)
    if (
        np.median(green) >= 4
        and np.mean((green >= 3) & (hue >= 36) & (hue <= 82)) >= 0.55
    ):
        return "green"
    # On a warm-lit wall the red channel can approach green even on a
    # chalky green hold. Check the green excess over both other channels.
    excess = g - (r + b) / 2
    if np.median(s) < 70 and np.median(v) >= 75 and np.median(g - b) >= 6:
        # Estimate a warm cast only from a reasonably neutral surrounding
        # surface. A painted green panel is an unreliable white reference.
        margin = max(4, min(w, h) // 2)
        left, top = max(0, x - margin), max(0, y - margin)
        patch = image[top : y + h + margin, left : x + w + margin]
        outside = np.ones(patch.shape[:2], bool)
        outside[y - top : y - top + h, x - left : x - left + w] = False
        cast = 0.0
        if outside.any():
            background = np.median(patch[outside], axis=0)
            if np.ptp(background) < 30 and background.min() > 90:
                cast = np.clip(background[2] - background[1], 0, 10)
        if (
            np.median(excess) + cast / 2 >= 4
            and np.percentile(excess, 75) + cast / 2 >= 6
            and np.median(g - r) + cast >= -4
        ):
            return "green"
    vivid = (s >= 65) & (v >= 45)
    if vivid.mean() < 0.25:
        # Chalk and warm lighting can shift muted purple toward blue in HSV.
        # Both red and blue must exceed green inside the hold.
        purple = (hue >= 119) & (hue < 153) & (r - g >= 2) & (b - g >= 4) & (v >= 45)
        if purple.mean() >= 0.38 and np.median(r - g) >= 3 and np.median(b - g) >= 4:
            return "purple"
        light = np.median(v)
        return (
            "black" if np.percentile(v, 75) < 52 else "white" if light > 185 else "grey"
        )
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
polygon:hover{{stroke:white;fill:#ffffff55}}button{{font:inherit;padding:.35em}}polygon.start{{stroke:cyan;fill:#00ffff55;stroke-width:4}}polygon.finish{{stroke:#ff65cf;fill:#ff65cf55;stroke-width:4}}body{{margin:0;padding:16px;background:#101920;font:16px system-ui;color:#eef6fa}}
strong{{color:#b4fa73;margin-right:1em;font-size:21px}}
button,select,.load{{display:inline-block;background:#22313e;color:white;border:1px solid #546674;border-radius:7px;padding:8px;margin:3px;cursor:pointer}}
#save{{background:#b4fa73;color:#13210a}}button:disabled{{opacity:.45}}
.load input{{position:absolute;width:1px;height:1px;opacity:0}}.load:focus-within{{outline:2px solid cyan}}
p{{margin:8px}}#hint{{color:#b8cad5}}svg{{height:72vh;margin:0}}
</style><body data-wall="{wall_id}">
<strong>CruxVision</strong> &nbsp; <label>Route colour <select id="route"><option value="">All ({len(holds)})</option>{options}</select></label>
<label>Edit <select id="mode"><option value="route">Route</option><option value="start">Start (cyan)</option><option value="finish">Finish (pink)</option><option value="add">Add missed hold</option></select></label> <button id="undo">Undo</button> <label class="load">Open route<input id="load" type="file" accept=".json"></label> <button id="save">Save route</button>
<p><output></output></p><p id="hint" role="status"></p>
<svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" href="data:image/jpeg;base64,{photo}"/>{"".join(shapes)}</svg>
<script>{script}</script>"""
    (output / "wall.html").write_text(page, encoding="utf8")
    print(output / "wall.html", {c: len(ids) for c, ids in groups.items()})


def is_hold_outline(polygon, image_shape):
    height, width = image_shape[:2]
    return len(polygon) >= 3 and 1 <= cv2.contourArea(polygon) <= 0.05 * height * width


def detect(
    image,
    weights="runs/holds/weights/best.pt",
    conf=0.3,
    device=None,
    size=800,
    model=None,
):
    from ultralytics import YOLO

    if model is None:
        model = YOLO(weights)
    result = model.predict(image, imgsz=size, conf=conf, device=device, max_det=500)[0]
    holds = []
    if result.masks is not None:
        for points, score in zip(
            result.masks.xy, result.boxes.conf.tolist(), strict=True
        ):
            poly = np.rint(points).astype(np.int32)
            if not is_hold_outline(poly, image.shape):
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
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if not args.overwrite and any(
        (args.output / name).exists() for name in ("wall.json", "wall.html")
    ):
        p.error(
            "A wall map already exists. Choose another --output or use --overwrite."
        )
    image = cv2.imread(args.image)
    if image is None:
        p.error("Cannot read wall photo")
    holds = detect(image, args.weights, args.conf, args.device, args.size)
    export(image, holds, args.output)


if __name__ == "__main__":
    main()
