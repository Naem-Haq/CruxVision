"""Convert ClimbInst LabelMe polygons without modifying the source."""

import json
import shutil
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "holds"


def polygon(points, w, h):
    coords = [(x / w, y / h) for x, y in points]
    if not all(isfinite(v) for pair in coords for v in pair):
        raise ValueError("Nonfinite point")
    coords = [(min(1, max(0, x)), min(1, max(0, y))) for x, y in coords]
    area = sum(x * b - y * a for (x, y), (a, b) in zip(coords, coords[1:] + coords[:1]))
    if len(set(coords)) < 3 or abs(area) < 1e-12:
        raise ValueError("Degenerate polygon")
    return "0 " + " ".join(f"{v:.9g}" for pair in coords for v in pair)


def prepare():
    for split in ("train", "validation", "test"):
        source = ROOT / "datasets" / "ClimbInst" / split
        images, labels = (OUT / k / split for k in ("images", "labels"))
        for folder in images, labels:
            folder.mkdir(parents=True, exist_ok=True)
        files = sorted((source / "annotations").glob("*.json"))
        if not files:
            raise ValueError(source)
        count = 0
        for file in files:
            data = json.loads(file.read_text(encoding="utf8"))
            image = source / "images" / Path(data["imagePath"]).name
            rows = []
            for shape in data["shapes"]:
                if shape.get("shape_type", "polygon") != "polygon":
                    raise ValueError(file)
                rows.append(
                    polygon(shape["points"], data["imageWidth"], data["imageHeight"])
                )
            dest = images / image.name
            if not dest.exists() or dest.stat().st_size != image.stat().st_size:
                shutil.copyfile(image, dest)
            (labels / (image.stem + ".txt")).write_text(
                "\n".join(rows) + "\n", encoding="ascii"
            )
            count += len(rows)
        print(split, len(files), count, flush=True)
    (OUT / "holds.yaml").write_text(
        json.dumps(
            {
                "path": OUT.as_posix(),
                "train": "images/train",
                "val": "images/validation",
                "test": "images/test",
                "names": ["hold_or_volume"],
            }
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    prepare()
