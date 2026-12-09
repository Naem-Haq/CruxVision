"""Compare two sets of full attempts using identical frames and wall maps."""

import argparse
import json
from pathlib import Path

from .contact import LIMBS
from .score import evaluate


def pooled(rows):
    correct, predicted, actual = (
        sum(r[k] for r in rows) for k in ("correct", "predicted", "annotated")
    )
    return {
        "correct": correct,
        "predicted": predicted,
        "annotated": actual,
        "precision": correct / max(predicted, 1),
        "recall": correct / max(actual, 1),
        "f1": 2 * correct / max(predicted + actual, 1),
    }


def compare(before, after, clips, archive):
    if len(set(clips)) != len(clips):
        raise ValueError("Duplicate clip")
    records = []
    for clip in clips:
        row = {"clip": clip}
        identity = None
        for label, root in [("before", before), ("after", after)]:
            folder = root / clip
            summary = json.loads((folder / "summary.json").read_text())
            key = (summary["frames"], summary["wall_id"])
            if identity is not None and key != identity:
                raise ValueError(f"{clip} differs in length or wall map")
            identity = key
            route = folder / "used-route.json"
            if route.exists() and json.loads(route.read_text()) is not None:
                raise ValueError(
                    "Use automatic maps without manual corrections for comparison"
                )
            result = evaluate(clip, folder / "wall.json", folder, archive)
            row[label] = {**result, **summary}
        records.append(row)
    totals = {}
    for label in ["before", "after"]:
        rows = [r[label] for r in records]
        totals[label] = {
            "frames": sum(r["frames"] for r in rows),
            "frames_with_pose": sum(r["frames_with_pose"] for r in rows),
            "overall": pooled([r["overall"] for r in rows]),
            "limbs": {name: pooled([r["limbs"][name] for r in rows]) for name in LIMBS},
        }
    return {"totals": totals, "clips": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("clips", nargs="+")
    p.add_argument("--archive", default="datasets/TheWayUp/dataset.zip")
    p.add_argument("--output", type=Path, default=Path("runs/contact-comparison.json"))
    args = p.parse_args()
    report = compare(args.before, args.after, args.clips, args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for item in report["clips"]:
        print(
            item["clip"],
            *[round(item[k]["overall"]["f1"], 4) for k in ("before", "after")],
        )
    print(report["totals"])
