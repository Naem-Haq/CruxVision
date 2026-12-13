"""Compare the original COCO checkpoint and the fine-tuned model on identical walls."""

import argparse
import json

from .prepare import OUT, ROOT


def main():
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default="yolo11s-seg.pt")
    p.add_argument("--trained", default="runs/holds/weights/best.pt")
    p.add_argument("--device", default="0")
    p.add_argument("--split", choices=("val", "test"), default="val")
    args = p.parse_args()
    output = ROOT / ("runs/comparison" if args.split == "val" else "runs/comparison-test")
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, weights in [("baseline", args.baseline), ("trained", args.trained)]:
        # Treat every predicted object as a candidate hold for both models.
        metrics = YOLO(weights).val(
            data=str(OUT / "holds.yaml"),
            split=args.split,
            single_cls=True,
            imgsz=800,
            batch=4,
            workers=0,
            device=args.device,
            conf=0.001,
            iou=0.7,
            max_det=500,
            half=False,
            plots=False,
            project=str(output),
            name=name,
            exist_ok=True,
        )
        rows[name] = {
            "weights": weights,
            "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
            "inference_ms": metrics.speed["inference"],
        }
        (output / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    main()
