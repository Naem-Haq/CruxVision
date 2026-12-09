"""Fine-tune a segmentation checkpoint on the prepared wall images."""

import argparse
from pathlib import Path

from .prepare import OUT, ROOT


def main():
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo11s-seg.pt")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    model = YOLO(str(args.resume or args.weights))
    if args.resume:
        model.train(resume=True, device=args.device)
        return
    model.train(
        data=str(OUT / "holds.yaml"),
        project=str(ROOT / "runs"),
        name="holds",
        epochs=args.epochs,
        imgsz=800,
        batch=args.batch,
        device=args.device,
        workers=2,
        cache=False,
        max_det=500,
        seed=42,
        patience=8,
        close_mosaic=5,
        amp=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
