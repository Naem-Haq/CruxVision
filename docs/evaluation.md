# Validation and contact checks

## Hold segmentation

Run `python -m computer_vision.compare` after preparing ClimbInst and training. Both YOLO11s-seg checkpoints used the same 290 validation images, 14,266 instances after duplicate removal, 800 px inputs, batch 4, FP32, confidence floor 0.001, NMS IoU 0.7 and up to 500 detections. See [raw metrics](validation.json). The original COCO model has no climbing-hold class, so all object predictions count as candidate holds. This measures transfer from generic segmentation. A specialist pretrained climbing model would be a separate comparison.

| Validation metric | Original COCO | Fine-tuned |
| --- | ---: | ---: |
| Box mAP50 | 40.3% | 95.2% |
| Box mAP50–95 | 30.3% | 81.1% |
| Mask mAP50 | 39.8% | 90.9% |
| Mask mAP50–95 | 26.0% | 57.7% |

These numbers come from a matched standalone evaluation. Batch and precision settings differ from training-time validation. The validation split helped select the checkpoint. The 50 test images remain reserved.

## Contact pilot

On [The Way Up](https://zenodo.org/records/15196867), standard-resolution p3/orange, YOLO11s Pose returned at least one usable landmark in 953 of 967 frames. The laptop processed 55.3 frames/s headlessly including overlay encoding, excluding calibration and model loading. This measures throughput on recorded input. Landmark presence alone cannot establish pose accuracy.

| Wall calibration | Matched reference holds | Exact contact F1 |
| --- | ---: | ---: |
| 800 px | 12 / 31 | 28.1% |
| 1600 px | 24 / 31 | 33.2% |

The higher resolution is now the video calibration default. [Per-limb results](contact-example.json) show right-foot F1 of only 12.6%. This clip informed the settings and is a development example. Evaluate separately on unseen clips.

The scorer assumes zero-based hold IDs and inclusive frame intervals. It greedily pairs predicted and reference boxes one-to-one in descending IoU order with a 0.30 minimum. It includes occluded frames and excludes nonnumeric wall annotations. A wrong hold contributes a false positive and a missed reference contact. Unknown limbs miss any annotated contact. Unmatched predictions count as false positives. Mapping errors, missed holds and pose errors all affect this score.

Extract p3/orange.mp4 from datasets/TheWayUp/dataset.zip into datasets/sample, preserving p3. Keep the ZIP for annotations. From the repository with the environment active, run

```powershell
python -m computer_vision.track datasets/sample/p3/orange.mp4 --headless --output runs/climb
python -m computer_vision.score p3/orange runs/climb/wall.json runs/climb
```

Repeat with `--size 800` and a separate output directory to compare calibration resolutions. Use the same clip and frame alignment throughout.
