# Testing and performance evaluation

## Hold segmentation

Run `python -m computer_vision.compare` after preparing ClimbInst and training. Both YOLO11s-seg checkpoints used the same 290 validation images, 14,266 instances after duplicate removal, 800 px inputs, batch 4, FP32, confidence floor 0.001, NMS IoU 0.7 and up to 500 detections. See [raw metrics](validation.json). The original COCO model has no climbing-hold class, so all object predictions count as candidate holds. This measures transfer from generic segmentation. A specialist pretrained climbing model would be a separate comparison.

| Validation metric | Original COCO | Fine-tuned |
| --- | ---: | ---: |
| Box mAP50 | 40.3% | 95.2% |
| Box mAP50–95 | 30.3% | 81.1% |
| Mask mAP50 | 39.8% | 90.9% |
| Mask mAP50–95 | 26.0% | 57.7% |

These numbers come from a matched standalone evaluation. Batch and precision settings differ from training-time validation. The validation split helped select the checkpoint.

Run `python -m computer_vision.compare --split test` to repeat the comparison on the held-out split. Both checkpoints used the same settings on 50 images with 3,433 annotated holds and volumes. See the [held-out metrics](held-out-segmentation.json).

| Held-out metric | Original COCO | Fine-tuned |
| --- | ---: | ---: |
| Box precision | 51.9% | 91.7% |
| Box recall | 54.1% | 89.4% |
| Box mAP50 | 37.6% | 94.8% |
| Box mAP50–95 | 29.0% | 81.7% |
| Mask precision | 51.6% | 89.5% |
| Mask recall | 53.8% | 86.8% |
| Mask mAP50 | 37.3% | 91.9% |
| Mask mAP50–95 | 26.4% | 59.3% |

Mask mAP50–95 averages precision over IoU thresholds from 0.50 to 0.95. The separate [mask-overlap check](mask-overlap.json) filters predictions at confidence 0.25, then greedily pairs masks one-to-one from highest IoU down to 0.50. It also averages over all ground-truth masks, assigning zero to missed masks.

| Mask overlap on the same 3,433 annotations | Original COCO | Fine-tuned |
| --- | ---: | ---: |
| Candidate masks | 109 | 3,725 |
| Matched masks | 76 | 3,108 |
| Mean IoU among matches | 91.7% | 81.5% |
| Mean IoU over all reference masks, including misses | 2.0% | 73.8% |

The generic checkpoint's high matched-only IoU is based on 2.2% of the references. The fine-tuned model matches 90.5%.

~~~powershell
python -m computer_vision.compare --split test --mask-iou
~~~

## Hold colour and lighting

We sampled 64 annotated hold polygons from the Kaggle Indoor Climbing Gym Hold Segmentation archive using seed 6524, then assigned colour by visually inspecting the masked crops before running the classifier. We scored the 32 crops with a clear or supported label from 12 photographs. The [label file](colour-evaluation-labels.csv) retains the excluded crops as blank labels. Using dataset-provided masks isolates colour classification. The sample is small and may overlap with source images used by ClimbInst. It measures classification on these masks rather than end-to-end route identification.

| Lighting condition | Correct | Accuracy |
| --- | ---: | ---: |
| Original photographs | 28 / 32 | 87.5% |
| Digitally darkened | 27 / 32 | 84.4% |
| Simulated warm cast | 22 / 32 | 68.8% |
| Simulated cool cast | 23 / 32 | 71.9% |

The sole purple sample was classified as pink on the original image, and both white samples were misclassified. These numbers do not estimate per-class accuracy reliably. The [confusion counts and BGR multipliers](colour-evaluation.json) record the lighting experiment.

~~~powershell
python -m computer_vision.evaluate_colours
~~~

## Revised contact tracking

The revised tracker focuses pose inference on the climber after initial acquisition and falls back to the full frame when necessary. It uses the wrist directly and estimates the shoe contact point 30% of a torso length below the ankle. A bounding-box filter skips distant masks before exact polygon distance checks.

We used both p3 clips for development. Four other participants provided the comparison below. Each pair used the same automatic 1600 px calibration map, the same frames and the same scoring code, without manual edits or route hints. The clips share the same two sport routes, so performance on new bouldering walls remains unmeasured.

| Exact limb and hold F1 | Original | Revised |
| --- | ---: | ---: |
| p2a green | 29.1% | 56.4% |
| p4 orange | 24.9% | 40.2% |
| p8 orange | 17.6% | 32.6% |
| p5 green | 19.5% | 38.3% |
| Pooled across 6,225 frames | 23.0% | 42.6% |

Pooled precision rose from 25.5% to 46.5% and recall from 20.9% to 39.3%. Frames with at least one usable landmark rose from 6,010 to 6,206. Revised left and right foot F1 reached 26.9% and 36.3%. Review apparent contacts and off-route flags manually, especially during occlusion or camera drift. See [per-clip counts and per-limb metrics](contact-comparison.json).

To reproduce the paired scores, use the tracker at commit `44f17e6` for the original runs and the current tracker for revised runs. Store each attempt under its clip path in the corresponding root, for example `runs/before/p2a/green`. Copy the original wall.json into each revised attempt folder and pass it with `--wall`. Use complete standard-resolution recordings. The comparison checks paired frame counts and wall IDs and pools contact counts before calculating F1.

```powershell
python -m computer_vision.compare_contacts runs/before runs/improved p2a/green p4/orange p8/orange p5/green
```

### Temporal filtering ablation

Replay the revised pose logs against the same wall maps and labels. Both variants use the same per-frame radius and polygon distances. The filtered variant adds landmark smoothing, a movement speed gate, a short dwell before confirming contact and hysteresis when releasing a hold.

| Pooled metric | Immediate assignment | Temporal filtering |
| --- | ---: | ---: |
| Precision | 40.1% | 46.5% |
| Recall | 38.1% | 39.3% |
| Exact limb and hold F1 | 39.1% | 42.6% |

Filtering yielded 242 additional correct contacts and 2,009 fewer predicted contacts over 6,225 frames. See the [per-clip ablation counts](contact-filtering.json).

| Labelled contact subset | Limb-frames | Immediate recall | Filtered recall |
| --- | ---: | ---: | ---: |
| Annotated as occluded | 5,062 | 22.1% | 21.7% |
| Outside annotated occlusion | 14,524 | 43.7% | 45.5% |
| Higher estimated speed | 798 | 21.1% | 28.3% |
| Lower estimated speed | 17,190 | 42.1% | 43.5% |
| Speed unavailable | 1,598 | 3.9% | 0.0% |

Speed is a proxy from adjacent tracked wrist or ankle positions. The higher-speed subset requires displacement of at least 0.30 image heights per second. Jitter can enter that subset and missing joints are counted separately. These are recall measurements on reference contacts. The replay evaluates the contact filter and does not apply the web app's uncertainty policy.

```powershell
python -m computer_vision.compare_filtering runs/improved p2a/green p4/orange p8/orange p5/green
```

## Browser throughput and resource use

Headless Edge on Windows used a local FastAPI server and an RTX 5070 Ti Laptop GPU. We calibrated each recording, started analysis during native-rate playback and measured steady-state results from video time 3 to 15 seconds. The browser measured capture-to-result latency through WebSocket response receipt. Frame drops came from the video element's playback counters. See the [browser measurements](browser-performance.json).

| Source and viewport | Playback FPS | Dropped video frames | Tracking samples/s | Median capture-to-result | p95 capture-to-result |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public sample, desktop | 24.91 | 0 | 8.17 | 120.6 ms | 130.8 ms |
| Handheld pan, desktop | 58.96 | 1 | 7.75 | 130.2 ms | 139.2 ms |
| Same handheld clip, 390 × 844 viewport | 58.96 | 0 | 8.17 | 120.6 ms | 134.6 ms |

All three runs met the 200 ms latency target at p95. All fell short of the 15 tracking samples/s target. The uploaded-video scheduler currently requests up to 10 samples per video second. The portrait viewport used the same desktop browser and hardware. Results for physical phones, live cameras and remote connections remain unmeasured.

An independent headless run processed 100 frames of the handheld clip in 12.68 seconds after warm-up, sampling input timestamps at 10 Hz. Twelve one-second resource samples showed peak process CPU usage of 292.8% relative to one core and peak process RSS of 1,849 MiB. GPU utilization peaked at 28% and allocated VRAM at 4,362 MiB. GPU readings cover the whole NVIDIA device, including other processes. See the [resource samples](resource-performance.json).

## Handheld registration

We recorded these clips on our own gym wall at a different venue from The Way Up. We labelled the same visible landmarks in the opening frame and three later frames of each moving-camera clip, for 23 correspondences at 360 × 640. We checked marker crops visually before scoring. The primary homography was fit from SIFT features. Separate reference conditions used the opening frame alone, the opening frame with an aligned photo as fallback, and the same photo as the preferred reference. The 42.6% contact F1 applies to the annotated The Way Up clips.

| Recording | Opening median / max | Photo fallback median / max | Photo preferred median / max |
| --- | ---: | ---: | ---: |
| Moving camera 1, nine correspondences | 1.55 / 9.49 px | 1.55 / 9.49 px | 3.87 / 8.13 px |
| Moving camera 2, 14 correspondences | 0.29 / 1.20 px | 0.29 / 1.20 px | 0.65 / 4.59 px |

The opening frame registered at every sampled timestamp, so fallback never switched to the photo. The second recording had almost no apparent camera motion at the sampled timestamps. Subpixel results are below the precision of manual annotation and should be read as roughly one pixel or less. This sparse check measures primary-plane point error. Full hold identity switches and limb contacts require separate labels. See the [landmark labels](handheld-anchor-labels.json) and [per-frame measurements](handheld-registration.json).

~~~powershell
python -m computer_vision.evaluate_registration
~~~

## Regression coverage and remaining evaluation

The Python suite passed 32 tests, the Node route suite passed two tests, and the production frontend built successfully. Regression cases cover known wall transforms, rejection of weak matches, occluded contacts, and route completion. Remaining validation needs a physical phone, independently labelled handheld contacts and hold IDs, and a timed multi-view recovery test under real occlusion.

```powershell
python -m unittest discover
node --test computer_vision/route.test.cjs
npm --prefix frontend run build
```

## Original contact pilot (before tracker changes)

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

Use the original commit to reproduce the historical pilot. Repeat with `--size 800` and a separate output directory to compare calibration resolutions. Use the same clip and frame alignment throughout.
