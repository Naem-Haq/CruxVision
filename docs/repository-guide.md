# Repository guide

The [IEEE report](CruxVision-report.pdf) describes the same pipeline implemented by the browser and the FastAPI server. Use the [architecture diagrams](architecture.md) for the data flow, then follow the source links below.

## Find your starting point

| I want to… | Go to |
| --- | --- |
| Run the browser app | [Setup and launch](web-app.md) |
| Train the hold model or run the offline tracker | [Python model and CLI guide](local-vision.md) |
| Inspect the benchmarks or reproduce a table | [Evaluation protocol and results](evaluation.md) |
| Check the team’s handheld tests | [Own Clips results](own-clips-results.md) and [labelled alignment results](handheld-registration.json) |
| Understand optional accounts and hosting | [Cloud client](../frontend/src/cloud.tsx), [database migration](../supabase/migrations/20261210000000_attempts.sql) and [deployment examples](../deploy/) |

## Trace the report to code

| Report section | Read in this order | What passes to the next stage |
| --- | --- | --- |
| III-A. Wall map and camera motion | [Client calibration](../frontend/src/main.tsx) `calibrate` → [server calibration](../webapp/main.py) `calibrate`, `search_references`, `merge_reference` → [hold detection](../computer_vision/wall.py) `detect`, `classify` | `wall_id`, image dimensions and hold IDs with coloured polygons in reference pixels |
| III-A. Wall map and camera motion | [Tracking frame](../webapp/main.py) `Attempt.frame`, `match_view` → [registration](../computer_vision/registration.py) `register`, `surface_ids`, `wall_joints` | Primary transform, optional second transform and its hold IDs, pose mapped into the contact coordinate system |
| III-B. Climber, contacts and attempt state | [Pose and proximity](../computer_vision/contact.py) `Pose.read`, `estimate`, `Limb.update` → [visibility filter](../webapp/main.py) `hold_visibility`, `visible_contacts` | A state and hold ID per limb, plus possible contacts with visibility or dwell reasons |
| III-B. Climber, contacts and attempt state | [Automatic route recognition](../computer_vision/auto_route.py) `RouteDetector.update` → [attempt statistics](../computer_vision/climb.py) `Climb.update`, `summary` | Confirmed route colour, placements, duration, holds used, off-route IDs and finish status |
| III-C. Next-hold suggestion | [UI selection and visibility](../frontend/src/main.tsx) → [graph search](../frontend/src/recommendation.ts) `nextHold` | One reachable candidate on the selected route, highlighted in white |
| III-D. Application and persistence | [Client tracking and replay](../frontend/src/main.tsx) `track`, `showFrame`, `Skeleton` ↔ [WebSocket](../webapp/main.py) `track` | Timestamped samples and overlay results. [Optional cloud UI](../frontend/src/cloud.tsx) saves attempt summaries |
| IV. Experiments and results | [Evaluation guide](evaluation.md) → [dataset preparation](../computer_vision/prepare.py), [training](../computer_vision/train.py), [segmentation comparison](../computer_vision/compare.py), [contact scoring](../computer_vision/score.py) | Checkpoints and JSON results behind the report tables |

The shortest path through the web pipeline is `frontend/src/main.tsx` → `webapp/main.py` → `Attempt.frame`. For the offline contact experiments, start at [`computer_vision/track.py`](../computer_vision/track.py). It writes frame-aligned pose and contact logs to score against The Way Up. For handheld integration without a browser, start at [`webapp/evaluate_clips.py`](../webapp/evaluate_clips.py), which calls the same `Attempt.frame` as the WebSocket.

## Reproduce the report

Run commands from the repository root with the Python environment active. Use the [setup scripts](web-app.md#first-time-setup) to install the backend and client dependencies. The frontend locks its npm dependencies in [`frontend/package-lock.json`](../frontend/package-lock.json). The vision packages are listed in [`requirements.txt`](../requirements.txt).

| Experiment | Inputs and command | Saved results |
| --- | --- | --- |
| Hold segmentation | Put [ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst) under `datasets/ClimbInst`. Run `python -m computer_vision.prepare` and `python -m computer_vision.train`, or supply the trained checkpoint. Run `python -m computer_vision.compare` for validation or `python -m computer_vision.compare --split test --mask-iou` for held-out results. | [Validation](validation.json), [held-out AP](held-out-segmentation.json), [mask overlap](mask-overlap.json) |
| Exact limb-and-hold contact | Put [The Way Up](https://zenodo.org/records/15196867) archive at `datasets/TheWayUp/dataset.zip`. Use the [clip extraction and scoring example](evaluation.md#original-contact-pilot-before-tracker-changes), then follow the [paired comparison and filter ablation](evaluation.md#revised-contact-tracking). | [Paired scores](contact-comparison.json), [temporal filtering and occlusion subsets](contact-filtering.json) |
| Hold colour and lighting | Put the [Kaggle archive](https://www.kaggle.com/datasets/tomasslama/indoor-climbing-gym-hold-segmentation) at `datasets/Kaggle-Hold-and-Route/dataset.zip`. Run `python -m computer_vision.evaluate_colours` using the [committed colour labels](colour-evaluation-labels.csv). | [Accuracy and confusion counts](colour-evaluation.json) |
| Handheld registration | With the team's source recordings and wall photo in `datasets/Own Clips`, run `python -m computer_vision.evaluate_registration` using the [landmark labels](handheld-anchor-labels.json). | [Per-frame alignment error](handheld-registration.json) |
| Browser playback and inference | Play the clip while analysing, export the timings CSV and use the same video-time window and setup described in [browser throughput and resource use](evaluation.md#browser-throughput-and-resource-use). | [Browser timings](browser-performance.json), [resource observations](resource-performance.json) |

The trained hold checkpoint, pose weights, raw recordings and generated run logs are local assets. The training command uses the recorded configuration and a fixed seed. Hardware and library differences can still change numerical results and timings. The project clips include private footage, so a fresh clone can inspect the committed handheld measurements but needs the original files to rerun that exact experiment.

## Check changes

```powershell
python -m unittest discover
node --test computer_vision/route.test.cjs
npm --prefix frontend run build
```

The Python tests cover registration, colour and outline heuristics, route voting, contact evidence and attempt state. The Node tests cover the offline route editor. The frontend build type-checks and bundles the browser app.

For a quick inference check once the checkpoints are available, extract `p3/orange.mp4` from The Way Up into `datasets/sample/`, preserving the `p3` directory. Run this command against that clip.

```powershell
python -m computer_vision.track datasets/sample/p3/orange.mp4 --headless --limit 24 --output runs/guide-smoke
```

Look in `runs/guide-smoke/` for `wall.json`, `wall.html`, `pose.jsonl`, `events.jsonl`, `overlay.mp4` and `summary.json`. This short run checks model loading and output generation. Use the full clips and ground-truth annotations to measure contact accuracy.
