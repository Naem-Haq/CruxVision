## Run hold detection and route recognition locally

Use Python 3.12 from the repository root. On this laptop the environment is in `.venv`. For a fresh NVIDIA setup, create it with `py -3.12 -m venv .venv` and install the dependencies below.

```powershell
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest computer_vision.test_vision
```

Place [ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst) under `datasets/ClimbInst`. Preparation copies images and converts LabelMe polygons to YOLO segmentation labels under `datasets/holds`. Run preparation again if you move the repository. The original splits contain 1,169 training, 290 validation and 50 test images. Reserve test for final evaluation.

```powershell
.\.venv\Scripts\python -m computer_vision.prepare
.\.venv\Scripts\python -m computer_vision.train
.\.venv\Scripts\python -m computer_vision.wall "path/to/wall.jpg"
Start-Process .\runs\wall\wall.html
```

Training fine-tunes YOLO11s-seg at 800 pixels for up to 25 epochs. Check `runs/holds/results.csv` for validation box and mask metrics. Resume interrupted training with `--resume runs/holds/weights/last.pt`. Subsequent runs get numbered folders. Pass the corresponding `--weights runs/holds2/weights/best.pt` to the wall command when needed.

Use a clear frame showing the whole route and nearby holds. Select a colour in the offline map to highlight matching outlines. Hover for the detection confidence. The companion `wall.json` contains image dimensions, pixel polygons, image-local IDs and candidate route groups. Use `--output runs/another-wall` to keep multiple maps or adjust `--conf` (default 0.30) to change the detection threshold.

ClimbInst combines holds and volumes. Colour comes from HSV voting inside each predicted polygon, with a smaller interior region to reduce wall contamination. Confidence applies to detection only. Check ambiguous colours, volumes and adjacent same-colour routes manually. IDs apply to one frame. Reanalyse if handheld framing changes. Colour accuracy needs independently labelled walls.


Tap any detected hold to toggle its inclusion. **Save route** downloads the selected IDs to pair with that wall.json. Changing the colour resets manual selections.

## Track a recorded climb or camera

Record one climber. Begin with a clear view of all relevant holds, including nearby off-route holds. Keep hands, feet and the whole route visible. Handheld is fine if framing stays aligned. Avoid zooming or following the climber with the camera. Keep the original video and use a separate output directory per attempt to preserve earlier results. Both commands guard existing outputs. Pass `--overwrite` only when intentionally replacing a run.

From the repository in PowerShell, replace the clip path below.

```powershell
$py = ".\.venv\Scripts\python.exe"
$clip = "C:\Videos\climb.mp4"
& $py -m computer_vision.track $clip --calibrate-only --output runs/wall1
Start-Process .\runs\wall1\wall.html
```

If the opening frame is obstructed, add `--reference-frame 75` to the calibration command to use frame 75 (counting from zero). Choose a frame with the same framing as the climb. Analysis still begins at frame zero.

Choose the colour first. In Route mode tap holds to correct membership. Switch to Start (cyan) or Finish (pink) and tap one or more holds. Tap again to remove a designation. Endpoints automatically join the route. For a missed hold, choose **Add missed hold** and tap opposite corners of a tight rectangle. It joins the route automatically. Toggle it off to keep it available for off-route detection. Manually added rectangles are approximate masks. **Undo** reverses edits, including changing the colour. **Save route** exports the selection and manual geometry. **Open route** restores the file in the same map. Regenerate old HTML maps to access these controls. Use the actual downloaded filename below. The tracker checks that the saved IDs belong to the same map.

```powershell
& $py -m computer_vision.track $clip --wall runs/wall1/wall.json --route "$HOME\Downloads\route.json" --output runs/attempt1
& $py -m computer_vision.track 0 --output runs/live1
```

Camera index 0 opens a local OpenCV window. For live route checks, run the same two-stage calibration workflow with 0 in place of the clip and keep the camera aligned between runs. Without a route, the tracker estimates contacts across all holds and leaves compliance unset. Press P to suspend contacts if outlines drift. Realign before resuming or stop and recalibrate. Q or Escape exits. Use --headless for unattended video processing.

YOLO11s Pose weights download on first use if absent. The tracker follows the largest initial person by centre proximity and can switch people after an occlusion. It crops around the previous body box, searches the full frame again if needed, and converts landmarks back to wall coordinates. Contacts use smoothed wrists and points below the ankles, with distance thresholds scaled to the torso. Slow movement and sustained proximity establish contact. Release uses a wider distance and delay. Missing landmarks become unknown. Apparent contact and off-route flags need human review. Reaching a finish hold alone does not establish completion.

Each run writes pose.jsonl (visible COCO joint indices and pixel positions), events.jsonl (timestamped limb state changes, endpoint and off-route flags) and summary.json. The summary gives analysed duration, estimated hold IDs, possible off-route IDs and the first estimated hand contact with each endpoint type. These times are relative to the recording. A missing time means no such event was detected. The run saves the route in used-route.json, or null when no route was supplied. Recorded inputs also produce a silent overlay.mp4. Camera mode displays the overlay without recording raw footage. The browser handles route editing. Tracking currently runs locally in Python.

Run `python -m unittest discover` and `node --test computer_vision/route.test.cjs` for regression checks. See [evaluation results and limitations](evaluation.md).
