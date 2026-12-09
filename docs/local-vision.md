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
