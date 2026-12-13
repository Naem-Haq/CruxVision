# CruxVision

CruxVision analyses indoor climbing footage in a desktop or mobile browser. It detects and colours holds, maps them across changes in camera view, tracks one climber and estimates hand and foot contacts. Those estimates drive route recognition, attempt statistics and replay. Video playback runs at its native rate while the inference PC processes sampled frames.

![CruxVision application overview. The browser sends wall images and sampled frames to FastAPI on the inference PC, which uses the Python vision modules. Supabase is optional.](docs/diagrams/application.svg)

[Repository guide](docs/repository-guide.md) · [Architecture and flowcharts](docs/architecture.md) · [IEEE report](docs/CruxVision-report.pdf) · [Evaluation and results](docs/evaluation.md)

## Run locally

Install Python 3.12 and Node.js 22.17 or later. Run these commands from the repository root in PowerShell.

```powershell
.\setup-web.ps1
.\start-web.ps1
```

Use `.\setup-web.ps1 -Cpu` on a CPU-only machine. Setup installs dependencies and builds the React client. Start serves the built app and API at [127.0.0.1:8000](http://127.0.0.1:8000). On Linux, use `bash setup-web.sh` (with `--cpu` if needed) and `bash start-web.sh`.

For hold inference, place a trained segmentation checkpoint at `runs/holds/weights/best.pt`. If you need to train it, follow [model setup and training](docs/local-vision.md#run-hold-detection-and-route-recognition-locally). YOLO11s Pose uses `yolo11s-pose.pt`, which Ultralytics can download on first use. Key checkpoints and media are local inputs. An account is optional. See the [web app guide](docs/web-app.md) for phone access, sample files and troubleshooting.

## Read the code

| Start here | What you will find |
| --- | --- |
| [Web client](frontend/src/main.tsx) | Media input, calibration requests, route editing, frame sampling and overlay replay |
| [FastAPI server](webapp/main.py) | Wall calibration, WebSocket tracking and the per-attempt pipeline |
| [Vision package](computer_vision/) | Dataset preparation, training, segmentation, registration, pose and contact estimates |
| [Next-hold suggestion](frontend/src/recommendation.ts) | Image-space reach and paths towards the marked finish |
| [Evaluation guide](docs/evaluation.md) | Commands, test inputs, raw results and limitations |

## Verify or reproduce

With the Python environment active, run these checks from the repository root. They use local fixtures and do not require downloaded footage or model weights.

```powershell
python -m unittest discover
node --test computer_vision/route.test.cjs
npm --prefix frontend run build
```

[ClimbInst](https://huggingface.co/datasets/ClimbVision/ClimbInst) supplies hold and volume masks for segmentation training and evaluation. [The Way Up](https://zenodo.org/records/15196867) supplies the annotated sport-climbing contacts for the contact benchmark. Team-recorded footage from another gym tests handheld alignment and integration. The [repository guide](docs/repository-guide.md#reproduce-the-report) links the data, commands and results for each experiment.
