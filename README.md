# CruxVision – Bouldering Route Recognition & Live Climber Analysis

**Track:** Web/Mobile

CruxVision is a computer vision web application designed to identify indoor bouldering routes, track climber movement in real time, and analyse climbing performance. The project aims to turn ordinary climbing footage into an interactive analysis experience without specialised sensors or climbing equipment.

[JJ’s web UI, hosting and database guide](docs/jj-web-handover.md) · [Open the desktop and mobile setup guide](docs/web-app.md) · [Python vision tools](docs/local-vision.md) · [Validation results](docs/evaluation.md) · [Own Clips checks](docs/own-clips-results.md)

## December 13 deliverable

The core deliverable is accurate hold detection and segmentation, live pose tracking, and hand and foot interaction estimation. Advanced route recommendations and biomechanical analysis are stretch goals.

## Planned features

- **Hold detection and segmentation** — Identify individual climbing holds and their boundaries.
- **Route recognition** — Group holds by colour and highlight the selected route.
- **Live pose tracking** — Track the climber’s body landmarks and skeleton in real time.
- **Hold interaction detection** — Estimate which holds each hand and foot is using.
- **Route compliance** — Monitor progression along the selected route and flag estimated contact with off-route holds.
- **Performance analytics** — Analyse climbing duration, hold usage, movement trajectories, and route completion.
- **Interactive web application** — Support uploaded images, prerecorded videos, and live camera feeds.
- **Route recommendations (stretch goal)** — Suggest possible movement sequences using graph-based algorithms and reachability estimates.

## Technical approach

The [system architecture](docs/architecture.md) describes the planned repository layout, image/video/live workflows, API boundaries, and deployment. The implementation sequence starts with a local demo and adds hosted persistence and background jobs after the core pipeline works.

Development tasks and acceptance criteria are tracked on the [CruxVision Trello board](https://trello.com/b/UuUG1Yfs/cruxvision).

| Component | Technology |
| --- | --- |
| Hold detection and segmentation | Fine-tuned YOLO segmentation model |
| Colour classification | OpenCV and HSV colour space |
| Human pose estimation | MediaPipe Pose or YOLO Pose |
| Hold interaction detection | Spatial proximity and segmentation masks |
| Movement stabilisation | Temporal or Kalman filtering |
| Route recommendations | Graph-based algorithms and reachability estimation |
| Frontend | React and TypeScript |
| Backend | Python and FastAPI |
| Real-time communication | WebSockets |

## Data collection and training

The project will use pre-trained models, public climbing datasets such as ClimbInst and The Way Up, appropriately licensed third-party footage, and original images and videos recorded by the group.

Public datasets will support model fine-tuning and benchmarking. Independently collected footage will test how well the system generalises across routes, climbers, wall angles, and lighting conditions.

Handheld filming is fine. Choose an angle that shows every hold in the area being analysed, including nearby off-route holds, and leaves room for the climber’s hands and feet. Capture a clear view of the wall before the climb, then keep the framing as steady as possible throughout the attempt.

## Performance evaluation

- Hold detection and segmentation accuracy
- Route colour classification accuracy
- Hand and foot contact estimation accuracy
- Robustness to occlusion, lighting, and camera angles
- Movement tracking stability
- Inference latency and frames per second
- Performance gains from model fine-tuning and temporal filtering

## Original contribution

The group will build on existing computer vision models by fine-tuning them for climbing footage and developing the route identification, hold interaction, and movement tracking algorithms. The group will also evaluate the system and integrate it into an interactive web application. Route recommendation algorithms are an additional contribution if time allows.
