# CruxVision system architecture

This is the proposed design. The local computer_vision package implements dataset conversion, segmentation training and image-based colour grouping, plus local pose tracking and experimental limb contact estimates. See the README for commands. The repository layout, interfaces, deployment, and performance targets below describe planned work.

## Architecture and delivery order

CruxVision is a responsive React, TypeScript and Vite application backed by a Python FastAPI service. A standalone computer vision package handles wall calibration, pose estimation, contact detection and analytics. The API and a future background worker call the same package, which can run and be benchmarked without application or cloud dependencies.

| Phase | Deliverable |
| --- | --- |
| 1. Computer vision | From a view that shows all holds in the analysis area, produce a wall map, track one climber and emit hand and foot contact events. |
| 2. Local integration | Demonstrate image analysis, recorded-video analysis and live tracking with FastAPI, WebSockets and browser overlays. |
| 3. Evaluation and submission | Target the integrated MVP for December 11. Use December 12–13 for benchmarks, fixes, diagrams and the IEEE report. |
| 4. Hosted deployment | Add Supabase Auth, PostgreSQL, private Storage and Realtime, deploy the frontend to Vercel, and expose the laptop API over HTTPS/WSS through Cloudflare Tunnel. |
| 5. Optional analysis | Explore NetworkX route recommendations, attempt comparison, biomechanics and difficulty estimation. |

```mermaid
flowchart LR
    Browser["Browser: React, TypeScript, Vite"]
    API["Laptop: FastAPI"]
    CV["Standalone CV engine: YOLO, pose model, OpenCV"]
    Worker["Laptop: background video worker"]
    Cloud["Supabase: Auth, Postgres, Storage, Realtime"]

    Browser -->|"Local HTTP and WebSocket"| API
    API --> CV
    Browser -.->|"Hosted HTTPS/WSS through Cloudflare Tunnel"| API
    Browser -.->|"Hosted uploads, job submission and status"| Cloud
    API -.->|"Hosted metadata and session summaries"| Cloud
    Worker -.->|"Claim jobs and exchange private media and results"| Cloud
    Worker -.-> CV
```

In the hosted design, the frontend, uploads, queue and completed results remain available while the laptop is offline. New jobs wait for the worker. Live inference and interactive wall analysis require the GPU host to be reachable.

## Computer vision pipeline

- **Calibrate the wall once.** Segment a reference image with YOLO, classify hold colours from pixels inside each mask using OpenCV HSV, and assign stable IDs within the wall map. Store the reference dimensions, masks, centroids, colours and model version. Group holds by colour and let the user select a route and its start and finish holds.
- **Track one climber per session.** Decode prerecorded footage with FFmpeg or accept timestamped frames from the camera client. Run MediaPipe Pose or YOLO Pose on each processed frame. Filter landmarks by confidence and visibility, then apply temporal smoothing. Keep pose landmarks and hold masks in a shared reference coordinate system.
- **Estimate contact over time.** Combine distance to the hold mask, limb velocity and persistence. Use separate acquire and release thresholds or time windows to reduce flicker. Treat low-confidence or occluded limbs as unknown. Emit timestamped events only when contact state changes.
- **Track the attempt.** Use contacts to update the selected route’s progression, flag off-route hold usage and derive duration, unique holds used and completion status. Send structured overlays and events so the browser can draw them on Canvas.

The MVP supports one climber and handheld filming. Start with a clear view of every hold in the analysis area, including nearby off-route holds, and try to keep the climber’s hands and feet in frame. If panning, zooming or a shift in viewpoint causes the hold overlay to drift, pause contact estimation and recalibrate from a fresh wall view. Automatic camera motion compensation remains optional.

## Workflows and interfaces

These are proposed interfaces for the local demo. Version the contract and keep the CV results independent of transport. Pydantic schemas define API payloads and TypeScript types describe the corresponding frontend data.

| Workflow | Proposed interface | Result |
| --- | --- | --- |
| Health | `GET /api/v1/health` | Server and model readiness for the frontend. |
| Wall image | `POST /api/v1/walls/analyse` | Calibrated wall map with hold IDs, masks, positions and colours. |
| Route selection | `POST /api/v1/routes` | Selected wall, route colour, hold membership and start/finish IDs. |
| Recorded video | `POST /api/v1/jobs`, `GET /api/v1/jobs/{id}` | Analysis progress and a reference to the finished session. |
| Live camera | `/ws/v1/live/{session_id}` | Timestamped frames in, landmarks, contact changes and metrics out. |
| Session results | `GET /api/v1/sessions/{id}`, `GET /api/v1/sessions/{id}/metrics` | Attempt details and a summary for replay or reporting. |

Use a bounded live frame buffer and drop stale frames when processing falls behind. Record the original frame timestamp and frame ID in each response so the client can align overlays and measure latency. Return useful feedback for invalid media, unavailable models, denied camera permissions and disconnected sessions.

The frontend starts with three workspaces: **Analyse Wall**, **Analyse Video**, and **Live Tracking**. Canvas draws hold masks, pose and current contacts over the source media. Show route selection, attempt statistics, FPS and latency in the relevant workspace. Dashboard, history, session replay and settings can follow the core workflow.

## Hosted persistence and worker

| Data | Proposed location |
| --- | --- |
| User profiles, wall metadata, hold IDs and masks, route membership | `profiles`, `walls`, `holds`, `routes`, `route_holds` |
| Attempts, timestamped contact events, aggregate metrics | `climbing_sessions`, `contact_events`, `session_metrics` |
| Job inputs, state, progress, retry count and processing lease | `analysis_jobs` |
| Reference images, uploaded footage, detailed analysis, previews | Private object storage. Compress frame-level tracking results and store a reference with the session. |

Restrict browser access to users’ own records and files using ownership-based row-level security and private Storage policies. Keep privileged credentials on the server or worker. Verify authentication and session ownership for hosted API and WebSocket access.

Users can upload media and submit jobs through the hosted path while the laptop is offline. The Python worker claims jobs atomically from PostgreSQL, renews a lease during inference, and persists progress and results. A job moves from queued to processing, then completed, failed or cancelled. Expired leases allow bounded retries. Completion checks the current lease and uses a stable result reference so a retried job cannot publish duplicate results. Start with one GPU workload at a time and admit background work around live sessions. Realtime can deliver progress updates to the browser.

## Planned repository layout

```text
CruxVision/
├── frontend/          React pages, feature modules, API client and overlay rendering
├── backend/           FastAPI endpoints, schemas, WebSocket service and worker
├── computer_vision/   Preprocessing, hold detection, pose, contact, routes and analytics
├── training/          Dataset preparation, training configuration and evaluation
├── benchmarks/        Dataset splits, benchmark runners and experiment results
├── datasets/          Local input data
├── models/            Local or downloaded model weights
├── supabase/          Hosted schema migrations and policies
├── scripts/           Local setup and model download scripts
└── docs/              Architecture, diagrams and experiment notes
```

Keep the CV core independent of FastAPI, Supabase and React. Keep datasets, credentials and large model weights out of Git. Version model identifiers, dependency lockfiles, preprocessing settings and experiment configurations.

## Evaluation and demo acceptance

- Compare the pre-trained baseline and fine-tuned model on an independent test set. Split by recording, wall or climber where possible to avoid leakage from adjacent frames.
- Report hold detection precision, recall and mAP, segmentation IoU, colour classification accuracy and per-limb contact precision, recall and F1. Compare contact results with and without temporal filtering.
- Test occlusion, changing light, different viewing angles, handheld drift and fast movements. Check that recalibration restores alignment after a shift in viewpoint. Record hardware, input resolution, model versions and confidence thresholds with each run.
- Measure sustained processed FPS and end-to-end live latency through the displayed overlay. The proposed targets are at least **15 FPS** and under **200 ms** end-to-end latency.
- Demonstrate a wall image producing a selectable route, a prerecorded attempt returning a contact timeline and basic metrics, and a live attempt rendering overlays and flagging an off-route hold.
