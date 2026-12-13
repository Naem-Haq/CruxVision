# CruxVision architecture

CruxVision runs as a React and TypeScript client served alongside a FastAPI API. The browser handles media playback, route editing and review. The PC runs inference and keeps calibration maps in process. The [repository guide](repository-guide.md) links each stage of the IEEE report to code.

## Application layout

![The browser communicates with FastAPI on the inference PC over HTTP and a WebSocket. The server calls the Python vision modules and returns data used by the browser overlays. The browser can optionally save summaries to Supabase.](diagrams/application.svg)

- [`frontend/src/main.tsx`](../frontend/src/main.tsx) reads media, requests calibration and samples the current playback position or camera. It draws SVG hold outlines and a skeleton over the media.
- [`webapp/main.py`](../webapp/main.py) owns the calibration cache and creates one `Attempt` per tracking connection. Use a single server worker so calibration and tracking share the cache.
- [`computer_vision/`](../computer_vision/) implements segmentation, registration, pose, contact and attempt logic. The offline tracker reuses the vision modules and provides a fixed-view workflow for contact scoring.
- [`frontend/src/cloud.tsx`](../frontend/src/cloud.tsx) handles optional sign-in and saved attempt summaries. The [Supabase migration](../supabase/migrations/20261210000000_attempts.sql) defines owner-scoped database and storage policies. The browser sends inference requests directly to FastAPI. The public demo used a temporary HTTPS tunnel to the inference PC.

## Vision pipeline

![Calibration produces a reference wall map. Pose and image registration align each sample to that map. Valid geometry feeds visibility checks and contact estimation. Failed alignment suppresses hold contact scoring. Confirmed contacts feed attempt state and possible contacts remain available in replay.](diagrams/vision-pipeline.svg)

### Calibrate and assign hold IDs

The browser chooses a reference image or a sharp frame near the start of the clip. FastAPI calls `wall.detect` to segment holds and `wall.classify` to vote on colour from pixels inside the polygons. Each hold receives an ID in the reference wall map. The route editor selects hold membership and optional start and finish IDs.

For video calibration, the client can send up to 24 sampled frames to help align up to three additional photos. `search_references` scores the available matches and `merge_reference` brings newly observed holds into the original coordinate system. The user can retry unmatched photos against a chosen video frame.

### Align the wall and track the climber

`Attempt.frame` processes the pose and extracts wall features for each sample. `Pose.read` uses YOLO11s Pose, prefers a crop around the tracked climber and can recover from a wider view. `registration.register` matches SIFT features and fits a RANSAC homography. Poor support produces no transform. If the current reference fails, `match_view` tries other accepted references. When enough matches support a second wall face, `surface_ids` selects which hold polygons use that second transform.

Hold polygons live in reference-wall pixels. Pose joints arrive in current-frame pixels. For contact, the tracker maps joints back through the primary inverse homography. It adjusts any secondary-plane polygons into the same working coordinates. For drawing, the browser projects each polygon forward with the corresponding transform and uses the returned joints in frame pixels.

### Estimate contact and update the attempt

`contact.estimate` uses wrists for hands and estimates shoe points below the ankles. `Limb.update` smooths movement and applies distance, speed and persistence checks. `hold_visibility` uses the projected mask bounds and the visible torso to estimate whether a hold is visible, occluded, uncertain or outside the frame. `visible_contacts` keeps incomplete evidence in `possible_contacts`. Only confirmed contacts count for route voting, placements or finish detection.

`RouteDetector.update` votes using distinct, sustained hand placements when automatic recognition is enabled. `Climb.update` counts placements, tracks duration and checks whether both hands have stayed on the designated finish holds for one second. The browser's `nextHold` selects a nearby route hold using image-space reach and an optional path to the finish.

## Browser and API contract

| Call | Inputs and outputs |
| --- | --- |
| `GET /api/health` | Reports whether the trained segmentation checkpoint is present |
| `GET /api/sample/{kind}` | Serves the local sample photo or video when present |
| `POST /api/wall` | An image body produces a wall map. A `parent` ID adds an aligned view to an existing calibration |
| `POST /api/wall/search` | A parent wall ID, photo count and length-prefixed images produce an updated wall map and match indices |
| WebSocket `/api/track` | A configuration opens an attempt. Timestamped frames return pose joints, projections, contacts, visibility and attempt statistics |

For tracking, the client sends a JSON message with `wall_id`, route selection and the automatic-route flag, then waits for the server's ready response. Each subsequent binary message contains an eight-byte little-endian float64 timestamp in seconds followed by JPEG bytes. The browser waits for each response before sampling the next frame. Uploaded footage is sampled up to ten times per video second. Seeking opens a new connection and starts a fresh attempt. Replay retrieves the tracking result for the playhead, and the skeleton can interpolate between nearby observations.

[Run it locally](web-app.md) · [Reproduce the measurements](evaluation.md) · [Match the IEEE report to the code](repository-guide.md#trace-the-report-to-code)
