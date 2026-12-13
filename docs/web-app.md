# Run CruxVision in a browser

The PC runs the models. The browser decodes photos and videos and sends individual frames to FastAPI. Use the existing Python environment, the trained checkpoint in runs/holds/weights/best.pt and the YOLO11s Pose weights. See [model setup](local-vision.md).

## First-time setup

Install Python 3.12 and Node.js 22.17 or later with npm. From PowerShell run `./setup-web.ps1` for the NVIDIA laptop or `./setup-web.ps1 -Cpu` on a fresh CPU-only machine. This creates the environment, installs FastAPI and the vision dependencies, builds React with TypeScript and checks the backend import. Copy the trained best.pt into runs/holds/weights on a second machine. The training datasets are optional for inference. A phone can use the laptop server directly.

## Start on the PC

Run these commands from the repository root in PowerShell. Install dependencies and build once, then use the last command whenever you restart the server.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-web.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000 --ws-max-size 8388616
```

After setup, run `./start-web.ps1` for the desktop server. Open [CruxVision](http://127.0.0.1:8000). Use one server worker because calibration maps live in memory. Rebuild after frontend edits. Stop the server with Ctrl+C.

## Linux

`./setup-web.sh` (add `--cpu` without an NVIDIA GPU) and `./start-web.sh` mirror the PowerShell scripts. `./start-web.sh --address gym-pc.local --port 8443 --cert cert.pem --key key.pem` serves HTTPS. Behind an HTTPS tunnel or reverse proxy, add the public hostname with `--hosts crux.example.com` so FastAPI trusts its Host header.

## Develop the frontend

Run `npm --prefix frontend run dev` and open http://127.0.0.1:5173. Vite reloads edits instantly and forwards `/api`, including the tracking WebSocket, to FastAPI on port 8000. That backend can run locally or on the GPU PC through an SSH tunnel such as `ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 user@GPU_HOST`. Set `CRUX_API=http://host:port` to use another address. Check http://127.0.0.1:5173/api/health before testing. Run `npm --prefix frontend run build` before serving the client through FastAPI.

## Connect a phone

Use a trusted private Wi-Fi network. The app has no login. Anyone who can reach the server can run inference. Find the PC's Wi-Fi IPv4 address with ipconfig. Replace the example address below with that address and run a second server on port 8001.

```powershell
$ip = "192.168.1.25"
./start-web.ps1 -Address $ip -Port 8001
```

Open http://192.168.1.25:8001 on the phone using the actual address. The PC must stay awake and allow the phone's connection. Photo and video selection work over local HTTP. Live camera capture on a phone requires HTTPS with a certificate trusted by that phone. For HTTPS, use `./start-web.ps1 -Address gym-pc.local -Port 8443 -Certificate cert.pem -Key key.pem` with a resolvable hostname matching your certificate. [Browser camera requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia#privacy_and_security)

## Analyse an attempt

Video plays at its original speed during tracking. The tracker samples the current playhead position as soon as the previous result returns, up to ten samples per second of footage. When inference takes longer, the next request uses the current frame. The overlay holds a recent result briefly and clears if tracking is stale. Seeking during analysis starts a new tracking segment and resets attempt statistics. The processing rate reports samples completed per second of elapsed time.

1. Choose media, a sample or the live camera. For a clip, scrub to a clear wall frame. Select **Detect holds**.
2. Choose a colour first. Tap holds to correct membership, mark starts and finishes, or add a missed hold by tapping opposite corners. Pinch to zoom on small targets. **Save route** downloads the selection as JSON.
3. Select **Analyse clip** or **Track live**. Handheld tracking runs automatically. Pan slowly and keep enough of the original wall visible. The app matches wall features against the calibration frame and projects the same hold outlines into each frame. It hides outlines and suspends contact estimates when the match is unreliable, then retries automatically. Missing contacts can split placements. In automatic mode the app periodically scans newly visible areas and adds holds to the current attempt while the original wall still aligns. Manual selection uses the original map. Large viewpoint changes, protruding volumes, repetitive walls and motion blur can cause errors because the projection assumes one wall plane. Check the overlays during replay.
4. Replay the clip to inspect skeletons and estimated contacts. Attempt review shows server processing time and capture-to-result latency (JPEG encoding, upload, inference and reply), with the median and 95th percentile over the last 50 frames. **Download timings (CSV)** exports per-frame values for benchmarking. The browser samples ten frames per second. Review possible off-route events manually, especially during occlusion. The published evaluation used the full-frame-rate Python pipeline.

Use a browser-supported format such as H.264 MP4. Sample buttons depend on the local ClimbInst validation image 650.jpg and the extracted The Way Up clip datasets/sample/p3/orange.mp4. Closing the page clears the browser attempt.

## Automatic route colour

Video and camera analysis start with **Detect route from hand contacts** enabled. Keep the start of the attempt in view. A raised hand contact must persist for 0.65 seconds after contact filtering. The first identifiable placement suggests a colour. Two matching colours among the next three distinct hand holds confirm it. Both hands sharing one hold count once. Feet, unknown colours and manually drawn rectangles do not vote.

Mixed evidence keeps the route pending. Three consecutive distinct hand holds of one colour can resolve the conflict. A strict majority with at least four distinct holds and a lead of two can also resolve mixed evidence. After confirmation the colour stays fixed and possible off-route contacts are flagged from that point onward. Earlier contacts remain unflagged. Unknown and manual holds are excluded from automatic compliance checks.

For adjacent routes sharing a colour, edit the wall map and select the intended holds manually. Editing switches to manual mode. Stop and rerun analysis to apply a correction.

Development replay of six existing The Way Up contact logs confirmed the expected colour on five and left one unresolved. These clips informed tuning and cover two routes. Confirmation can occur late in a climb.


## Completion and timing

Use one attempt per clip. Mark the finish before analysis. Editing switches to manual selection. Re-enable automatic colour detection after marking endpoints if desired.

Timing begins at the first estimated hand contact on any marked start, or the first hand contact anywhere when starts are unset. Both hands must stay on designated finish holds continuously for one second. They may share a hold. Missing contact or a sampling gap over 0.35 seconds resets the confirmation timer. Completion freezes the climb statistics and records the confirmation timestamp. Possible off-route contacts are reported separately.

For an unfinished attempt, elapsed time ends at the last observed limb contact. Long gaps between attempts will inflate this estimate. Each new limb placement counts once, including re-grips. Shared hold time counts once across limbs. The CLI writes these measurements under climb in summary.json. The browser displays the same measurements in Attempt review. All results depend on estimated contacts and wall alignment.

## Accounts and saved attempts (optional)

Without Supabase settings the app runs local analysis only and hides account controls. To enable them, copy `frontend/.env.example` to `frontend/.env.local`, set the project URL and publishable key, and rebuild. Every `VITE_` value is visible to users, so never put a secret or service key there.

For local development, `supabase start` runs the stack in Docker and applies `supabase/migrations`. `supabase status` prints the API URL and anon key. Signed-in users can save an attempt summary after analysis and list or delete their own saved attempts. A retried save reuses the same ID, so it cannot create a duplicate. Row-level security restricts every row and every file in the private `climb-media` bucket to its owner. Summaries are written by the browser, so treat them as user records, not certified results. They store the route, calibration size, climb statistics and the sampled contact timeline, including unknown limb states. The server does not report a model version yet.

Check isolation with two fresh users and a signed-out client:

```sh
eval "$(supabase status -o env | sed 's/^/export /')"
SUPABASE_URL=$API_URL SUPABASE_ANON_KEY=$ANON_KEY npm --prefix frontend test
```

The test skips when these variables are unset. For a hosted project, apply the same migration, enable email sign-in and add the exact local and production callback URLs.

## Deploy one HTTPS origin

`deploy/cruxvision.service` and `deploy/Caddyfile` are templates for a Linux host that serves the built client and API from one origin, as the Host and WebSocket Origin checks require. Replace climb.example.org, keep one worker and keep port 8000 on loopback. The app has no login on inference, so protect the whole origin, including WebSocket upgrades, with an access gateway before sharing the address.

### Optional wall photos for video and camera tracking

Choose the clip or camera first. Select **Add wall photos** and choose one to three photos together, then select **Detect holds**. For uploaded clips, CruxVision samples up to 24 frames across the recording and picks a frame with strong feature support for each photo. It shows the matched timestamp when a sampled frame is used. You can use any filenames. A match also needs a reliable path back to the existing wall map so hold IDs stay consistent. The app reports any skipped views and keeps the accepted ones.

The original frame defines hold IDs. Accepted photos can contribute additional outlines and serve as alternative tracking references when the current view stops matching. Photograph a volume or cave face from a position close to the recording angle and include surrounding wall texture. Large differences in depth or viewpoint can still misplace an outline. Inspect the replay before interpreting contacts.

### Review hidden holds and possible contacts

Holds retain their IDs when occluded or outside the frame. Review shows dashed outlines for occluded or uncertain holds when a projection is available. The attempt summary counts possible and unobservable limb observations separately from scored placements. **Download contact evidence (JSON)** exports timestamped hold visibility, scored contacts and possible contacts. The visibility estimate uses frame boundaries, wall alignment and torso overlap.

If an automatic match fails, select **Pick a frame and retry**, scrub to a clear view of that wall section, and select **Retry unmatched photos**. This keeps the original wall map, the photos already aligned and your route selection.
