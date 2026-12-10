# JJ’s CruxVision web application and hosting guide

Start with sections 1–4. They work with the existing React application and Naem’s inference server. Sections 5–9 are a deployment and persistence plan. Implement and test those features before advertising accounts, saved climbs or public access.

## 1. Get a working screen without downloading the datasets

Install Git and Node.js 22.17 or newer with npm. Accept the GitHub collaborator invitation if it is still pending. Ask Naem for the branch containing this guide. From PowerShell, clone once and work on a branch.

```powershell
git clone https://github.com/Naem-Haq/CruxVision.git
cd CruxVision
git switch -c jj/web-ui
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173. Keep that terminal running. Vite reloads your changes automatically. If you already cloned the repo, save your work, switch to main, pull the shared changes with `git pull --ff-only`, then branch. Check `git status` before committing. Push your branch and open a PR with desktop and phone screenshots, reproduction steps and any remaining failures.

The UI loads by itself. Inference and sample buttons need FastAPI. The dev proxy forwards HTTP and WebSocket requests under /api to 127.0.0.1 on port 8000. Use the exact numeric loopback URL above. No training data, CUDA or model files are needed on JJ’s machine with a remote backend.

### Connect to Naem’s GPU

1. Naem runs `.\start-web.ps1` from the repository root on the GPU laptop. Keep it awake. Check http://127.0.0.1:8000/api/health there.
2. Arrange an authorised SSH account and private network path to that machine or the Linux host in section 5. Exchange a **public** SSH key and verify the host fingerprint. Use an existing private VPN or trusted LAN. The SSH service and account require separate setup by the machine owner.
3. On JJ’s machine, substitute the actual SSH login below. Leave this second terminal open.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:8000 jj@GPU_HOST
```

4. Visit http://127.0.0.1:5173/api/health. Expect JSON with ready true. This checks for the hold checkpoint. Analyse a short consented clip to verify both models and the socket. Frames travel to the GPU host.
5. Without SSH access, work on layout with local media and pair with Naem for integration. Alternatively use `.\setup-web.ps1 -Cpu` on a machine with Python 3.12 and enough space, copy the two checkpoints listed below and start FastAPI locally. CPU inference can be slow.

## 2. Build the interface around a climbing attempt

Edit `frontend/src/main.tsx` and `frontend/src/style.css`. Keep working behaviour while extracting components one at a time. Suggested boundaries follow.

| Screen or component | Behaviour to preserve or implement |
| --- | --- |
| Source picker | Photo, clip, camera and available samples. Explain unsupported codecs and camera permission failures. Stop the old camera and revoke object URLs when switching. |
| Wall editor | Detect holds, inspect colours, add missed holds, undo edits, choose start and finish, save route. Keep one-frame calibration as default. The optional main photo plus two detail photos is planned work. |
| Analysis | Display analysed time / duration, percentage, approximate time remaining, stop and early review. Keep analysis timestamps increasing when the user scrubs. |
| Player | Native playback, seek, touch controls and a passive SVG layer. Preserve the video aspect ratio and crop projected polygons at the frame edge. Keep skeleton positions in camera pixels. |
| Review | Show selected colour, uncertain contacts, possible off-route events, elapsed time, unique holds, placements and per-limb usage. Explain how to override the route and rerun. |
| History, planned | List the signed-in user’s attempts, open a replay, retry failed saves and delete an attempt with its files. |

Keep the player prominent at desktop widths. Stack controls below the player on phones. Test portrait at 360 and 390 CSS pixels, landscape and a laptop viewport. Use labelled controls, keyboard focus, touch targets around 44 pixels, text alongside colour and readable errors. Use a single status announcement for meaningful changes. Rapid per-frame announcements overwhelm screen readers.

Use this notice in calibration and review. “CruxVision estimates contact from visible movement. People, volumes and wall geometry can hide holds. Extra photos can help identify the route. Contact that stays hidden throughout a recording cannot be verified.”

A skeleton can belong to the wrong person. Provide a clear retry path when identity is lost. Keep uncertain events out of confirmed completion and violation decisions. Treat this as an acceptance requirement to verify.

## 3. Connect the existing API

Read `webapp/main.py` for the server contract and the TypeScript types at the top of `main.tsx`. Keep URLs relative so the same build works behind HTTPS.

| Operation | Contract |
| --- | --- |
| Health | GET /api/health returns a ready flag. |
| Sample | GET /api/sample/photo or /api/sample/video. Missing optional files return 404. |
| Calibration | POST /api/wall with raw JPEG bytes. Save wall_id, width, height and holds. Each hold has an integer ID, polygon, colour and confidence. |
| Tracking | Open /api/track using ws on HTTP or wss on HTTPS. Send the initial JSON below and wait for ready. |
| Frame | Send one binary packet containing an eight-byte little-endian float64 timestamp in seconds followed by JPEG bytes. Await the response before sending the next packet. |
| Result | Store seconds, projection, joints, contacts, detection, climb, added holds and timing. Apply newly discovered IDs once. Use first_seen to hide future discoveries during replay. |
| Failure | Show the server error. A new session needs a new socket. Recalibrate if the map expired or the server restarted. |

```json
{"wall_id":"REPLACE_WITH_RETURNED_ID","automatic":true,"route":null}
```

For manual selection send automatic false and a route object containing the same wall_id plus hold_ids, start_ids, finish_ids and manual. Endpoints must be selected and disjoint. Manual rectangles use four ordered corners in calibration pixels. Keep capture dimensions constant. The current client limits the longest side to 1600 pixels. JPEG payloads must fit 8 MiB. Keep processing at 10 samples per video second and replay against the original media clock. Interpolated joints are display-only.

A null projection means wall registration failed. Hide affected outlines and suspend contact estimates. A missing joint means the pose model lacks enough evidence. Preserve gaps. The server caches at most 24 wall maps in memory. Running multiple independent workers can send tracking to the wrong cache. Use one worker until maps and session routing are shared.

## 4. Local acceptance before deployment

```powershell
npm.cmd --prefix frontend run build
node --test computer_vision/route.test.cjs
```

On the GPU host also run `.\.venv\Scripts\python.exe -m unittest discover -s computer_vision -t .`. FastAPI serves the production bundle from frontend/dist. Restart after the first build and after Python changes. Refresh the browser after rebuilding.

Test a photo, a clip, early scrubbing, stopping, replacing media and live capture. Use the four private Own Clips recordings on Naem’s machine. Check both moving-camera climbs at the bottom, middle, top and descent. Check the grey climb around 105 seconds for a foreground person. Save anonymised counts and timestamps for the report. Keep raw footage and credentials outside Git.

## 5. Deploy one HTTPS origin

A practical first deployment uses one Linux VM with a persistent disk, Python 3.12, Git, Node and Caddy. Choose a GPU host if live inference speed matters. Confirm budget before provisioning. A CPU host is suitable for testing with a slower queue. The earlier architecture proposal also describes split hosting. One origin fits the current Host and Origin checks and avoids cross-origin WebSocket changes.

1. Provision the host, create an unprivileged crux service account and give it ownership of /srv/cruxvision. Use a read-only deploy key for a private repo. Restrict SSH to administrators. Keep port 8000 on loopback.
2. Install Python 3.12 with venv support, Node and npm, Caddy, libgl1 and libglib2.0-0 or the distribution equivalent. For NVIDIA install a compatible host driver and verify nvidia-smi.
3. As the service user, clone the chosen release into /srv/cruxvision. From that directory run the following. Choose the appropriate PyTorch wheel using the [official installer](https://pytorch.org/get-started/locally/). The example uses CPU.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-web.txt
.venv/bin/python -m pip check
npm --prefix frontend ci
npm --prefix frontend run build
mkdir -p runs/holds/weights
```

4. Transfer `runs/holds/weights/best.pt` and `yolo11s-pose.pt` privately from the working machine to those same relative paths. Compare SHA-256 hashes. The repository ignores model files. Only load trusted checkpoints. Supply consented demo media at the sample paths in webapp/main.py or disable the sample buttons. Check model and media redistribution terms before publication.
5. Save this example as /etc/systemd/system/cruxvision.service. Replace climb.example.org everywhere with your actual hostname. Use the service account’s writable home for model caches.

```ini
[Unit]
Description=CruxVision
After=network-online.target

[Service]
User=crux
WorkingDirectory=/srv/cruxvision
Environment=CRUX_HOSTS=127.0.0.1,climb.example.org
EnvironmentFile=-/etc/cruxvision.env
ExecStart=/srv/cruxvision/.venv/bin/python -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000 --workers 1 --ws-max-size 8388616
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

6. Run `sudo systemctl daemon-reload`, `sudo systemctl enable --now cruxvision` and `curl http://127.0.0.1:8000/api/health`. Inspect failures with `sudo journalctl -u cruxvision -n 100`. Verify the selected Python sees CUDA on a GPU host.
7. For private testing use SSH forwarding. Before opening public access, protect the entire origin including WebSocket upgrades with an access gateway or authenticated reverse proxy. The current app has no user authentication or inference quota. Add per-user limits before a wider launch. The Host allowlist only checks routing.
8. Point DNS to the server. Allow ports 80 and 443 for HTTPS. With access protection in place, configure the following Caddy site. Caddy forwards the original host and handles WebSocket upgrades. Keep any upstream gateway configured to preserve Host and Origin. [Reverse proxy reference](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy)

```caddyfile
climb.example.org {
    reverse_proxy 127.0.0.1:8000
}
```

9. Validate with `sudo caddy validate --config /etc/caddy/Caddyfile` and reload Caddy. Test HTTPS on a phone, grant camera permission and verify an authenticated socket upgrades with HTTP 101. Check that unauthenticated requests are denied, including direct access to the origin. A static-only host can serve the React bundle but needs a separate persistent inference service and an explicit cross-origin design.
10. Record the deployed Git SHA and checkpoint hashes. Back up the database and storage before schema changes. Roll back by redeploying the previous known-good commit, rebuilding its frontend and restarting the service. Existing sockets disconnect on restart. Tell users to recalibrate.

## 6. Add accounts and saved attempts with Supabase

This section is an implementation recipe. Current analysis runs in memory. Start with saved summaries. Add private replay files only when needed.

1. Create a development Supabase project in a suitable region. Record the project URL and publishable key. Enable email authentication and configure exact local and production callback URLs. Use separate production credentials. Create two test accounts for isolation checks.
2. Create the ignored file `frontend/.env.local`. Set VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY there and in the build environment. Every VITE variable is visible to users. Keep database passwords and privileged keys in a server secret store. Rebuild after changing browser variables.
3. Run `npm.cmd --prefix frontend install @supabase/supabase-js`. Commit both package files. Create one client in frontend/src/lib/supabase.ts. Add sign-in, sign-out, session restoration and an authentication state subscription with cleanup. Keep local analysis usable when cloud settings are absent.
4. Save the SQL below as a versioned migration. Apply it in the development SQL editor or the team’s migration pipeline. Verify public is exposed to the Data API and test the grants. [Data API access](https://supabase.com/docs/guides/api/securing-your-api) and [row security](https://supabase.com/docs/guides/database/postgres/row-level-security)

```sql
begin;
create table public.attempts (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  created_at timestamptz not null default now(),
  title text not null check (char_length(title) between 1 and 120),
  route_colour text,
  duration_seconds double precision check (duration_seconds >= 0),
  completed boolean not null default false,
  summary jsonb not null default '{}'::jsonb,
  schema_version integer not null default 1
);
create index attempts_owner_time on public.attempts(owner_id, created_at desc);
alter table public.attempts enable row level security;
revoke all on public.attempts from public, anon, authenticated;
grant select, insert, update, delete on public.attempts to authenticated;

create policy own_read on public.attempts for select to authenticated
  using ((select auth.uid()) = owner_id);
create policy own_insert on public.attempts for insert to authenticated
  with check ((select auth.uid()) = owner_id);
create policy own_edit on public.attempts for update to authenticated
  using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);
create policy own_delete on public.attempts for delete to authenticated
  using ((select auth.uid()) = owner_id);
commit;
```

5. Offer **Save attempt** after analysis. Generate an ID once with crypto.randomUUID and reuse it on retry. Map totals.climb.duration directly, preserving null. Set completed from totals.climb.completed !== null. Save the chosen colour, route IDs, calibration dimensions, model version, timestamped contact estimates and uncertainty flags when available. Mark client-written summaries as user records. Only a trusted backend should certify results.
6. Query attempts ordered by created_at descending with pagination. Show explicit empty, loading and retry states. Clear cached account data on sign-out. Verify a refresh restores history.

## 7. Private replay storage

Create a private bucket called climb-media. Set size and MIME limits for the accepted formats. Obtain consent before uploading identifiable footage. Default to saving the summary alone. Use keys of the form USER_UUID/ATTEMPT_UUID/video.mp4 and USER_UUID/ATTEMPT_UUID/timeline.json. Match the extension and MIME to the real file. Store object paths and request short-lived signed URLs only when viewing. [Storage access policies](https://supabase.com/docs/guides/storage/security/access-control)

```sql
create policy media_read on storage.objects for select to authenticated
using (bucket_id = 'climb-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy media_insert on storage.objects for insert to authenticated
with check (bucket_id = 'climb-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
create policy media_delete on storage.objects for delete to authenticated
using (bucket_id = 'climb-media' and (storage.foldername(name))[1] = (select auth.uid())::text);
```

Use new object names for revisions. Check for broader existing policies. Save the summary first, upload files, then update the row with the successful paths in summary. On failure allow retry and clean up orphan uploads. Delete objects through the Storage API before deleting the row or user. Agree a retention period and test expiry. Store the full base map, discovered polygons and their first appearance alongside per-frame results. The server’s temporary wall_id alone cannot restore replay after a restart.

## 8. Protect inference and plan for growth

For a private demo, protect every route at the gateway. For application accounts, validate the access token on FastAPI requests, including signature, expiry, issuer and intended audience. Obtain the user ID from verified claims. Bind each calibration to that user and reject another user’s wall_id. A browser WebSocket cannot set a custom Authorization header. Issue a short-lived single-use ticket through an authenticated POST and validate it at socket setup before creating an Attempt. Avoid long-lived tokens in URLs or logs. Add request size, connection, duration and per-user rate limits. Check permissions again when restoring saved data.

If the GPU host must process uploads while users leave the page, implement a durable jobs table later. Record owner, status, progress, timestamps and failure reason. Claim queued rows atomically, lease jobs, renew leases, cap retries and write results idempotently. Keep live camera tracking on the socket. Browser-driven clip processing currently requires the page to remain open.

## 9. Release checklist and troubleshooting

- Verify both accounts can save, reload and delete their own records. Try another user’s UUID, file path and owner reassignment. Verify each attempt fails and anonymous access is denied. Test through ordinary user sessions because privileged SQL editor sessions can bypass policies.
- Test cancellation, network loss, expired calibration, missing model files, a rejected camera permission and a video with an unsupported codec. Keep a working local demo available.
- For HTTP 502 check the service and proxy target. For a socket rejection check the browser Origin, forwarded Host, CRUX_HOSTS and the gateway. For a blank page rebuild frontend/dist and restart. For missing history check the signed-in user, grants and row policies.
- Record phone model, browser, clip, expected outcome and observed result on Trello. Include a short screen recording with permission. Share the deployed URL, release SHA, operator instructions and known issues with Naem. Transfer secrets through a password manager.
