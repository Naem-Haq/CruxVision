# Own Clips tracking checks

Run from the repository root with the local models installed.

```powershell
.\.venv\Scripts\python.exe -m webapp.evaluate_clips
```

The runner processes every MP4 in `datasets/Own Clips`. Supply quoted paths to select individual files. It writes one folder per clip under the ignored `runs/own-review` directory. Each contains a summary, timestamped JSON lines and pose previews every five seconds. Use a fresh `--output` directory when comparing versions. The runner decodes locally with OpenCV. Browser decoding, JPEG encoding and the opening frame selected by sharpness can differ.

## Development results

The four clips were used for tuning. Their filenames supply the expected route colour for review. The detector uses image pixels and contact measurements. Each recording was sampled across its full duration at ten samples per second. After adjusting colour classification for the browser, we replayed the same pose and registration measurements through calibration, hold discovery, contact estimation and colour selection.

| Recording | Expected and selected | First confirmation | Accepted wall transforms | Samples with at least five joints | Additional hold IDs |
| --- | --- | ---: | ---: | ---: | ---: |
| Kevin 5a | Green | 7.0 s | 607 / 607 | 577 / 607 | 97 |
| Moving camera 1 | Green | 17.7 s | 1,353 / 1,353 | 1,343 / 1,353 | 123 |
| Moving camera 2 | Green | 27.9 s | 1,224 / 1,224 | 1,224 / 1,224 | 0 |
| Grey 5a | Grey | 58.2 s | 1,564 / 1,575 | 1,489 / 1,575 | 2 |

Coverage counts describe when the system returned a transform or pose. They include the start, descent and end of filming. Measuring alignment error, identity switches and contact precision requires independent frame annotations. New IDs can include volumes, duplicates or false detections. Both moving recordings retained enough overlap with the original wall for registration.

At 105 seconds in Grey 5a the previous tracker followed a foreground bystander. The revised tracker followed the climber high on the wall at that timestamp. Some poses were missing around 110–112 seconds before recovery. Similar-sized people crossing, a long occlusion and a large camera jump remain difficult. Check the replay before relying on off-route flags or timing.

For a report benchmark, reserve new walls and attempts, annotate visible wrists, shoes, target identity, hold IDs and unobservable intervals, then score each metric on those labels. Include uncertain and missing intervals in coverage. Compare camera motion and static views separately.
