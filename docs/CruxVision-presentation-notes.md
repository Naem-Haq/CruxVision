# CruxVision presentation run of show

Naem Haq and Jj Olajitan · 20 minutes including demo, followed by 10 minutes of questions

| Time | Lead | What to cover |
| --- | --- | --- |
| 0:00–2:00 | Naem | Introduce the problem. A handheld camera changes where holds appear in the image. A stable hold ID lets the app connect contacts across frames. |
| 2:00–6:00 | Naem | Walk through segmentation, HSV colours, pose, wall alignment and contact evidence. Explain that photo matching helps recover a wall view and that possible contacts are excluded from scoring. |
| 6:00–11:00 | JJ | Explain the browser and results. Compare the checkpoints on the same validation split. Explain why 42.6% exact contact F1 still requires review. Hand over to the live app at 11:00. |
| 11:00–14:00 | JJ | Open the prepared wall and select a route. Mark a start and finish. Show the next-hold highlight as an image-distance suggestion. |
| 14:00–18:00 | Naem | Run the moving-camera clip, show the skeleton and hold outlines, and scrub to an occluded moment. Show possible contact and the attempt summary. |
| 18:00–20:00 | Both | Recap what worked, the evidence limits, and the next validation step. Preserve remaining time for demo setup or recovery. |
| 20:00–30:00 | Both | Questions. Use the backup slides as needed. |

## Demo setup

Start the local app from the repository with start-web.ps1. Open http://127.0.0.1:8000 and check Detect holds before entering the room. Keep one known-good wall photo and a short moving-camera MP4 ready on the laptop, plus a prepared browser tab with an already analysed attempt. Use the built-in sample wall and clip if your media fails. Keep a local screen recording of the flow ready if camera access or inference fails. The demo can run without sign-in.

If a fresh analysis fails or takes over 30 seconds to show a useful result, switch to the prepared attempt and explain the same flow from replay. Show private recordings only where you have consent.

## Likely questions

- **Can it run at 60 fps?** The browser can play 60 fps source footage at its native rate. Pose and wall inference return fewer observations. In one playhead-following test the tracker returned 7.1 samples/s.
- **How accurate is it?** Mask mAP50–95 rose from 26.0% to 57.7% on 290 ClimbInst validation images. Exact limb-and-hold F1 rose from 23.0% to 42.6% in a paired comparison on 6,225 frames from four participants. These metrics have different denominators and capture different tasks.
- **What happens when a hold is hidden?** Hold IDs persist. The app can mark contact as possible or unobservable and excludes it from route votes, off-route flags and finish confirmation. Torso overlap and alignment provide approximate evidence.
- **How does the next-hold hint work?** It builds possible moves among nearby selected holds. With a visible finish it prefers a path towards that finish. Image distance approximates reach and omits grip orientation and balance.
- **What would you test next?** Annotate contacts, hold boundaries and visibility on unseen walls and report performance by wall type, camera motion and occlusion.

Sources: https://github.com/Naem-Haq/CruxVision, https://huggingface.co/datasets/ClimbVision/ClimbInst, https://zenodo.org/records/15196867
