# Fencing CV: tracking an Olympic épée final from broadcast footage

Pose tracking and real-world metrics — lunges, speed, and distance in metres — from Olympic fencing broadcast footage.

[![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-111F2C)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Tech stack:** Python 3, Ultralytics YOLO11-pose, ByteTrack, OpenCV, NumPy, and FFmpeg.

This project takes regular TV footage of a fencing bout and produces:

- **pose tracking** for both fencers (17 keypoints each, every frame) with stable IDs
- **real-world metrics in metres**: distance between front feet, hip and front-foot speed, lunges, and advance/retreat phases
- **a vertical demo video** (1080×1920, 39.3 s): footage with skeletons and LUNGE flashes, live stat cards, an animated top-down piste, and a rolling distance chart

![demo](outputs/demo.gif)

![screenshot](outputs/screenshot.png)

## Run it

`./run.sh` produces the files that are not stored in this repository: `data/` (the downloaded window and `data/clip.mp4`), `outputs/demo_vertical.mp4`, and `outputs/tracks_raw.npz`. The GIF, screenshot, chart, CSVs, JSON, and QC images committed here are the results of that run.

```bash
./run.sh                # tokyo: creates venv/, installs CPU torch + requirements, then runs everything
./run.sh --bout tokyo   # same bout, named explicitly
./run.sh --skip-track   # reuse the saved pose tracks and redo only analytics + video
```

A full run takes about 5 minutes on an 8-core CPU, with no GPU. That's about 100 s to download, about 2 min for pose tracking, and about 1 min to render.

`tokyo` is the only bout configured today, and it is the bout these results come from. The lunge thresholds, the 0.35 m/s advance/retreat cut, and the 220 px identity jump live in `src/fencing_cv/config.py` and are shared. The URL, segments, names, frame width, piste color, and calibration frame live on the bout in `src/fencing_cv/bouts.py`. `tokyo` writes `data/` and `outputs/`. Another bout id writes `data/<id>/` and `outputs/<id>/`, so it does not overwrite this run. Add one by putting a `Bout` in that file, leave the thresholds alone, and re-run `./run.sh --bout tokyo` to confirm `outputs/summary.json` still matches the committed file before trusting the new bout.

## Footage

- **Source:** "Fencing Mens Epée Individual Gold Medal | Tokyo Replays", Olympic Games official YouTube channel: https://www.youtube.com/watch?v=j8BWUpctZX4
- **Bout:** Tokyo 2020 men's épée individual final, Romain Cannone (FRA, left) vs Gergely Siklósi (HUN, right)
- **Used:** three wide side-on camera segments from about 9:18–9:30, 9:55–10:11 and 10:29–10:41 of the video. That's 39.3 s and 982 frames at 25 fps, and each segment ends with a touch. Close-ups and replays between them are skipped.
- All footage rights belong to the IOC / Olympic Broadcasting Services. It's used here for a non-commercial technical demo.

## How it works

| Stage | File | What happens |
|---|---|---|
| 1. Fetch | `src/fencing_cv/fetch.py` | `yt-dlp` downloads a 720p window, and `ffmpeg` cuts and joins the wide-camera segments into `data/clip.mp4`. |
| 2. Pose + tracking | `track.py` | **YOLO11m-pose** (Ultralytics) finds 17 COCO keypoints per person, and **ByteTrack** gives each person a track ID across frames. |
| 3. Fencer selection | `analyze.py` | Two rules keep the referee and officials out. **On the piste:** a detection is kept only if its lowest ankle is inside the pink piste band (with a small margin); people standing in front of the strip are lower in the image and get dropped. **Continuity:** each side (LEFT/RIGHT) keeps the candidate closest to its previous hip position, after subtracting the camera pan, and a candidate more than 220 px away can't take that side. At the start of each segment the left-most candidate is LEFT and the right-most is RIGHT, and a side with no acceptable candidate stays empty for that frame. Short gaps (≤6 frames) are interpolated and the keypoints are smoothed. |
| 4. Scale | `analyze.py` | The on-guard lines on an FIE piste are **4 m apart**. In a reference frame they sit 854 px apart, so 213.5 px = 1 m. That gives the fencers' torso length (shoulders → hips) as **0.52 m**, and the torso then works as a scale bar in every frame, so camera zoom is handled. |
| 5. Camera motion | `camera.py` | The broadcast camera pans to follow the action. Each frame finds the pink piste band and the white marking lines, measures how far they moved (falling back to optical flow on the floor), and snaps to the known line positions (centre line, which is dashed, plus ±2, ±5 and ±7 m). The result is each fencer's position in metres from the centre line. Line snaps corrected the estimate in 97% of frames. |
| 6. Events | `analyze.py` | **Lunge** = within 0.32 s the ankle-to-ankle stance widens by ≥0.30 m to ≥1.28 m (en garde is about 0.9–1.1 m), the front foot moves forward at ≥2 m/s, and the hips drive forward at ≥1.8 m/s. **Advance/retreat** = forward hip speed above +0.35 m/s or below −0.35 m/s. |
| 7. Video + report | `render.py`, `report.py` | The demo video, analytics chart, GIF and QC sheets. |

## Results (39.3 s, 3 touches)

| | Cannone (FRA, left) | Siklósi (HUN, right) |
|---|---|---|
| Lunges detected | 4 | 4 |
| Avg peak front-foot speed in a lunge | 3.50 m/s | 2.98 m/s |
| Avg peak hip speed in a lunge | 2.06 m/s | 2.04 m/s |
| Fastest front foot | 4.43 m/s | 3.38 m/s |
| Time advancing or lunging | 45.9 % | 38.7 % |
| Time retreating | 34.0 % | 36.9 % |
| Time holding | 20.2 % | 24.4 % |

- **Distance between front feet:** average 2.47 m, median 2.47 m, maximum 3.73 m.
- **Closest:** 0.87 m, at t = 10.7 s, just as touch 1 lands after Siklósi's lunge.
- **Tracking:** both fencers are detected in all 982 frames, with 0 identity swaps between them. ByteTrack gave the left fencer a new ID once, at the first camera cut (t≈11.6 s), and the LEFT/RIGHT assignment absorbs it. Detections whose feet aren't on the piste band (referee / officials in front of the strip) are rejected before assignment: 747 rejected, all non-fencers. 910 of 982 frames have both fencers fully measured; the rest are frames where a fencer is cut off by the frame edge.

![analytics](outputs/analytics.png)

## Outputs

`./run.sh` writes every file below. `outputs/demo_vertical.mp4`, `outputs/tracks_raw.npz`, and `data/` are generated when you run the pipeline and are not in the repo. The remaining files are committed.

| File | Contents |
|---|---|
| `outputs/demo_vertical.mp4` | 1080×1920 demo, 39.3 s |
| `outputs/frames.csv` | Per-frame data: positions (m), distance, speeds, stance width, state, lunge flag, track IDs, camera offset |
| `outputs/lunges.csv` | One row per lunge: time, peak foot/hip speed, stance width, starting distance |
| `outputs/summary.json` | The summary stats above |
| `outputs/analytics.png` | Position, distance and speed over time |
| `outputs/tracks_raw.npz` | Raw YOLO/ByteTrack output, every person |
| `qc/qc_lunges.png`, `qc/qc_overlay_sheet.png` | Visual checks: every detected lunge, and 20 frames across the clip |

## QC

I checked frames across the whole clip (`qc/`), sampling every 8–12 frames, plus every 4th frame from 0:37 to the end and the frames around both camera cuts, every lunge, and the stat cards. The skeletons and tags stay on the two fencers, and no tag or skeleton lands on the referee. Each segment is trimmed so it ends while both fencers are fully in frame: the tail where Cannone walked out after touch 1, the dissolve at the end of touch 2, and the tail where Siklósi walked out after touch 3 were removed (15 frames total). #1 and #2 never swap. All 8 detected lunges are real lunges, and every one of them shows a LUNGE! label over the lunging fencer, fully inside the video panel.

## Limitations

- **Metres are approximate.** Scale comes from one torso-length calibration against the on-guard lines (0.52 m), so a fencer leaning or turning changes the scale. Expect roughly ±10–15 % on distances and speeds.
- **Camera compensation is 1-D.** It handles pan along the piste and zoom through the torso scale, but not perspective. Positions are measured at the hips and ankles projected straight down.
- **Lunge rules were tuned on this clip.** The thresholds are hand-set and checked by eye here. They aren't trained or validated on other bouts, weapons or camera angles.
- **Three camera segments, not one continuous shot.** Replays and close-ups between touches were cut out, so velocity and the trails reset at each cut.
- **Blades aren't tracked.** The model sees bodies, not the épée, so there's no blade-contact or touch detection. The touches come from the broadcast.
- **720p YouTube source.** Motion blur in fast lunges sometimes makes wrist and ankle keypoints wobble. Light smoothing hides most of it.
