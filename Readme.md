# Real-Time Hand Tracking + Air Drawing

A webcam-based hand tracking app built with **MediaPipe** and **OpenCV**. Detects up
to two hands in real time, draws landmarks, labels each hand as Left/Right, counts
raised fingers, shows a live FPS counter — and turns your index finger into a pen
so you can draw in mid-air.

## Setup

Run from the project directory on Windows with a webcam (DirectShow).

```powershell
python -m pip install -r requirements.txt
python hand_tracking.py
```

MediaPipe runs by default. Optional DWPose support uses `rtmlib` and
`onnxruntime-gpu` and downloads weights on first use. OpenPose requires a
separate installation and Python 3.7 worker. Check `OPENPOSE_ROOT` and
`OPENPOSE_PYTHON` in `hand_tracking.py` before selecting it.

## Controls

| Key | Action |
|---|---|
| `1` / `2` / `3` | Select MediaPipe / OpenPose / DWPose |
| `h` | Toggle status panel and keyboard hints |
| `l` | Toggle hand landmarks |
| `z` | Undo the last canvas action |
| `s` | Save the current view in `screenshots/` |
| `c` | Clear the canvas |
| `q` | Quit |

## Gestures

| Extended fingers | Action |
|---|---|
| Thumb alone | Erase |
| Index alone | Draw |
| Middle alone | Cycle color |
| Ring alone | Increase brush size |
| Pinky alone | Decrease brush size |
| Index and middle only (V), swipe left | Undo the last canvas action |
| All five | Clear the canvas after five consecutive frames |

Drawing and erasing start on the second consecutive frame. Hold a color or
size gesture for four frames, then release it before repeating. The HUD
shows the thumb-to-index distance in pixels when both tips are visible.

For **undo**, hold up two fingers until the HUD shows `<- Undo`, then move
the whole hand left across about a fifth of the mirrored view in half a
second. Lower the fingers before repeating. The last 20 canvas actions
are kept in memory, including erasing and clearing. Overlapping strokes
from two hands count as one action.

## How it works

All trackers map 21 joints to the same landmark order. MediaPipe supplies
image coordinates plus estimated depth scaled by frame width. DWPose and
OpenPose supply 2D pixels and per-point confidence. The shared classifier
in `hand_pose.py` checks joint angles and thumb reach relative to the palm.
It does not rely on fingers pointing toward the top of the screen.

Incomplete landmark sets can produce an unknown finger state (shown as
`?`), which blocks single-finger actions and clearing. Edge-on views and
occlusion can still confuse the underlying model, especially in 2D.

The app matches wrists across adjacent frames and smooths each drawing
trajectory separately. Changing tools starts a fresh stroke. Press `h` and
`l` to see the drawing without the status panel or hand skeleton.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Tech stack
- [MediaPipe](https://github.com/google/mediapipe) — hand landmark detection
- [OpenCV](https://opencv.org/) — video capture and rendering
- Python 3

## License
MIT
