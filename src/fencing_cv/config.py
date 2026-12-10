"""Project configuration: footage source, clip segments and analysis thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"

SOURCE_URL = "https://www.youtube.com/watch?v=j8BWUpctZX4"
SOURCE_TITLE = "Fencing Mens Epée Individual Gold Medal | Tokyo Replays"
SOURCE_CHANNEL = "Olympic Games (official YouTube channel)"
BOUT = "Tokyo 2020 men's épée individual final: Romain Cannone (FRA) vs Gergely Siklósi (HUN)"

# Download window (seconds into the YouTube video) and the wide side-on camera
# segments we keep from it (seconds into the YouTube video, approximate to ~1 s
# because yt-dlp cuts the window on a keyframe). Each segment ends with a touch;
# close-ups and replays between them are skipped.
WINDOW = (550.0, 695.0)          # 9:10 - 11:35
# Each segment is trimmed at the end so it stops while both fencers are fully in
# frame: after touch 1 the left fencer walks out of frame and the broadcast
# dissolves; touch 2 ends with a dissolve; after touch 3 the right fencer walks
# out of frame.
SEGMENTS = [
    (558.4, 569.96),             # ~9:18 - 9:30
    (595.5, 611.34),             # ~9:55 - 10:11
    (629.0, 640.88),             # ~10:29 - 10:41
]

LEFT_NAME = "CANNONE"
RIGHT_NAME = "SIKLÓSI"
LEFT_FLAG = "FRA"
RIGHT_FLAG = "HUN"

POSE_MODEL = "yolo11m-pose.pt"
TRACKER = "bytetrack.yaml"
IMGSZ = 960
CONF = 0.25
FPS = 25.0

# --- Metric calibration ------------------------------------------------------
# On an FIE piste the two on-guard lines are 4 m apart. In clip frame 27 they sit
# at x = 220 px and x = 1074 px (found by camera.find_lines / checked by hand),
# so 213.5 px = 1 m at the fencers' depth. We compare that with the fencers' torso
# length in the same frame to get a torso length in metres, then use the torso as
# a scale bar in every other frame (this handles the camera zooming).
CALIB_FRAME = 27
CALIB_LINES_PX = (220.0, 1074.0)
CALIB_LINES_M = 4.0

# Known marking positions along the piste (m from centre). Centre line is dashed.
SOLID_LINES_M = [-7.0, -5.0, -2.0, 2.0, 5.0, 7.0]

# --- Event detection (metres, seconds) -----------------------------------------
LUNGE_SPREAD_GAIN = 0.30     # ankle-to-ankle spread grows by >= this within LUNGE_WINDOW
LUNGE_WINDOW = 0.32
LUNGE_FOOT_SPEED = 2.0       # front-foot forward speed (m/s) at some point in the lunge
LUNGE_HIP_SPEED = 1.8        # hips must also drive forward this fast (m/s)
LUNGE_MIN_SPREAD = 1.28      # ankle-to-ankle spread at the lunge peak (m); en garde is ~0.9-1.1 m
LUNGE_MIN_GAP = 0.7          # merge detections closer than this (s)
MOVE_SPEED = 0.35            # |hip speed| above this = advancing / retreating (m/s)

# Fencer selection: a candidate further than this (px, camera-pan compensated) from a
# side's last hip position cannot be assigned to that side.
MAX_JUMP_PX = 220
