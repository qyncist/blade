"""Method thresholds, plus the active bout's footage and calibration.

Shared across bouts (do not retune these to make a new bout look right):

  LUNGE_*, MOVE_SPEED, MAX_JUMP_PX, the pose model, and the FIE line positions.

Per bout (see bouts.py): source, segments, names, frame width, piste color,
calibration frame and the on-guard line pixel positions.
"""
from pathlib import Path

from .bouts import BOUTS

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

# Filled by activate(). Defaults are applied at import for the tokyo bout.
DATA: Path
OUT: Path
BOUT_ID: str
ACTIVE: object
SOURCE_URL: str
SOURCE_TITLE: str
SOURCE_CHANNEL: str
BOUT: str
WINDOW: tuple
SEGMENTS: tuple
LEFT_NAME: str
RIGHT_NAME: str
LEFT_FLAG: str
RIGHT_FLAG: str
FRAME_WIDTH: int
FRAME_MID_X: float
EDGE_X: int
PISTE_COLOR: object
CALIB_FRAME: int
CALIB_LINES_PX: tuple
CALIB_LINES_M: float
VIDEO_KICKER: str
VIDEO_SUBTITLE: str
VIDEO_FOOTER: str
DIAGRAM_RGB: tuple
DIAGRAM_END_RGB: tuple

POSE_MODEL = "yolo11m-pose.pt"
TRACKER = "bytetrack.yaml"
IMGSZ = 960
CONF = 0.25
FPS = 25.0

# Known marking positions along an FIE piste (m from centre). Centre line is dashed.
SOLID_LINES_M = [-7.0, -5.0, -2.0, 2.0, 5.0, 7.0]

# A box whose left edge is inside this many pixels, or whose right edge is past
# FRAME_WIDTH - EDGE_MARGIN, is treated as cut off by the frame.
EDGE_MARGIN = 4

# --- Event detection (metres, seconds). Shared. Leave these fixed for a new bout.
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


def activate(bout_id: str):
    """Point every per-bout setting at `bout_id`. Thresholds above stay as they are."""
    global DATA, OUT, BOUT_ID, ACTIVE
    global SOURCE_URL, SOURCE_TITLE, SOURCE_CHANNEL, BOUT
    global WINDOW, SEGMENTS, LEFT_NAME, RIGHT_NAME, LEFT_FLAG, RIGHT_FLAG
    global FRAME_WIDTH, FRAME_MID_X, EDGE_X, PISTE_COLOR
    global CALIB_FRAME, CALIB_LINES_PX, CALIB_LINES_M
    global VIDEO_KICKER, VIDEO_SUBTITLE, VIDEO_FOOTER, DIAGRAM_RGB, DIAGRAM_END_RGB

    try:
        bout = BOUTS[bout_id]
    except KeyError:
        known = ", ".join(sorted(BOUTS))
        raise SystemExit(f"unknown bout {bout_id!r}. known bouts: {known}") from None

    BOUT_ID = bout.id
    ACTIVE = bout
    # tokyo keeps the original paths so the committed outputs stay where they are.
    if bout.id == "tokyo":
        DATA = ROOT / "data"
        OUT = ROOT / "outputs"
    else:
        DATA = ROOT / "data" / bout.id
        OUT = ROOT / "outputs" / bout.id

    SOURCE_URL = bout.source_url
    SOURCE_TITLE = bout.source_title
    SOURCE_CHANNEL = bout.source_channel
    BOUT = bout.label
    WINDOW = bout.window
    SEGMENTS = bout.segments
    LEFT_NAME = bout.left_name
    RIGHT_NAME = bout.right_name
    LEFT_FLAG = bout.left_flag
    RIGHT_FLAG = bout.right_flag
    FRAME_WIDTH = bout.frame_width
    FRAME_MID_X = bout.frame_mid_x
    EDGE_X = bout.edge_x
    PISTE_COLOR = bout.piste_color
    CALIB_FRAME = bout.calib_frame
    CALIB_LINES_PX = bout.calib_lines_px
    CALIB_LINES_M = bout.calib_lines_m
    VIDEO_KICKER = bout.video_kicker
    VIDEO_SUBTITLE = bout.video_subtitle
    VIDEO_FOOTER = bout.video_footer
    DIAGRAM_RGB = bout.diagram_rgb
    DIAGRAM_END_RGB = bout.diagram_end_rgb
    return bout


activate("tokyo")
