"""One broadcast bout: footage, names, frame size, piste color, calibration.

Lunge thresholds, the advance/retreat speed, and the identity jump limit stay in
config.py. They are the method. A new bout is another Bout in BOUTS, with those
thresholds left untouched.

`tokyo` is the bout this repository's committed results come from. It reads and
writes `data/` and `outputs/`. Any other id uses `data/<id>/` and `outputs/<id>/`.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PisteColor:
    """HSV gate for the piste surface. OpenCV hue is 0–179.

    A range matches with strict inequalities, low < H < high. When low > high the
    range wraps around 0, which is the Tokyo pink gate: H > 150 or H < 8.
    Saturation and value use the same strict `>` as that gate.
    """
    hue_ranges: tuple[tuple[float, float], ...]
    sat_min: float = 40
    val_min: float = 80

    def mask(self, hsv):
        import numpy as np

        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        hue_ok = np.zeros(h.shape, dtype=bool)
        for low, high in self.hue_ranges:
            if low < high:
                hue_ok |= (h > low) & (h < high)
            else:
                hue_ok |= (h > low) | (h < high)
        return hue_ok & (s > self.sat_min) & (v > self.val_min)


@dataclass(frozen=True)
class Bout:
    id: str
    source_url: str
    source_title: str
    source_channel: str
    label: str
    window: tuple[float, float]
    segments: tuple[tuple[float, float], ...]
    left_name: str
    right_name: str
    left_flag: str
    right_flag: str
    frame_width: int
    piste_color: PisteColor
    calib_frame: int
    calib_lines_px: tuple[float, float]
    calib_lines_m: float = 4.0
    video_kicker: str = "TRACKING AN OLYMPIC FINAL"
    video_subtitle: str = ""
    video_footer: str = ""
    # Top-down piste fill in the demo. Tokyo's strip is drawn pink.
    diagram_rgb: tuple[int, int, int] = (120, 52, 74)
    diagram_end_rgb: tuple[int, int, int] = (90, 40, 58)

    @property
    def frame_mid_x(self) -> float:
        return self.frame_width / 2.0

    @property
    def edge_x(self) -> int:
        """Right edge of the 'fencer is cut off' test. The left edge is x < 4."""
        return self.frame_width - 4


# Tokyo pink wraps the hue wheel. Kept as one wrapped range so the mask is
# (H > 150) | (H < 8), then S > 40 and V > 80.
TOKYO_PINK = PisteColor(hue_ranges=((150, 8),))

TOKYO = Bout(
    id="tokyo",
    source_url="https://www.youtube.com/watch?v=j8BWUpctZX4",
    source_title="Fencing Mens Epée Individual Gold Medal | Tokyo Replays",
    source_channel="Olympic Games (official YouTube channel)",
    label="Tokyo 2020 men's épée individual final: Romain Cannone (FRA) vs Gergely Siklósi (HUN)",
    # Download window (seconds into the YouTube video). yt-dlp cuts on a keyframe,
    # so the window is only approximate to about a second. Each segment below ends
    # with a touch; close-ups and replays between them are skipped. Each segment is
    # trimmed so it stops while both fencers are fully in frame: after touch 1 the
    # left fencer walks out and the broadcast dissolves; touch 2 ends with a
    # dissolve; after touch 3 the right fencer walks out.
    window=(550.0, 695.0),  # 9:10 - 11:35
    segments=(
        (558.4, 569.96),    # ~9:18 - 9:30
        (595.5, 611.34),    # ~9:55 - 10:11
        (629.0, 640.88),    # ~10:29 - 10:41
    ),
    left_name="CANNONE",
    right_name="SIKLÓSI",
    left_flag="FRA",
    right_flag="HUN",
    frame_width=1280,
    piste_color=TOKYO_PINK,
    # On-guard lines are 4 m apart. In clip frame 27 they sit at these x positions
    # (found by camera.find_lines and checked by hand).
    calib_frame=27,
    calib_lines_px=(220.0, 1074.0),
    calib_lines_m=4.0,
    video_kicker="TRACKING AN OLYMPIC FINAL",
    video_subtitle="YOLO11-pose + ByteTrack on broadcast footage · Tokyo 2020 men's épée final",
    video_footer="Footage: Olympic Games (YouTube) · Tokyo 2020 men's épée individual final",
    diagram_rgb=(120, 52, 74),
    diagram_end_rgb=(90, 40, 58),
)

BOUTS = {"tokyo": TOKYO}
