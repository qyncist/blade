"""Measure the broadcast camera's motion and locate the piste markings.

The broadcast camera pans and zooms to follow the fencers, so raw pixel motion is
not real motion. For every frame this module returns:
  * dx: how far the background moved on screen since the previous frame (pixels),
    from matching the white piste marking lines, falling back to the median
    Lucas-Kanade optical flow of strip/floor features when no line can be matched;
  * the marking lines crossing the middle of the piste band, each flagged as
    dashed (the centre line is dashed on an FIE piste) or solid.
analyze.py fuses these with the known piste layout to place fencers in metres.
The band color comes from the active bout (Tokyo's strip is pink).
"""
import cv2
import numpy as np

from . import config as C


def strip_band(hsv, color=None):
    if color is None:
        color = C.PISTE_COLOR
    mask = color.mask(hsv)
    rows = np.where(mask.mean(1) > 0.3)[0]
    if len(rows) < 10:
        return None
    return int(rows.min()), int(rows.max())


def find_lines(img, feet):
    """Marking lines in the piste band. Returns (list of (x, dashed_fraction), band).
    `feet` is a list of ankle (x, y) positions to ignore (white fencing shoes)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    band = strip_band(hsv)
    if band is None:
        return [], None
    y0, y1 = band
    ym = (y0 + y1) // 2
    white_full = (hsv[..., 1] < 45) & (hsv[..., 2] > 110)
    sub = white_full[ym - 12:ym + 13]
    white = sub.mean(0) > 0.25
    for fx, fy in feet:  # ignore fencer shoes standing on the strip
        if y0 - 40 < fy < y1 + 40:
            white[max(0, int(fx) - 45):int(fx) + 45] = False
    xs = np.where(white)[0]
    if len(xs) == 0:
        return [], band
    groups = np.split(xs, np.where(np.diff(xs) > 3)[0] + 1)
    tall = white_full[y0 + 5:y1 - 5]
    lines = []
    for g in groups:
        if 2 <= len(g) <= 25:
            x = int(g.mean())
            frac = tall[:, max(0, x - 8):x + 9].any(1).mean()
            lines.append((float(g.mean()), float(frac)))
    return lines, band


def lk_dx(pg, g, band, boxes):
    m = np.zeros(pg.shape, np.uint8)
    y0, y1 = band if band else (330, 545)
    m[max(0, y0 - 80):min(pg.shape[0], y1 + 40), :] = 255
    for x1, by1, x2, by2 in boxes:
        m[max(0, int(by1) - 20):int(by2) + 20, max(0, int(x1) - 20):int(x2) + 20] = 0
    pts = cv2.goodFeaturesToTrack(pg, 300, 0.005, 6, mask=m)
    if pts is None or len(pts) < 5:
        return 0.0
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(pg, g, pts, None, winSize=(31, 31), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 5:
        return 0.0
    return float(np.median((nxt - pts).reshape(-1, 2)[ok, 0]))


def measure(video, boxes_per_frame, feet_per_frame, frame_seg):
    """Return dx (n,), lines (list per frame), bands (list per frame)."""
    cap = cv2.VideoCapture(str(video))
    n = len(frame_seg)
    dx = np.zeros(n)
    all_lines, bands = [], []
    prev = None
    checked = False
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            all_lines.append([]); bands.append(None)
            continue
        if not checked:
            checked = True
            if img.shape[1] != C.FRAME_WIDTH:
                cap.release()
                raise RuntimeError(
                    f"{video} is {img.shape[1]}px wide, but bout {C.BOUT_ID!r} "
                    f"is calibrated for {C.FRAME_WIDTH}px frames"
                )
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lines, band = find_lines(img, feet_per_frame.get(f, []))
        all_lines.append(lines); bands.append(band)
        if prev is not None and frame_seg[f] == frame_seg[f - 1]:
            pg, plines, pboxes = prev
            d = lk_dx(pg, g, band, pboxes)
            if lines and plines:
                px = np.array([p[0] for p in plines])
                shifts = []
                for x, _ in lines:
                    j = np.argmin(np.abs(px - (x - d)))
                    if abs(px[j] - (x - d)) < 20:
                        shifts.append(x - px[j])
                if shifts:
                    d = float(np.median(shifts))
            dx[f] = d
        prev = (g, lines, boxes_per_frame.get(f, []))
    cap.release()
    return dx, all_lines, bands
