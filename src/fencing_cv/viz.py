"""Drawing helpers shared by the demo renderer and the QC sheets."""
import cv2
import numpy as np

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
LEFT_COL = (80, 80, 255)    # BGR red-ish (FRA side light is red)
RIGHT_COL = (90, 220, 90)   # green (HUN side light is green)
COLS = [LEFT_COL, RIGHT_COL]


def draw_skeleton(img, pts, col, thick=3):
    for a, b in SKELETON:
        pa, pb = pts[a], pts[b]
        if np.isnan(pa).any() or np.isnan(pb).any():
            continue
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), col, thick, cv2.LINE_AA)
    for j in range(5, 17):
        p = pts[j]
        if not np.isnan(p).any():
            cv2.circle(img, (int(p[0]), int(p[1])), thick + 1, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (int(p[0]), int(p[1])), thick + 1, col, 1, cv2.LINE_AA)
