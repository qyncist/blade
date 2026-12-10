"""Render the vertical 1080x1920 demo video.

Layout (top to bottom): title bar, broadcast footage with skeletons / IDs / LUNGE
flashes, live stat cards, an animated top-down piste, and a rolling distance chart.
"""
import json
import subprocess

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import config as C
from .viz import draw_skeleton

W, H = 1080, 1920
BG = (11, 15, 23)
PANEL = (22, 28, 40)
GRID = (45, 54, 72)
TXT = (235, 239, 245)
MUTED = (140, 150, 170)
LC = (255, 82, 82)      # RGB  left / FRA / red light
RC = (60, 220, 120)     # RGB  right / HUN / green light
ACC = (255, 196, 0)

FONT_DIR = C.ROOT / "assets" / "fonts"


def bebas(sz):
    return ImageFont.truetype(str(FONT_DIR / "BebasNeue-Regular.ttf"), sz)


def inter(sz, weight="Regular"):
    f = ImageFont.truetype(str(FONT_DIR / "Inter-Variable.ttf"), sz)
    f.set_variation_by_name(weight)
    return f


F_TITLE = bebas(78)
F_BIG = bebas(120)
F_MED = bebas(56)
F_SM = bebas(38)
F_LBL = inter(24, "SemiBold")
F_TINY = inter(20, "Medium")
F_TAG = inter(22, "Bold")

VID_Y, VID_H = 170, 608
CARD_Y = 800
PISTE_Y = 1075
CHART_Y = 1395
CHART_H = 380
PX0, PX1 = 60, 1020                      # piste drawn from -7 m to +7 m
CHART_WIN = 10.0                         # seconds visible in rolling chart


def mx(m):
    return PX0 + (m + 7.0) / 14.0 * (PX1 - PX0)


def rr(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def base_canvas():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((50, 30), "TRACKING AN OLYMPIC FINAL", font=F_TITLE, fill=TXT)
    d.text((52, 112), "YOLO11-pose + ByteTrack on broadcast footage · Tokyo 2020 men's épée final",
           font=F_TINY, fill=MUTED)
    # piste panel
    rr(d, (30, PISTE_Y - 55, W - 30, PISTE_Y + 270), 26, fill=PANEL)
    d.text((55, PISTE_Y - 42), "TOP-DOWN PISTE VIEW", font=F_LBL, fill=MUTED)
    sy0, sy1 = PISTE_Y + 70, PISTE_Y + 150
    d.rectangle((mx(-7), sy0, mx(7), sy1), fill=(120, 52, 74))
    d.rectangle((mx(-7), sy0, mx(-5), sy1), fill=(90, 40, 58))
    d.rectangle((mx(5), sy0, mx(7), sy1), fill=(90, 40, 58))
    for m in (-7, -5, -2, 2, 5, 7):
        d.line((mx(m), sy0, mx(m), sy1), fill=(235, 235, 235), width=3)
    for y in range(sy0, sy1, 14):
        d.line((mx(0), y, mx(0), y + 7), fill=(235, 235, 235), width=3)
    for m in (-7, -5, -2, 0, 2, 5, 7):
        s = f"{m:+d}" if m else "0"
        tw = d.textlength(s, font=F_TINY)
        d.text((mx(m) - tw / 2, sy1 + 12), s, font=F_TINY, fill=MUTED)
    # chart panel
    rr(d, (30, CHART_Y - 55, W - 30, CHART_Y + CHART_H + 60), 26, fill=PANEL)
    d.text((55, CHART_Y - 42), "DISTANCE BETWEEN FRONT FEET (m)", font=F_LBL, fill=MUTED)
    for v in range(0, 6):
        y = chart_y(v)
        d.line((110, y, W - 60, y), fill=GRID, width=1)
        d.text((65, y - 13), f"{v}", font=F_TINY, fill=MUTED)
    d.text((50, H - 62), "Footage: Olympic Games (YouTube) · Tokyo 2020 men's épée individual final",
           font=F_TINY, fill=(100, 110, 128))
    return im


def chart_y(v):
    return CHART_Y + CHART_H - (min(max(v, 0), 5) / 5.0) * CHART_H


def tag(d, x, y, text, col):
    tw = d.textlength(text, font=F_TAG)
    rr(d, (x - tw / 2 - 12, y - 18, x + tw / 2 + 12, y + 16), 10, fill=col)
    d.text((x - tw / 2, y - 15), text, font=F_TAG, fill=(10, 10, 14))


def main():
    df = pd.read_csv(C.OUT / "frames.csv")
    lunges = pd.read_csv(C.OUT / "lunges.csv")
    P = np.load(C.OUT / "pose_clean.npz")
    xy = P["xy"]
    seg = json.loads((C.DATA / "segments.json").read_text())
    n = len(df)
    fps = C.FPS
    base = base_canvas()
    cap = cv2.VideoCapture(str(C.DATA / "clip.mp4"))
    out_path = C.OUT / "demo_vertical.mp4"
    tmp = C.OUT / "_demo_raw.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    names = [C.LEFT_NAME, C.RIGHT_NAME]
    flags = [C.LEFT_FLAG, C.RIGHT_FLAG]
    cols = [LC, RC]
    lunge_peaks = [lunges[lunges.fencer == t].peak_frame.to_numpy() for t in ("LEFT", "RIGHT")]
    # Display window for the LUNGE! label / top-down ring: from the start of the
    # lunge (but no earlier than 8 frames before the peak) until 16 frames (0.64 s)
    # after the peak, so the label is still on screen when the chart marker and the
    # lunge counter for that lunge appear (they appear at the peak). Separate from
    # the analysis flag in frames.csv, so the time-split stats are unchanged.
    n_all = len(df)
    show_lunge = np.zeros((2, n_all), bool)
    for _, e in lunges.iterrows():
        s_ = 0 if e["fencer"] == "LEFT" else 1
        pk = int(e["peak_frame"])
        a = max(int(e["start_frame"]), pk - 8)
        b = min(n_all - 1, pk + 16)
        show_lunge[s_, a:b + 1] = True
    trail = [[], []]
    sc = W / 1280.0

    for f in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        r = df.iloc[f]
        # ---------- footage with overlays ----------
        for s in range(2):
            bgr = cols[s][::-1]
            draw_skeleton(frame, xy[s, f], bgr, 3)
        vid = cv2.resize(frame, (W, VID_H), interpolation=cv2.INTER_AREA)
        im = base.copy()
        im.paste(Image.fromarray(cv2.cvtColor(vid, cv2.COLOR_BGR2RGB)), (0, VID_Y))
        d = ImageDraw.Draw(im, "RGBA")
        segi = int(r.segment)
        chip = f"TOUCH {segi + 1} / {len(seg)}"
        tw = d.textlength(chip, font=F_SM)
        rr(d, (W - tw - 80, 40, W - 40, 96), 14, fill=(255, 255, 255, 30))
        d.text((W - tw - 60, 47), chip, font=F_SM, fill=ACC)
        drawn_lunge = [False, False]
        for s in range(2):
            pts = xy[s, f]
            head = pts[0] if not np.isnan(pts[0]).any() else np.nanmean(pts[5:7], axis=0)
            if np.isnan(head).any():
                sh = pts[5:7]
                head = np.nanmean(sh, axis=0) if not np.isnan(sh).all() else np.array([np.nan, np.nan])
            if np.isnan(head).any():
                vis = pts[~np.isnan(pts[:, 0])]
                if len(vis) == 0:
                    continue
                head = np.array([np.median(vis[:, 0]), vis[:, 1].min()])
            hx = head[0] * sc
            hy = VID_Y + head[1] * sc - 70          # tag centre, above the head
            tag_txt = f"#{s + 1} {names[s]}"
            tag_w = d.textlength(tag_txt, font=F_TAG) + 24
            tag_top_min = VID_Y + 8
            hy = max(hy, tag_top_min + 18)
            hx = min(max(hx, 8 + tag_w / 2), W - 8 - tag_w / 2)
            tag(d, hx, hy, tag_txt, cols[s])
            if show_lunge[s, f]:
                alpha = 255
                txt = "LUNGE!"
                tw = d.textlength(txt, font=F_MED)
                lh = 56
                # 1) above the tag, if it stays inside the video panel
                lx, ly = hx - tw / 2, hy - 18 - 8 - lh
                if ly < VID_Y + 6:
                    # 2) otherwise beside the tag, on the outer side of the fencer
                    ly = hy - lh / 2 - 4
                    lx = hx - tag_w / 2 - 14 - tw if s == 0 else hx + tag_w / 2 + 14
                    if lx < 8 or lx + tw > W - 8:   # 3) or on the inner side
                        lx = hx + tag_w / 2 + 14 if s == 0 else hx - tag_w / 2 - 14 - tw
                lx = min(max(lx, 8), W - 8 - tw)
                ly = min(max(ly, VID_Y + 6), VID_Y + VID_H - lh - 6)
                d.text((lx, ly), txt, font=F_MED, fill=cols[s] + (alpha,),
                       stroke_width=3, stroke_fill=(0, 0, 0, alpha))
                drawn_lunge[s] = True
        # ---------- stat cards ----------
        dist = r.distance_m
        for s in range(2):
            x0 = 30 if s == 0 else W - 30 - 330
            rr(d, (x0, CARD_Y, x0 + 330, CARD_Y + 220), 24, fill=PANEL)
            d.rectangle((x0 + 22, CARD_Y + 24, x0 + 30, CARD_Y + 66), fill=cols[s])
            d.text((x0 + 44, CARD_Y + 18), names[s], font=F_MED, fill=TXT)
            d.text((x0 + 46, CARD_Y + 76), f"{flags[s]} · #{s + 1}", font=F_TINY, fill=MUTED)
            tagn = ("left", "right")[s]
            sp = r[f"{tagn}_hip_speed_mps"]
            state = str(r[f"{tagn}_state"]).upper()
            scol = {"LUNGE": ACC, "ADVANCE": cols[s], "RETREAT": (120, 160, 255)}.get(state, MUTED)
            d.text((x0 + 24, CARD_Y + 110), state if state != "UNKNOWN" else "—", font=F_SM, fill=scol)
            sp_s = f"{sp:+.1f} m/s" if not np.isnan(sp) else "—"
            d.text((x0 + 24, CARD_Y + 152), sp_s, font=F_SM, fill=TXT)
            d.text((x0 + 24, CARD_Y + 192), "forward hip speed", font=F_TINY.font_variant(size=17), fill=MUTED)
            nl = int((lunge_peaks[s] <= f).sum())
            d.text((x0 + 200, CARD_Y + 110), "LUNGES", font=F_TINY, fill=MUTED)
            d.text((x0 + 220, CARD_Y + 132), f"{nl}", font=F_BIG.font_variant(size=80), fill=TXT)
        cx0 = 30 + 330 + 20
        rr(d, (cx0, CARD_Y, W - 30 - 330 - 20, CARD_Y + 220), 24, fill=PANEL)
        d.text((cx0 + 22, CARD_Y + 18), "DISTANCE", font=F_LBL, fill=MUTED)
        ds = f"{dist:.2f}" if not np.isnan(dist) else "—"
        d.text((cx0 + 22, CARD_Y + 56), ds, font=F_BIG, fill=ACC)
        d.text((cx0 + 24, CARD_Y + 178), "metres, front foot to front foot", font=F_TINY.font_variant(size=15),
               fill=MUTED)
        # ---------- top-down piste ----------
        sy = PISTE_Y + 110
        if f > 0 and df.segment[f] != df.segment[f - 1]:
            trail = [[], []]
        pos = []
        for s in range(2):
            tagn = ("left", "right")[s]
            hx_m, ff_m = r[f"{tagn}_hip_x_m"], r[f"{tagn}_front_foot_x_m"]
            pos.append((hx_m, ff_m))
            if not np.isnan(hx_m):
                trail[s].append(hx_m)
                trail[s] = trail[s][-int(2.5 * fps):]
        for s in range(2):
            for k, tx in enumerate(trail[s][::3]):
                a = int(30 + 120 * k / max(1, len(trail[s][::3])))
                yy = sy + (-48 if s == 0 else 48)
                d.ellipse((mx(tx) - 4, yy - 4, mx(tx) + 4, yy + 4), fill=cols[s] + (a,))
        if not (np.isnan(pos[0][1]) or np.isnan(pos[1][1])):
            xa, xb = mx(pos[0][1]), mx(pos[1][1])
            d.line((xa, sy, xb, sy), fill=ACC, width=5)
            lbl = f"{pos[1][1] - pos[0][1]:.2f} m"
            tw = d.textlength(lbl, font=F_SM)
            mid = (xa + xb) / 2
            d.text((mid - tw / 2, PISTE_Y - 2), lbl, font=F_SM, fill=ACC)
        for s in range(2):
            hx_m, ff_m = pos[s]
            if np.isnan(hx_m):
                continue
            x = mx(hx_m)
            lunging = bool(show_lunge[s, f])
            rad = 22 if lunging else 17
            if lunging:
                d.ellipse((x - rad - 10, sy - rad - 10, x + rad + 10, sy + rad + 10), outline=ACC, width=4)
            d.ellipse((x - rad, sy - rad, x + rad, sy + rad), fill=cols[s], outline=(255, 255, 255), width=3)
            d.text((x - 7, sy - 15), str(s + 1), font=F_TAG, fill=(10, 10, 14))
            if not np.isnan(ff_m):
                fx = mx(ff_m)
                d.polygon([(fx, sy - 9), (fx + (12 if s == 0 else -12), sy), (fx, sy + 9)], fill=(255, 255, 255))
        # ---------- rolling distance chart ----------
        t_now = f / fps
        t0 = max(0.0, t_now - CHART_WIN * 0.8)
        x_of = lambda t: 110 + (t - t0) / CHART_WIN * (W - 170)
        for s in range(2):
            for pkf in lunge_peaks[s]:
                tp = pkf / fps
                if t0 <= tp <= t_now:
                    xx = x_of(tp)
                    d.rectangle((xx - 14, CHART_Y, xx + 14, CHART_Y + CHART_H), fill=cols[s] + (45,))
                    d.text((xx - 32, CHART_Y + 6), "LUNGE", font=F_TINY.font_variant(size=16), fill=cols[s])
        lo = int(t0 * fps)
        pts = []
        for k in range(lo, f + 1):
            v = df.distance_m[k]
            if np.isnan(v) or (k > lo and df.segment[k] != df.segment[k - 1]):
                if len(pts) > 1:
                    d.line(pts, fill=ACC, width=4, joint="curve")
                pts = []
                if np.isnan(v):
                    continue
            pts.append((x_of(k / fps), chart_y(v)))
        if len(pts) > 1:
            d.line(pts, fill=ACC, width=4, joint="curve")
        if pts:
            px, py = pts[-1]
            d.ellipse((px - 9, py - 9, px + 9, py + 9), fill=ACC, outline=(255, 255, 255), width=2)
        for tt in range(int(np.ceil(t0)), int(t0 + CHART_WIN) + 1, 2):
            xx = x_of(tt)
            if 110 <= xx <= W - 60:
                d.text((xx - 10, CHART_Y + CHART_H + 12), f"{tt}s", font=F_TINY, fill=MUTED)
        vw.write(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
        if f % 100 == 0:
            print("render", f, "/", n)
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf", "20",
                    "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)],
                   check=True)
    tmp.unlink()
    print("wrote", out_path)


if __name__ == "__main__":
    main()
