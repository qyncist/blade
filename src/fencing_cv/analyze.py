"""Turn raw pose tracks into per-frame fencing analytics.

Steps
  1. keep the two fencers in each frame (the two tallest people standing on the
     strip; the referee and anyone cut off by the frame edge are dropped) and
     label them LEFT / RIGHT by x position;
  2. fill short detection gaps and smooth keypoints;
  3. scale: torso length (shoulders -> hips) in pixels, converted to metres with
     the on-guard-line calibration;
  4. camera: dead-reckon the pan from camera.measure() and snap to the known
     piste markings, giving every fencer an x position in metres on the piste
     (0 = centre line);
  5. metrics: front-foot distance, hip / front-foot speed, lunges, advance /
     retreat phases. Writes outputs/frames.csv, outputs/lunges.csv, outputs/summary.json.
"""
import json

import numpy as np
import pandas as pd

from . import camera
from . import config as C

LSH, RSH, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 5, 6, 11, 12, 13, 14, 15, 16


def smooth(x, k=5):
    """Centred moving average that ignores NaNs."""
    x = np.asarray(x, float)
    m = ~np.isnan(x)
    ker = np.ones(k)
    num = np.convolve(np.where(m, x, 0), ker, "same")
    den = np.convolve(m.astype(float), ker, "same")
    out = num / np.maximum(den, 1e-9)
    out[den < 1] = np.nan
    return out


def interp_gaps(a, max_gap):
    """Linearly interpolate NaN runs up to max_gap long along axis 0."""
    a = a.copy()
    n = len(a)
    flat = a.reshape(n, -1)
    for j in range(flat.shape[1]):
        v = flat[:, j]
        isn = np.isnan(v)
        if isn.all():
            continue
        i = 0
        while i < n:
            if isn[i]:
                k = i
                while k < n and isn[k]:
                    k += 1
                if i > 0 and k < n and k - i <= max_gap:
                    v[i:k] = np.interp(np.arange(i, k), [i - 1, k], [v[i - 1], v[k]])
                i = k
            else:
                i += 1
    return flat.reshape(a.shape)


def smooth_bands(bands):
    """Fill missing piste-band detections and median-smooth the band edges."""
    arr = np.array([b if b is not None else (np.nan, np.nan) for b in bands], float)
    dfb = pd.DataFrame(arr).interpolate(limit_direction="both")
    dfb = dfb.rolling(15, center=True, min_periods=1).median()
    arr = dfb.to_numpy().copy()
    # the band bottom is unreliable near the end (score-board graphics share the pink
    # hue); the piste is never taller than ~1.35x its typical height
    h = arr[:, 1] - arr[:, 0]
    arr[:, 1] = arr[:, 0] + np.minimum(h, 1.35 * np.nanmedian(h))
    return arr


def select_fencers(rows, n, frame_seg, piste_top, cam_dx=None):
    """Pick the two fencers in every frame and label them LEFT (0) / RIGHT (1).

    Rules (so a referee or official can never be labelled as a fencer):
      1. on the piste: the person's lowest ankle must be inside the piste band
         (band top - 0.3 band heights .. band bottom + 0.35 band heights). Referees and
         officials stand in front of the strip, lower in the image, and are dropped;
      2. continuity: each side keeps the candidate closest to its previous hip
         position (in piste pixels, i.e. after removing the camera pan). A candidate
         further than MAX_JUMP_PX pixels from a side's last position cannot
         take that side;
      3. if a side has no acceptable candidate it is left empty for that frame.
    """
    kp = np.full((2, n, 17, 3), np.nan)
    tid = np.full((2, n), -1)
    box = np.full((2, n, 4), np.nan)
    by_f = {}
    for r in rows:
        by_f.setdefault(int(r[0]), []).append(r)
    rejected = []
    last = [None, None]   # (screen x of hip, frame)
    cum = np.cumsum(cam_dx) if cam_dx is not None else np.zeros(n)
    for f in range(n):
        if f > 0 and frame_seg[f] != frame_seg[f - 1]:
            last = [None, None]
        elif f > 0:
            # the camera panned by cam_dx[f] since the previous frame
            last = [None if l is None else (l[0] + cam_dx[f], l[1]) for l in last]
        cand = by_f.get(f, [])
        top, bot = piste_top[f]
        bh = bot - top
        keep = []
        for c in cand:
            k = c[7:].reshape(17, 3)
            ank_y = np.nanmax(k[[LANK, RANK], 1])
            if top - 0.3 * bh <= ank_y <= bot + 0.35 * bh:
                keep.append(c)
            else:
                rejected.append((f, int(c[1])))
        if not keep:
            continue

        def hip_x(c):
            k = c[7:].reshape(17, 3)
            hx = np.nanmean(k[[LHIP, RHIP], 0])
            return hx if not np.isnan(hx) else (c[2] + c[4]) / 2

        sides = {}
        if last[0] is None or last[1] is None:
            # start of a segment: left-most = LEFT, right-most = RIGHT
            order = sorted(keep, key=hip_x)
            if len(order) >= 2:
                sides = {0: order[0], 1: order[-1]}
            else:
                sides = {0 if hip_x(order[0]) < C.FRAME_MID_X else 1: order[0]}
        else:
            # best assignment of (up to) two candidates to the two sides
            best, best_cost = {}, np.inf
            options = [({}, 0.0)]
            for i, c in enumerate(keep):
                new = []
                for chosen, cost in options:
                    new.append((chosen, cost))
                    for s in range(2):
                        if s in chosen:
                            continue
                        dpx = abs(hip_x(c) - last[s][0])
                        if dpx > C.MAX_JUMP_PX:
                            continue
                        ch = dict(chosen); ch[s] = c
                        new.append((ch, cost + dpx))
                options = new
            for chosen, cost in options:
                # prefer assigning more candidates, then lower cost
                key = (-len(chosen), cost)
                if key < (-len(best), best_cost):
                    best, best_cost = chosen, cost
            sides = best
        for s, c in sides.items():
            kp[s, f] = c[7:].reshape(17, 3)
            tid[s, f] = int(c[1])
            box[s, f] = c[2:6]
            last[s] = (hip_x(c), f)
    return kp, tid, box, rejected


def main():
    d = np.load(C.OUT / "tracks_raw.npz")
    rows, frame_seg, n = d["rows"], d["frame_seg"], int(d["n_frames"])
    fps = float(d["fps"])
    # camera motion + piste band from ALL detections (used to reject non-fencers)
    all_boxes, all_feet = {}, {}
    for r in rows:
        f = int(r[0])
        all_boxes.setdefault(f, []).append(r[2:6])
        k = r[7:].reshape(17, 3)
        all_feet.setdefault(f, []).extend([k[LANK, :2], k[RANK, :2]])
    cam_dx, lines, bands = camera.measure(C.DATA / "clip.mp4", all_boxes, all_feet, frame_seg)
    piste = smooth_bands(bands)

    kp, tid, box, rejected = select_fencers(rows, n, frame_seg, piste, cam_dx)
    detected = tid >= 0

    # low-confidence keypoints -> NaN, then fill short gaps and smooth.
    # Smoothing never fills a frame in which that fencer was not detected, so no
    # "ghost" skeleton is drawn after a fencer leaves the frame.
    xy = kp[..., :2].copy()
    xy[kp[..., 2] < 0.3] = np.nan
    for s in range(2):
        for seg in np.unique(frame_seg):
            idx = np.where(frame_seg == seg)[0]
            xy[s, idx] = interp_gaps(xy[s, idx], 6)
            for j in range(17):
                for c in range(2):
                    xy[s, idx, j, c] = smooth(xy[s, idx, j, c], 3)
        xy[s, ~detected[s]] = np.nan

    sh = (xy[:, :, LSH] + xy[:, :, RSH]) / 2
    hip = (xy[:, :, LHIP] + xy[:, :, RHIP]) / 2
    torso_px = np.linalg.norm(sh - hip, axis=-1)            # (2,n)
    torso_mean = np.nanmean(torso_px, axis=0)
    torso_s = pd.Series(torso_mean).rolling(25, center=True, min_periods=3).median().to_numpy()
    torso_s = pd.Series(torso_s).interpolate(limit_direction="both").to_numpy()

    calib_ppm = (C.CALIB_LINES_PX[1] - C.CALIB_LINES_PX[0]) / C.CALIB_LINES_M
    torso_m = torso_s[C.CALIB_FRAME] / calib_ppm
    ppm = torso_s / torso_m                                  # pixels per metre per frame

    # ankles: front foot = the one closer to the opponent
    ank = xy[:, :, [LANK, RANK], 0]                          # (2,n,2) x only
    front = np.stack([np.nanmax(ank[0], axis=1), np.nanmin(ank[1], axis=1)])
    back = np.stack([np.nanmin(ank[0], axis=1), np.nanmax(ank[1], axis=1)])
    feet = {f: [(xy[s, f, j, 0], xy[s, f, j, 1]) for s in range(2) for j in (LANK, RANK)
                if not np.isnan(xy[s, f, j, 0])] for f in range(n)}
    boxes = {f: [box[s, f] for s in range(2) if not np.isnan(box[s, f, 0])] for f in range(n)}

    dx = cam_dx

    # --- camera offset c (metres at screen centre) -----------------------------
    cx0 = C.FRAME_MID_X
    cam = np.full(n, np.nan)
    snaps = np.zeros(n, int)
    for seg in np.unique(frame_seg):
        idx = np.where(frame_seg == seg)[0]
        # absolute anchor: first frame showing the dashed centre line
        anchor = None
        for f in idx:
            dashed = [x for x, fr in lines[f] if 0.45 < fr < 0.85]
            if dashed:
                anchor = (f, -(dashed[0] - cx0) / ppm[f])
                break
        if anchor is None:
            anchor = (idx[0], 0.0)
        fa, ca = anchor
        cam[fa] = ca
        for f in range(fa + 1, idx[-1] + 1):               # forward with snapping
            c = cam[f - 1] - dx[f] / ppm[f]
            res = []
            for x, fr in lines[f]:
                w = c + (x - cx0) / ppm[f]
                if 0.45 < fr < 0.85 and abs(w) < 1.2:
                    res.append(-w)
                elif fr >= 0.9:
                    L = min(C.SOLID_LINES_M, key=lambda m: abs(m - w))
                    if abs(L - w) < 0.6:
                        res.append(L - w)
            if res:
                c += 0.5 * float(np.median(res))
                snaps[f] = len(res)
            cam[f] = c
        for f in range(fa - 1, idx[0] - 1, -1):             # backward dead reckoning
            cam[f] = cam[f + 1] + dx[f + 1] / ppm[f + 1]

    def world(px):
        return cam + (px - cx0) / ppm

    hip_w = np.stack([world(hip[s, :, 0]) for s in range(2)])
    front_w = np.stack([world(front[s]) for s in range(2)])
    back_w = np.stack([world(back[s]) for s in range(2)])
    # a fencer half out of frame (camera zooming in after a touch) has an unreliable
    # pose: keep drawing the skeleton but exclude those frames from the metrics
    edge = (box[..., 0] < C.EDGE_MARGIN) | (box[..., 2] > C.EDGE_X)
    for a in (hip_w, front_w, back_w):
        a[edge] = np.nan
    spread = np.abs(front_w - back_w)
    dist = front_w[1] - front_w[0]                           # front foot to front foot
    dist_hip = hip_w[1] - hip_w[0]
    direction = np.array([1.0, -1.0])                        # +x is forward for LEFT

    def vel(a):
        v = np.full(n, np.nan)
        for seg in np.unique(frame_seg):
            idx = np.where(frame_seg == seg)[0]
            v[idx] = np.gradient(smooth(a[idx], 5)) * fps
        return v

    hip_v = np.stack([vel(hip_w[s]) * direction[s] for s in range(2)])
    foot_v = np.stack([vel(front_w[s]) * direction[s] for s in range(2)])
    hip_v = np.stack([smooth(hip_v[s], 5) for s in range(2)])
    foot_v = np.stack([smooth(foot_v[s], 3) for s in range(2)])

    # --- lunges --------------------------------------------------------------
    win = int(round(C.LUNGE_WINDOW * fps))
    lunges = []
    for s in range(2):
        cand = []
        for f in range(win, n):
            if frame_seg[f] != frame_seg[f - win]:
                continue
            past = np.nanmin(spread[s, f - win:f])
            if (spread[s, f] - past >= C.LUNGE_SPREAD_GAIN and spread[s, f] >= C.LUNGE_MIN_SPREAD - 0.2
                    and np.nanmax(foot_v[s, f - win:f + 1]) >= C.LUNGE_FOOT_SPEED):
                cand.append(f)
        # group candidates into events
        events = []
        for f in cand:
            if events and f - events[-1][-1] <= C.LUNGE_MIN_GAP * fps:
                events[-1].append(f)
            else:
                events.append([f])
        for ev in events:
            a, b = ev[0] - win, ev[-1]
            seg_idx = np.where(frame_seg == frame_seg[ev[0]])[0]
            b2 = min(b + int(0.2 * fps), seg_idx[-1])
            peak = a + int(np.nanargmax(spread[s, a:b2 + 1]))
            if (spread[s, peak] < C.LUNGE_MIN_SPREAD
                    or np.nanmax(hip_v[s, a:b2 + 1]) < C.LUNGE_HIP_SPEED):
                continue  # a long advance step, not a lunge
            lunges.append({
                "fencer": "LEFT" if s == 0 else "RIGHT",
                "name": C.LEFT_NAME if s == 0 else C.RIGHT_NAME,
                "start_frame": int(a), "peak_frame": int(peak), "end_frame": int(b2),
                "start_s": round(a / fps, 2), "peak_s": round(peak / fps, 2),
                "peak_foot_speed_mps": round(float(np.nanmax(foot_v[s, a:b2 + 1])), 2),
                "peak_hip_speed_mps": round(float(np.nanmax(hip_v[s, a:b2 + 1])), 2),
                "spread_m": round(float(spread[s, peak]), 2),
                "distance_at_start_m": round(float(dist[a]), 2),
            })
    lunges.sort(key=lambda e: e["start_frame"])
    lunge_flag = np.zeros((2, n), bool)
    for e in lunges:
        s = 0 if e["fencer"] == "LEFT" else 1
        lunge_flag[s, max(e["start_frame"], e["peak_frame"] - 8):e["peak_frame"] + 7] = True

    state = np.full((2, n), "hold", dtype=object)
    for s in range(2):
        state[s, hip_v[s] > C.MOVE_SPEED] = "advance"
        state[s, hip_v[s] < -C.MOVE_SPEED] = "retreat"
        state[s, lunge_flag[s]] = "lunge"
        state[s, np.isnan(hip_v[s])] = "unknown"

    t = np.arange(n) / fps
    df = pd.DataFrame({
        "frame": np.arange(n), "time_s": t.round(3), "segment": frame_seg,
        "px_per_m": ppm.round(2), "camera_offset_m": cam.round(3), "line_snaps": snaps,
        "distance_m": dist.round(3), "distance_hip_m": dist_hip.round(3),
    })
    for s, tag in enumerate(["left", "right"]):
        df[f"{tag}_track_id"] = tid[s]
        df[f"{tag}_hip_x_m"] = hip_w[s].round(3)
        df[f"{tag}_front_foot_x_m"] = front_w[s].round(3)
        df[f"{tag}_stance_m"] = spread[s].round(3)
        df[f"{tag}_hip_speed_mps"] = hip_v[s].round(3)
        df[f"{tag}_foot_speed_mps"] = foot_v[s].round(3)
        df[f"{tag}_state"] = state[s]
        df[f"{tag}_lunge"] = lunge_flag[s]
    df.to_csv(C.OUT / "frames.csv", index=False)
    pd.DataFrame(lunges).to_csv(C.OUT / "lunges.csv", index=False)
    np.savez_compressed(C.OUT / "pose_clean.npz", xy=xy, conf=kp[..., 2], tid=tid, box=box)

    # --- summary -------------------------------------------------------------
    valid = ~np.isnan(dist)
    summ = {"clip_seconds": round(n / fps, 1), "frames": n,
            "frames_with_both_fencers_measured": int(valid.sum()),
            "torso_length_m_calibrated": round(float(torso_m), 3),
            "avg_distance_m": round(float(np.nanmean(dist)), 2),
            "median_distance_m": round(float(np.nanmedian(dist)), 2),
            "closest_distance_m": round(float(np.nanmin(dist)), 2),
            "closest_distance_time_s": round(float(t[np.nanargmin(dist)]), 2),
            "max_distance_m": round(float(np.nanmax(dist)), 2), "fencers": {}}
    for s, tag in enumerate(["LEFT", "RIGHT"]):
        L = [e for e in lunges if e["fencer"] == tag]
        st = state[s][state[s] != "unknown"]
        ids = tid[s][tid[s] >= 0]
        switches = int(np.sum(ids[1:] != ids[:-1]))
        summ["fencers"][tag] = {
            "name": C.LEFT_NAME if s == 0 else C.RIGHT_NAME,
            "lunges": len(L),
            "avg_lunge_peak_foot_speed_mps": round(float(np.mean([e["peak_foot_speed_mps"] for e in L])), 2) if L else None,
            "avg_lunge_peak_hip_speed_mps": round(float(np.mean([e["peak_hip_speed_mps"] for e in L])), 2) if L else None,
            "max_foot_speed_mps": round(float(np.nanmax(foot_v[s])), 2),
            "pct_time_advancing_or_lunging": round(100 * float(np.isin(st, ["advance", "lunge"]).mean()), 1),
            "pct_time_retreating": round(100 * float((st == "retreat").mean()), 1),
            "pct_time_holding": round(100 * float((st == "hold").mean()), 1),
            "frames_tracked": int((tid[s] >= 0).sum()),
            "tracker_id_changes": switches,
            "tracker_ids": sorted(set(int(i) for i in ids)),
        }
    (C.OUT / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False))
    print(json.dumps(summ, indent=2, ensure_ascii=False))
    print(pd.DataFrame(lunges).to_string())


if __name__ == "__main__":
    main()
