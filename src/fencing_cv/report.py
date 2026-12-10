"""Charts, README preview GIF / screenshot and QC frames from the outputs."""
import json
import subprocess

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C


def main():
    df = pd.read_csv(C.OUT / "frames.csv")
    lunges = pd.read_csv(C.OUT / "lunges.csv")
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(df.time_s, df.left_hip_x_m, color="#ff5252", label=C.LEFT_NAME)
    ax[0].plot(df.time_s, df.right_hip_x_m, color="#3cdc78", label=C.RIGHT_NAME)
    ax[0].set_ylabel("hip position on piste (m)")
    ax[0].legend(loc="upper left")
    ax[1].plot(df.time_s, df.distance_m, color="#e0a800")
    ax[1].set_ylabel("front-foot distance (m)")
    ax[2].plot(df.time_s, df.left_hip_speed_mps, color="#ff5252")
    ax[2].plot(df.time_s, df.right_hip_speed_mps, color="#3cdc78")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_ylabel("forward hip speed (m/s)")
    ax[2].set_xlabel("clip time (s)")
    for _, e in lunges.iterrows():
        for a in ax:
            a.axvline(e.peak_s, color="#ff5252" if e.fencer == "LEFT" else "#3cdc78", ls="--", lw=1)
    seg = json.loads((C.DATA / "segments.json").read_text())
    for m in seg[1:]:
        for a in ax:
            a.axvspan(m["clip_start"] - 0.05, m["clip_start"] + 0.05, color="grey")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Fencer tracking analytics (dashed = detected lunge, grey = camera cut)")
    fig.tight_layout()
    fig.savefig(C.OUT / "analytics.png", dpi=110)

    demo = C.OUT / "demo_vertical.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "25.0", "-i", str(demo), "-frames:v", "1",
                    str(C.OUT / "screenshot.png")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "23.5", "-t", "3.5", "-i", str(demo),
                    "-vf", "fps=12,scale=360:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse",
                    str(C.OUT / "demo.gif")], check=True)

    qc = C.ROOT / "qc"
    qc.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(demo))
    tiles = []
    for _, e in lunges.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(e.peak_frame))
        ok, img = cap.read()
        if not ok:
            continue
        c = img[170:778].copy()
        cv2.putText(c, f"{e.fencer} lunge t={e.peak_s}s", (12, 590), 0, 1.3, (0, 255, 255), 3)
        tiles.append(cv2.resize(c, (480, 270)))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(qc / "qc_lunges.png"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    # overlay sheet across the whole clip (skeleton placement / ID consistency check)
    tiles = []
    for t in np.linspace(0.5, df.time_s.iloc[-1] - 0.3, 20):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * C.FPS))
        ok, img = cap.read()
        if not ok:
            continue
        c = img[170:778].copy()
        cv2.putText(c, f"t={t:.1f}s", (12, 590), 0, 1.3, (0, 255, 255), 3)
        tiles.append(cv2.resize(c, (360, 203)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(qc / "qc_overlay_sheet.png"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    print("report written")


if __name__ == "__main__":
    main()
