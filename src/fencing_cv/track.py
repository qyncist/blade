"""Run YOLO11 pose + ByteTrack over the clip and store every person track per frame."""
import json

import numpy as np
from ultralytics import YOLO

from . import config as C


def main():
    seg = json.loads((C.DATA / "segments.json").read_text())
    C.MODELS.mkdir(exist_ok=True)
    model = YOLO(str(C.MODELS / C.POSE_MODEL))
    rows = []  # frame, track_id, x1,y1,x2,y2, conf, 17x(x,y,c)
    fps = C.FPS
    frame_seg = []
    stream = model.track(source=str(C.DATA / "clip.mp4"), stream=True, persist=True,
                         tracker=C.TRACKER, imgsz=C.IMGSZ, conf=C.CONF, classes=[0],
                         verbose=False)
    for f, r in enumerate(stream):
        t = f / fps
        s = next((m["segment"] for m in seg if m["clip_start"] - 1e-6 <= t < m["clip_end"] + 1e-6),
                 seg[-1]["segment"])
        frame_seg.append(s)
        if r.boxes is None or r.boxes.id is None:
            continue
        ids = r.boxes.id.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        kp = r.keypoints.data.cpu().numpy()  # (n,17,3)
        for i in range(len(ids)):
            rows.append([f, ids[i], *xyxy[i], cf[i], *kp[i].reshape(-1)])
        if f % 100 == 0:
            print(f"frame {f}: {len(ids)} people")
    arr = np.array(rows, dtype=np.float32)
    np.savez_compressed(C.OUT / "tracks_raw.npz", rows=arr, frame_seg=np.array(frame_seg),
                        n_frames=len(frame_seg), fps=fps)
    print("saved", arr.shape, "frames", len(frame_seg))


if __name__ == "__main__":
    main()
