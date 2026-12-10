"""Download the source window with yt-dlp and cut the wide-camera segments into one clip."""
import json
import subprocess
import sys

from . import config as C


def run(cmd):
    print("+", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def main():
    C.DATA.mkdir(exist_ok=True)
    raw = C.DATA / "bout_720.mp4"
    if not raw.exists():
        a, b = C.WINDOW
        run([sys.executable, "-m", "yt_dlp", "-q", "--no-progress",
             "-f", "bv*[height<=720][ext=mp4]",
             "--download-sections", f"*{a}-{b}", "-o", str(raw), C.SOURCE_URL])
    clip = C.DATA / "clip.mp4"
    parts, meta, t0 = [], [], 0.0
    for i, (s, e) in enumerate(C.SEGMENTS):
        p = C.DATA / f"seg{i}.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s - C.WINDOW[0]:.2f}", "-i", str(raw),
             "-t", f"{e - s:.2f}", "-an", "-r", "25", "-c:v", "libx264", "-crf", "16",
             "-pix_fmt", "yuv420p", str(p)])
        parts.append(p)
        meta.append({"segment": i, "source_start": s, "source_end": e,
                     "clip_start": t0, "clip_end": t0 + (e - s)})
        t0 += e - s
    lst = C.DATA / "concat.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", str(clip)])
    (C.DATA / "segments.json").write_text(json.dumps(meta, indent=2))
    print("clip:", clip, f"{t0:.1f}s")


if __name__ == "__main__":
    main()
