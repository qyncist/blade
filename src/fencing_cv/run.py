"""One command, end to end: download -> cut -> pose+track -> analytics -> demo video."""
import argparse

from . import analyze, fetch, render, track, report
from . import config as C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bout", default="tokyo",
                    help="bout id from fencing_cv.bouts (default: tokyo)")
    ap.add_argument("--skip-track", action="store_true",
                    help="reuse outputs/tracks_raw.npz instead of re-running the model")
    a = ap.parse_args()
    C.activate(a.bout)
    print(f"bout: {C.BOUT_ID}  data: {C.DATA}  out: {C.OUT}")
    C.OUT.mkdir(parents=True, exist_ok=True)
    fetch.main()
    if not (a.skip_track and (C.OUT / "tracks_raw.npz").exists()):
        track.main()
    analyze.main()
    render.main()
    report.main()


if __name__ == "__main__":
    main()
