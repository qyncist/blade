"""One command, end to end: download -> cut -> pose+track -> analytics -> demo video."""
import argparse

from . import analyze, fetch, render, track, report
from . import config as C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-track", action="store_true",
                    help="reuse outputs/tracks_raw.npz instead of re-running the model")
    a = ap.parse_args()
    C.OUT.mkdir(exist_ok=True)
    fetch.main()
    if not (a.skip_track and (C.OUT / "tracks_raw.npz").exists()):
        track.main()
    analyze.main()
    render.main()
    report.main()


if __name__ == "__main__":
    main()
