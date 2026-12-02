"""Contact sheets of tracks: one row per track id, with crops spread evenly over the time it was seen.

Use it to check that an id stays on one object (same person / vehicle in every crop of a row).

usage: ./run.sh scripts/track_sheet.py clips/x.mp4 results/x/x.tracks.json --out results/x/sheet [--top 40 [--moving] | --ids 5 9]
Writes <out>_01.jpg, <out>_02.jpg, ... (20 rows each).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CELL_W, CELL_H, LABEL_W, ROWS = 120, 160, 150, 20


def cell(frame, box, pad=0.15):
    """The box (+ pad) cut from the frame, fitted into a CELL_W x CELL_H cell."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0, x1, y1 = int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(w, x1 + px)), int(min(h, y1 + py))
    out = np.zeros((CELL_H, CELL_W, 3), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return out
    c = frame[y0:y1, x0:x1]
    r = min(CELL_W / c.shape[1], CELL_H / c.shape[0])
    c = cv2.resize(c, (max(1, int(c.shape[1] * r)), max(1, int(c.shape[0] * r))))
    out[:c.shape[0], :c.shape[1]] = c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("tracks", help="<clip>.tracks.json from scripts/track.py")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--top", type=int, default=40, help="the N tracks seen in the most frames")
    ap.add_argument("--ids", type=int, nargs="*", help="these ids instead of --top")
    ap.add_argument("--moving", action="store_true", help="with --top: the N tracks that travelled the farthest")
    ap.add_argument("--crops", type=int, default=8)
    a = ap.parse_args()
    tracks = json.loads(Path(a.tracks).read_text())["tracks"]
    if a.ids:
        tracks = [t for t in tracks if t["id"] in a.ids]
    else:
        tracks = sorted(tracks, key=lambda t: -t["travel_px" if a.moving else "frames_seen"])[:a.top]
    if not tracks:
        raise SystemExit("no tracks to show")
    want: dict[int, list] = {}   # frame -> [(row, column, box)]
    for r, t in enumerate(tracks):
        fr = t["frames"]
        for k, j in enumerate(np.linspace(0, len(fr) - 1, min(a.crops, len(fr))).round().astype(int)):
            want.setdefault(fr[j]["frame"], []).append((r, k, fr[j]["box"], fr[j]["t"]))
    rows = [np.zeros((CELL_H, LABEL_W + a.crops * CELL_W, 3), np.uint8) for _ in tracks]
    for row, t in zip(rows, tracks):
        for y, s in ((30, f"id {t['id']}"), (60, t["class"]), (90, f"{t['first_t']:.0f}-{t['last_t']:.0f} s"),
                     (120, f"{t['frames_seen']} frames")):
            cv2.putText(row, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.video}")
    at = -1
    for f in sorted(want):   # sequential grab: exact frame numbers (seeking is not)
        while at < f:
            ok = cap.grab()
            at += 1
            if not ok:
                raise SystemExit(f"{a.video} ends at frame {at}, the tracks need frame {f}")
        _, frame = cap.retrieve()
        for r, k, box, t in want[f]:
            x = LABEL_W + k * CELL_W
            rows[r][:, x:x + CELL_W] = cell(frame, box)
            cv2.putText(rows[r], f"{t:.1f}s", (x + 4, CELL_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for p in range(0, len(rows), ROWS):
        name = f"{a.out}_{p // ROWS + 1:02d}.jpg"
        cv2.imwrite(name, np.vstack(rows[p:p + ROWS]))
        print(name)


if __name__ == "__main__":
    main()
