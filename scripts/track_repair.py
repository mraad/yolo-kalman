"""Repair the ids of a tracks JSON with the events of a mask check at crossings (see yolo_kalman/repair.py).

usage: ./run.sh scripts/track_repair.py results/x/clip.tracks.json results/x/cross/events_*.json --out results/x/clip.repaired.tracks.json
"""
import argparse
import json
from pathlib import Path

from yolo_kalman.repair import MAX_GROWTH, MAX_PROMPT_IOU, MIN_FILL, MIN_IOU0, repair_tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks", help="<clip>.tracks.json from scripts/track.py")
    ap.add_argument("events", nargs="+", help="events_*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-iou0", type=float, default=MIN_IOU0)
    ap.add_argument("--min-fill", type=float, default=MIN_FILL)
    ap.add_argument("--max-growth", type=float, default=MAX_GROWTH)
    ap.add_argument("--max-prompt-iou", type=float, default=MAX_PROMPT_IOU, help="leave out events whose two boxes overlapped more at the prompt frame")
    a = ap.parse_args()
    data = json.loads(Path(a.tracks).read_text())
    events = [e for f in a.events for e in json.loads(Path(f).read_text())]
    data["tracks"], n = repair_tracks(data["tracks"], events, min_iou0=a.min_iou0, min_fill=a.min_fill,
                                      max_growth=a.max_growth, max_prompt_iou=a.max_prompt_iou)
    data["repair"] = n
    Path(a.out).write_text(json.dumps(data, separators=(",", ":")))
    print(n, f"-> {len(data['tracks'])} tracks in {a.out}")


if __name__ == "__main__":
    main()
