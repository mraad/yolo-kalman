"""Per-clip tracking statistics without ground truth."""
from __future__ import annotations

import json

import numpy as np


def track_stats(tracks, fps: float, reacq_min_gap: int = 5):
    """tracks: per frame (ids, boxes, scores, cls).

    fragmentations = number of times a track id disappears and later reappears;
    reacquired_long = reappearances after a gap >= 1 s (the occlusion case we care about).
    """
    seen: dict[int, list[int]] = {}
    for t, (ids, *_r) in enumerate(tracks):
        for i in ids:
            seen.setdefault(int(i), []).append(t)
    frags, long_re, lengths = 0, 0, []
    gaps = []
    for i, fr in seen.items():
        fr = np.array(fr)
        lengths.append(len(fr))
        d = np.diff(fr)
        g = d[d > 1] - 1
        frags += int((g >= 1).sum())
        long_re += int((g >= fps).sum())
        gaps.extend(g.tolist())
    lengths = np.array(lengths) if lengths else np.zeros(1)
    return {
        "frames": len(tracks),
        "unique_ids": len(seen),
        "ids_ge_1s": int((lengths >= fps).sum()),
        "mean_track_len_frames": float(lengths.mean()),
        "fragmentations": frags,
        "reappear_after_gap_ge_1s": long_re,
        "max_gap_bridged_frames": int(max(gaps) if gaps else 0),
        "mean_boxes_per_frame": float(np.mean([len(x[0]) for x in tracks])) if tracks else 0.0,
    }


def write_mot(tracks, path, offset=(0, 0)):
    """MOT text: frame (from 1), id, x, y, w, h, score, class. ``offset`` (x, y) as in :func:`write_json`."""
    ox, oy = offset
    with open(path, "w") as f:
        for t, (ids, boxes, scores, cls) in enumerate(tracks):
            for i, b, s, c in zip(ids, boxes, scores, cls):
                f.write(f"{t + 1},{int(i)},{b[0] + ox:.1f},{b[1] + oy:.1f},{b[2] - b[0]:.1f},{b[3] - b[1]:.1f},{s:.3f},{int(c)},-1,-1\n")


def write_json(tracks, path, fps: float, names: dict[int, str] | None = None, offset=(0, 0), video: str = "",
               min_travel: float = 0.0):
    """One entry per track id: class, first/last frame, and frame + time + box for each frame it has.

    ``travel_px`` is the diagonal of the rectangle that holds every box centre of the track. Tracks below
    ``min_travel`` are left out: an object that never moves (a false detection on a barrier), or a fragment.

    Boxes are [x0, y0, x1, y1] in pixels; ``offset`` (x, y) moves them from crop to full-frame coordinates.
    The class is the one the track had most often (car / truck labels flicker)."""
    ox, oy = offset
    by_id: dict[int, dict] = {}
    for t, (ids, boxes, scores, cls) in enumerate(tracks):
        for i, b, s, c in zip(ids, boxes, scores, cls):
            d = by_id.setdefault(int(i), {"cls": [], "frames": []})
            d["cls"].append(int(c))
            d["frames"].append({"frame": t, "t": round(t / fps, 3), "score": round(float(s), 3),
                                "box": [round(float(b[0]) + ox, 1), round(float(b[1]) + oy, 1),
                                        round(float(b[2]) + ox, 1), round(float(b[3]) + oy, 1)]})
    out = []
    for i, d in sorted(by_id.items()):
        c = max(set(d["cls"]), key=d["cls"].count)
        fr = d["frames"]
        b = np.array([f["box"] for f in fr])
        ctr = (b[:, :2] + b[:, 2:]) / 2
        travel = float(np.linalg.norm(ctr.max(0) - ctr.min(0)))
        if travel < min_travel:
            continue
        out.append({"id": i, "class": (names or {}).get(c, str(c)), "first_frame": fr[0]["frame"],
                    "last_frame": fr[-1]["frame"], "first_t": fr[0]["t"], "last_t": fr[-1]["t"],
                    "frames_seen": len(fr), "travel_px": round(travel, 1), "frames": fr})
    with open(path, "w") as f:
        json.dump({"video": video, "fps": fps, "frame_count": len(tracks), "box": "x0,y0,x1,y1 in video pixels",
                   "tracks": out}, f, separators=(",", ":"))
    return len(out)
