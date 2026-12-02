"""Repair the ids of a tracks JSON (summary.write_json layout) with the verdicts of a mask check at crossings.

An event (scripts/cross_masks.py) is one crossing of two tracks a and b. A mask tracker followed both objects from
frame ``p`` on; ``final`` says where each track box is at the end: "own" (on its object), "other" (on the other
track's object), "off" (on a third object), "gone" (ended) or "unknown". ``switch`` is the frame where it left.

  other  the rest of the track takes the id the other object had at ``p`` if that id is free from there
         (the other track ended, or left its object too); if not, a new id. If the other track ends some frames
         later inside the window, the id is taken from the frame after its last box.
  off    the rest of the track gets a new id, but only if another track is on its mask at the end ("claimed"):
         a mask that no track follows can be luggage, and then the box that left it was right

No GPU, no video: only ids change, boxes stay.
"""
from __future__ import annotations

import numpy as np

MIN_IOU0, MIN_FILL, MAX_GROWTH, MAX_PROMPT_IOU = 0.5, 0.25, 3.0, 0.15


def mask_ok(ev: dict, min_iou0=MIN_IOU0, min_fill=MIN_FILL, max_growth=MAX_GROWTH, max_prompt_iou=MAX_PROMPT_IOU) -> bool:
    """Both first masks are the object of their prompt box: the two boxes were apart enough at the prompt frame, the
    mask's box is the prompt box, the mask is not a small part of it, and it does not grow over other objects later.
    If not (mask on a suitcase or a group), the verdict says nothing."""
    return ev.get("p_iou", 0.0) <= max_prompt_iou and all(
        c.get("iou0", 1.0) >= min_iou0 and c["fill"] >= min_fill and c["growth"] <= max_growth for c in ev["checks"].values())


def crossing_state(votes: list[tuple[int, int, bool]], p: int, q: int, merged: int = 0) -> tuple[str, int | None]:
    """Where the box of one track is at the end of a crossing, and the frame where it left its object.

    ``votes``: (frame, vote, off) for each frame of the track from ``p`` to ``q``; vote 1 = the box is on its own
    mask, -1 = on the other mask, 0 = not clear; off = on neither mask. ``merged``: frames in a row, up to the last
    one, where the two masks were one. The state comes from the last 5 votes in the last 10 frames. The switch
    frame is the first frame after the last vote for its own mask where the box is on the other mask (or off).
    If there is none, the box came back: "unknown", no switch.
    """
    v = [(s, off) for f, s, off in votes if f > q - 10][-5:]
    if not v:
        return "gone", None
    if merged >= 5:
        return "unknown", None
    sign = sum(s for s, _ in v)
    state = "own" if sign > 0 else "other" if sign < 0 else "off" if sum(off for _, off in v) > len(v) / 2 else "unknown"
    if state in ("own", "unknown"):
        return state, None
    last_own = max((f for f, s, _ in votes if s == 1), default=p)
    f = next((f for f, s, off in votes if f > last_own and (s == -1 if state == "other" else off)), None)
    return (state, f) if f is not None else ("unknown", None)


def repair_tracks(tracks: list[dict], events: list[dict], **limits) -> tuple[list[dict], dict]:
    """-> (tracks with repaired ids, counts). ``tracks`` is the "tracks" list of the JSON."""
    by_id = {t["id"]: t for t in tracks}
    cuts = {i: [(-1, i)] for i in by_id}           # track id -> [(from frame, id it has from there)]
    next_id = max(by_id, default=0) + 1
    n = dict(events=len(events), bad_mask=0, stale=0, unclaimed=0, relabelled=0, delayed=0, cut=0, collisions=0)
    label = lambda i, f: [l for c, l in cuts[i] if c <= f][-1]  # noqa: E731
    seen = {i: np.array([f["frame"] for f in t["frames"]]) for i, t in by_id.items()}

    def taken(l, x, lo):
        """The frames >= lo of track x where another track has id l."""
        mine, hit = seen[x][seen[x] >= lo], [np.empty(0, int)]
        for i, c in cuts.items():
            for (c0, lab), (c1, _) in zip(c, c[1:] + [(np.inf, None)]):
                if lab == l and i != x:
                    hit.append(np.intersect1d(mine, seen[i][(seen[i] >= c0) & (seen[i] < c1)]))
        return np.concatenate(hit)

    moved = [e for e in events if e["switch"]]
    for e in moved:   # events of another tracking run have other ids: stop, do not relabel the wrong tracks
        for i, f in e["switch"].items():
            if int(i) not in seen or f not in seen[int(i)]:
                raise ValueError(f"event {e['a']}/{e['b']}: track {i} has no box at frame {f}. "
                                 "The events are not from this tracks file.")
    for ev in sorted(moved, key=lambda e: min(e["switch"].values())):
        if not mask_ok(ev, **limits):
            n["bad_mask"] += 1
            continue
        a, b = ev["a"], ev["b"]
        if a not in by_id or b not in by_id:
            continue
        before = {a: label(a, ev["p"]), b: label(b, ev["p"])}   # the id of each mask's object
        new, took = {}, []
        both = max(ev["switch"].values()) if len(ev["switch"]) == 2 else None
        for x, y in ((a, b), (b, a)):
            state, f = ev["final"][str(x)], ev["switch"].get(str(x))
            if f is None:
                continue
            f = both or f   # both left their object: one frame for both, or two boxes have one id between the two
            if cuts[x][-1][0] > ev["p"]:   # the masks started before the last repair of x: they show an older object
                n["stale"] += 1
            elif state == "off" and not ev["checks"][str(x)].get("claimed", True):
                n["unclaimed"] += 1
            elif state == "other" and ev["final"][str(y)] in ("gone", "other", "off"):
                new[x] = (f, before[y]); took.append(x); n["relabelled"] += 1
            else:
                new[x] = (f, next_id); next_id += 1; n["cut"] += 1
        for x, c in new.items():
            cuts[x].append(c)
        for x in took:   # here, not at the end: a later event must read the id that the track really has
            f, l = new[x]
            if len(hit := taken(l, x, f)):
                last = int(hit.max())
                if last <= ev.get("q", last) and (seen[x] > last).any():   # the other track ends in the window
                    cuts[x][-1] = (last + 1, l); n["delayed"] += 1
                else:
                    cuts[x][-1] = (f, next_id); next_id += 1; n["relabelled"] -= 1; n["cut"] += 1

    out: dict[int, dict] = {}                      # new id -> {frame: (box entry, class)}
    parts = []                                     # one part per (track, id it has): [first frame, id, track id, frames]
    for i, t in by_id.items():
        seg: dict[int, list] = {}
        for fr in t["frames"]:
            seg.setdefault(label(i, fr["frame"]), []).append(fr)
        parts += [[frs[0]["frame"], l, i, frs] for l, frs in seg.items()]
    for _, l, i, frs in sorted(parts, key=lambda p: (p[0], p[2])):
        if l in out and not out[l].keys().isdisjoint(f["frame"] for f in frs):   # two boxes with one id in a frame
            l, next_id = next_id, next_id + 1
            n["collisions"] += 1
        out.setdefault(l, {}).update({f["frame"]: (f, by_id[i]["class"]) for f in frs})

    res = []
    for l, d in sorted(out.items()):
        fr = [d[f][0] for f in sorted(d)]
        cls = [d[f][1] for f in d]
        b = np.array([f["box"] for f in fr])
        ctr = (b[:, :2] + b[:, 2:]) / 2
        res.append({"id": l, "class": max(set(cls), key=cls.count), "first_frame": fr[0]["frame"], "last_frame": fr[-1]["frame"],
                    "first_t": fr[0]["t"], "last_t": fr[-1]["t"], "frames_seen": len(fr),
                    "travel_px": round(float(np.linalg.norm(ctr.max(0) - ctr.min(0))), 1), "frames": fr})
    return res, n
