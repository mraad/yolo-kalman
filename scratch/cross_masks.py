"""Do masks keep two tracked objects apart where their boxes cross? A try before any pipeline change.

For every pair of tracks whose boxes overlap (IoU > --iou) for a while: start a mask tracker (EfficientTAM, from the
TrackAnything project) on both boxes at the last frame before the overlap where they are apart, run it over a window
round the pair until they are apart again (or 30 frames after the overlap), and compare: is each track box still on
its own mask? State of each track at the end of the window:
  own      on its own mask                 other    on the other track's mask
  off      on neither mask, its own mask is somewhere else (the box went to a third object)
  gone     the track ended                 unknown  masks empty or merged, or no clear vote
Verdict (for reading only): agree / swap (both other) / takeover (other + gone) / onto_other / off / unclear.
Each event also has mask checks for scripts/track_repair.py: inside (share of the first mask inside its prompt box),
fill (share of the prompt box that the mask fills), iou0 (IoU of the first mask's box and the prompt box), growth
(largest mask area / first mask area), claimed (at the end another track's box is on this mask: the mask is an
object that the detector sees, not luggage or floor).
Writes <out>/events_<shard>.json and one strip per event that is not "agree" (plus every 10th "agree"):
mask A green, mask B magenta, track boxes in the same colours. Shards are time slices. Only the frames of the
crossings in work are in memory.

usage (from the TrackAnything folder, its venv): python ../yolo-kalman/scratch/cross_masks.py VIDEO TRACKS.json --out DIR
       [--max-frame N] [--shard I N] [--ids 31 944]
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

torch.set_num_threads(8)   # 8 shards on one host: the default (all cores each) made the event search crawl
sys.path.insert(0, os.getcwd())
import live  # noqa: E402

GREEN, MAGENTA = (60, 220, 60), (220, 60, 220)


def iou(a, b):
    if a is None or b is None:
        return 0.0
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def per_frame(tb):
    per = {}
    for i, fr in tb.items():
        for f, b in fr.items():
            per.setdefault(f, []).append((i, b))
    return per


def find_events(tb, per, max_frame, thr, max_len, skipped):
    over = {}
    for f, rows in per.items():
        if len(rows) > 1:
            ids = [r[0] for r in rows]
            b = torch.tensor([r[1] for r in rows], dtype=torch.float32)
            for x, y in (box_iou(b, b).triu(1) > thr).nonzero().tolist():
                over.setdefault((min(ids[x], ids[y]), max(ids[x], ids[y])), []).append(f)
    def static(i):   # the track never moves by its own height: a seated or standing person, a parked vehicle
        b = np.array(list(tb[i].values()))
        c = (b[:, :2] + b[:, 2:]) / 2
        return np.hypot(*(c.max(0) - c.min(0))) < np.median(b[:, 3] - b[:, 1])

    still = {i: static(i) for i in tb}
    events = []
    for (x, y), fs in sorted(over.items()):
        if still[x] and still[y]:
            skipped["both never move"] += len(fs) > 0
            continue
        fs.sort()
        groups = [[fs[0]]]
        for f in fs[1:]:
            groups[-1].append(f) if f - groups[-1][-1] <= 15 else groups.append([f])
        both = lambda f: f in tb[x] and f in tb[y]  # noqa: E731
        apart = lambda f: both(f) and iou(tb[x][f], tb[y][f]) < 0.05  # noqa: E731
        for g in groups:
            s, e = g[0], min(g[-1], g[0] + max_len)
            # the prompt frame: the last one where they are apart; if none, the least overlap just before; if one of
            # them starts inside the overlap, its first frame (scripts/track_repair.py can leave these out by p_iou)
            p = next((f for f in range(s - 1, s - 46, -1) if apart(f)), None)
            if p is None:
                p = min((f for f in range(s - 15, s) if both(f)), key=lambda f: iou(tb[x][f], tb[y][f]), default=s)
            if iou(tb[x][p], tb[y][p]) > 0.3:
                skipped["no frame before the overlap where they overlap less than 0.3"] += 1
                continue
            q = next((f for f in range(e + 1, e + 46) if apart(f)), None)
            if q is None:   # one track ended, or they stay close
                q = max((f for f in range(e + 1, e + 31) if f in tb[x] or f in tb[y]), default=None)
            if q is None or q >= max_frame:
                skipped["no frame after the overlap"] += 1
                continue
            events.append((x, y, s, e, p, q))
    return events


def run(tracker, frames, tb, per, ev, dev):
    x, y, s, e, p, q = ev
    B = np.array([tb[i][f] for i in (x, y) for f in range(p, q + 1) if f in tb[i]])
    H, W = frames[p].shape[:2]
    boxarea = lambda b: max((b[2] - b[0]) * (b[3] - b[1]), 1.0)  # noqa: E731
    pw, ph = 0.2 * (B[:, 2].max() - B[:, 0].min()), 0.2 * (B[:, 3].max() - B[:, 1].min())
    wx0, wy0 = int(max(0, B[:, 0].min() - pw)), int(max(0, B[:, 1].min() - ph))
    wx1, wy1 = int(min(W, B[:, 2].max() + pw)), int(min(H, B[:, 3].max() + ph))
    w, h = wx1 - wx0, wy1 - wy0
    norm = lambda b: [(b[0] - wx0) / w, (b[1] - wy0) / h, (b[2] - wx0) / w, (b[3] - wy0) / h]  # noqa: E731
    tracker.set_prompt(None)
    tracker.add_boxes([("a", 1.0, norm(tb[x][p])), ("b", 1.0, norm(tb[y][p]))], False)
    show = set(np.linspace(p, q, 7).round().astype(int).tolist())
    votes, cells, merged, checks, area0, claims = {x: [], y: []}, [], 0, {}, [1, 1], {x: [], y: []}
    for f in range(p, q + 1):
        bgr = frames[f][wy0:wy1, wx0:wx1]
        logits = tracker.step(torch.from_numpy(bgr).to(dev).flip(-1).permute(2, 0, 1).contiguous())
        m = torch.nn.functional.interpolate(logits[:, None].float(), (h, w), mode="bilinear", align_corners=False)[:, 0] > 0
        mb = []
        for k in range(2):
            ys, xs = m[k].nonzero(as_tuple=True)
            mb.append(None if len(xs) < 20 else [xs.min().item() + wx0, ys.min().item() + wy0, xs.max().item() + 1 + wx0, ys.max().item() + 1 + wy0])
        merged = merged + 1 if iou(mb[0], mb[1]) > 0.7 else 0
        area = m.flatten(1).sum(1).tolist()
        if f == p:   # is the first mask the object of its prompt box?
            for k, i in enumerate((x, y)):
                b = [int(v) for v in (tb[i][p][0] - wx0, tb[i][p][1] - wy0, tb[i][p][2] - wx0, tb[i][p][3] - wy0)]
                ins = int(m[k, max(b[1], 0):b[3], max(b[0], 0):b[2]].sum())
                checks[str(i)] = dict(inside=round(ins / max(area[k], 1), 3), fill=round(ins / boxarea(tb[i][p]), 3),
                                      iou0=round(iou(tb[i][p], mb[k]), 3), growth=1.0)
            area0 = [max(v, 1) for v in area]
        for k, i in enumerate((x, y)):
            checks[str(i)]["growth"] = round(max(checks[str(i)]["growth"], area[k] / area0[k]), 2)
            if f > q - 10 and mb[k] is not None:
                claims[i].append(any(z != i and iou(bz, mb[k]) >= 0.5 for z, bz in per.get(f, [])))
            if f in tb[i]:
                own, other = iou(tb[i][f], mb[k]), iou(tb[i][f], mb[1 - k])
                vote = 1 if own - other > 0.15 else -1 if other - own > 0.15 else 0
                votes[i].append((f, vote, mb[k] is not None and own < 0.1 and other < 0.1))
        if f in show:
            img = bgr.copy()
            mm = m.cpu().numpy()
            for k, c in enumerate((GREEN, MAGENTA)):
                img[mm[k]] = (0.55 * img[mm[k]] + 0.45 * np.array(c)).astype(np.uint8)
            for i, c in ((x, GREEN), (y, MAGENTA)):
                if f in tb[i]:
                    b = tb[i][f]
                    cv2.rectangle(img, (int(b[0] - wx0), int(b[1] - wy0)), (int(b[2] - wx0), int(b[3] - wy0)), c, 2)
            r = 260 / img.shape[0]
            img = cv2.resize(img, (max(1, int(img.shape[1] * r)), 260))
            cv2.putText(img, f"f{f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cells.append(img)
    tracker.set_prompt(None)

    def final(i):   # from the last 5 votes of the track in the last 10 frames
        v = [(s_, off) for f, s_, off in votes[i] if f > q - 10][-5:]
        if not v:
            return "gone"
        sign = int(np.sign(sum(s_ for s_, _ in v)))
        if merged >= 5:
            return "unknown"
        return "own" if sign > 0 else "other" if sign < 0 else "off" if sum(off for _, off in v) > len(v) / 2 else "unknown"

    for i in (x, y):
        checks[str(i)]["claimed"] = sum(claims[i][-5:]) > len(claims[i][-5:]) / 2
    state = {x: final(x), y: final(y)}
    switch = {}
    for i, v in state.items():
        if v in ("other", "off"):   # the first frame after the last vote for its own mask where it is on the other / off
            last_own = max((f for f, s_, _ in votes[i] if s_ == 1), default=p)
            f = next((f for f, s_, off in votes[i] if f > last_own and (s_ == -1 if v == "other" else off)), None)
            if f is None:   # its last vote is for its own mask: the box came back, there is no frame where it left
                state[i] = "unknown"
            else:
                switch[i] = f
    st = sorted(state.values())
    verdict = ("swap" if st == ["other", "other"] else "takeover" if st == ["gone", "other"] else "onto_other" if "other" in st
               else "off" if "off" in st else "agree" if "own" in st else "unclear")
    return dict(a=x, b=y, s=s, e=e, p=p, q=q, p_iou=round(iou(tb[x][p], tb[y][p]), 3), verdict=verdict, final={str(k): v for k, v in state.items()},
                switch={str(k): v for k, v in switch.items()}, checks=checks), cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("tracks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frame", type=int, help="default: all frames of the tracks file")
    ap.add_argument("--iou", type=float, default=0.15)
    ap.add_argument("--max-len", type=int, default=150)
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--ids", type=int, nargs="*", default=[], help="only the crossings of these track ids")
    a = ap.parse_args()
    out = Path(a.out); (out / "strips").mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(a.tracks).read_text())
    max_frame = a.max_frame or data["frame_count"]
    tb = {t["id"]: {f["frame"]: f["box"] for f in t["frames"] if f["frame"] < max_frame} for t in data["tracks"]}
    tb = {k: v for k, v in tb.items() if v}
    skipped = Counter()
    per = per_frame(tb)
    events = sorted(find_events(tb, per, max_frame, a.iou, a.max_len, skipped), key=lambda ev: ev[4])
    i, n = a.shard
    mine = events[len(events) * i // n:len(events) * (i + 1) // n]   # a time slice
    mine = [ev for ev in mine if not a.ids or ev[0] in a.ids or ev[1] in a.ids]
    print(f"{len(tb)} tracks, {len(events)} events ({len(mine)} in this shard), skipped {dict(skipped)}", flush=True)
    if not mine:
        (out / f"events_{i}.json").write_text("[]")
        return
    cap, frames, at = cv2.VideoCapture(a.video), {}, -1   # frame -> image, for the crossings in work only
    tracker = live.load("etam-s")
    res, n = [], Counter()
    for k, ev in enumerate(mine):   # in the order of their first frame p: frames before p are not necessary again
        for f in [f for f in frames if f < ev[4]]:
            del frames[f]
        while at < ev[5]:
            assert cap.grab(), f"video ends at frame {at + 1}"
            at += 1
            if at >= ev[4]:
                frames[at] = cap.retrieve()[1]
        r, cells = run(tracker, frames, tb, per, ev, "cuda")
        res.append(r); n[r["verdict"]] += 1
        if r["verdict"] != "agree" or n["agree"] % 10 == 1:
            strip = np.hstack(cells)
            cv2.putText(strip, f"{r['verdict']}: id {r['a']} green, id {r['b']} magenta, overlap f{r['s']}-{r['e']}", (4, 252),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imwrite(str(out / "strips" / f"{r['verdict']}_{r['a']}_{r['b']}_{r['s']}.jpg"), strip)
        if k % 50 == 0:
            print(k, dict(n), flush=True)
    (out / f"events_{a.shard[0]}.json").write_text(json.dumps(res))
    print("done", dict(n), flush=True)


if __name__ == "__main__":
    main()
