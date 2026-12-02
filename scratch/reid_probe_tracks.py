"""Appearance on footage without ground truth: short isolated walks of a track are the stand-in identities.

A box is "isolated" when its IoU with every other track box of the frame is < 0.1 (a clean crop of one person).
positive  = one track id at frame t and t + gap, isolated in every frame between (no crossing = no swap).
negative  = that track at t against another track at t + gap, both present at t + gap (two different people),
            the other also isolated. "near" = the other is closer than 2 box heights (the people a swap goes to).
"walk"    = the positive moved by more than 0.3 box heights (seated people give trivially equal crops).
Printed per model and gap: AUC and the share of negatives rejected by the threshold that rejects 0.2 / 1 / 5 %
of the positives. With --ids: per track, the largest distance between consecutive isolated samples and its time.

usage (repo root): python -I scratch/reid_probe_tracks.py VIDEO TRACKS.json --device 0 [--models ...] [--ids 5 9]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).parent))   # -I keeps the script folder off sys.path
from reid_probe import auc, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("tracks")
    ap.add_argument("--device", default="0")
    ap.add_argument("--models", nargs="+", default=["resnet18_256", "osnet_ain_x0_25", "osnet_ain_x1_0"])
    ap.add_argument("--gaps", type=int, nargs="+", default=[15, 30, 60, 150])
    ap.add_argument("--step", type=int, default=15, help="sample every N frames")
    ap.add_argument("--min-h", type=float, default=48)
    ap.add_argument("--ids", type=int, nargs="*", default=[])
    a = ap.parse_args()
    dev = torch.device("cuda", int(a.device)) if a.device.isdigit() else torch.device(a.device)
    assert all(g % a.step == 0 for g in a.gaps), "gaps must be multiples of --step"

    data = json.loads(Path(a.tracks).read_text())
    fps = data["fps"]
    frames: dict[int, list] = {}   # frame -> [(id, box)]
    for t in data["tracks"]:
        for f in t["frames"]:
            frames.setdefault(f["frame"], []).append((t["id"], f["box"]))
    box, iso = {}, {}              # (id, frame) -> box / isolated
    for f, rows in frames.items():
        b = torch.tensor([r[1] for r in rows], dtype=torch.float32)
        m = box_iou(b, b).fill_diagonal_(0).max(1).values < 0.1
        for (i, bb), ok in zip(rows, m.tolist()):
            box[(i, f)], iso[(i, f)] = bb, ok
    sampled = [f for f in sorted(frames) if f % a.step == 0]
    want = {f: [(i, b) for i, b in frames[f] if iso[(i, f)] and b[3] - b[1] >= a.min_h] for f in sampled}
    print(f"{len(sampled)} sampled frames, {sum(map(len, want.values()))} isolated boxes of {sum(len(frames[f]) for f in sampled)}", flush=True)

    def clean(i, t, g):   # the track is isolated in every frame of [t, t+g] where it has a box, and has most of them
        fl = [iso.get((i, f)) for f in range(t, t + g + 1)]
        return None not in (fl[0], fl[-1]) and all(x for x in fl if x is not None) and sum(x is not None for x in fl) >= 0.8 * len(fl)

    for name in a.models:
        enc = build(name, dev)
        emb = {}   # (id, frame) -> embedding
        cap, at = cv2.VideoCapture(a.video), -1
        for f in sampled:
            while at < f:
                ok = cap.grab(); at += 1
                assert ok, f"video ends at frame {at}"
            if not want[f]:
                continue
            img = torch.from_numpy(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].to(dev)
            b = torch.tensor([r[1] for r in want[f]], dtype=torch.float32, device=dev)
            e = enc(img, b, torch.zeros(len(b), dtype=torch.long, device=dev)).float().cpu()
            for (i, _), v in zip(want[f], e):
                emb[(i, f)] = v
        for g in a.gaps:
            pos, walk, neg, near = [], [], [], []
            for (i, t), e in emb.items():
                if (i, t + g) not in emb or not clean(i, t, g):
                    continue
                b0, b1 = box[(i, t)], box[(i, t + g)]
                h = b0[3] - b0[1]
                c0 = np.array([(b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2])
                moved = np.hypot(*(np.array([(b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2]) - c0)) > 0.3 * h
                pos.append(1 - float(e @ emb[(i, t + g)])); walk.append(moved)
                for j, bj in want[t + g]:
                    if j != i and (j, t + g) in emb:
                        neg.append(1 - float(e @ emb[(j, t + g)]))
                        near.append(np.hypot((bj[0] + bj[2]) / 2 - c0[0], (bj[1] + bj[3]) / 2 - c0[1]) < 2 * h)
            pos, walk, neg, near = np.array(pos), np.array(walk, bool), np.array(neg), np.array(near, bool)
            for tag, p, n in (("all / all", pos, neg), ("walk / all", pos[walk], neg), ("walk / near", pos[walk], neg[near])):
                if len(p) < 50 or len(n) < 50:
                    print(f"{name:15s} gap {g:3d} {tag:11s}: too few pairs ({len(p)} / {len(n)})"); continue
                row = [f"T@{q}%={np.quantile(p, 1 - q / 100):.3f} rejects {100 * (n > np.quantile(p, 1 - q / 100)).mean():.0f}%" for q in (0.2, 1, 5)]
                print(f"{name:15s} gap {g:3d} {tag:11s}: pos {len(p):6d} neg {len(n):7d} AUC {auc(p, n):.4f} | " + " | ".join(row), flush=True)
        for i in a.ids:
            fs = sorted(f for (j, f) in emb if j == i)
            if len(fs) < 2:
                print(f"{name:15s} id {i}: fewer than 2 isolated samples"); continue
            d = np.array([1 - float(emb[(i, x)] @ emb[(i, y)]) for x, y in zip(fs, fs[1:])])
            k = int(d.argmax())
            print(f"{name:15s} id {i:5d}: {len(fs):4d} isolated samples, max step distance {d.max():.3f} at {fs[k] / fps:.1f}-{fs[k + 1] / fps:.1f} s, median {np.median(d):.3f}", flush=True)


if __name__ == "__main__":
    main()
