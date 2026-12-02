"""Does detection on 2x2 overlapping tiles find more people than detection on the full frame?

For sampled frames: person boxes from the full frame, and from 4 tiles (+ the full frame) merged in frame
coordinates. A tile box that touches an inner tile edge is dropped (the object is cut; the next tile or the
full frame has it whole), then NMS over all boxes. Prints counts per score threshold and writes one image per
video: full-frame boxes green, boxes that only the tiles found red.

usage (from models/): python ../scratch/tile_probe.py VIDEO X0 Y0 X1 Y1 OUT.jpg [--frames 600 3000 ...] [--classes 0]
"""
import argparse

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou, nms
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("crop", type=int, nargs=4); ap.add_argument("out")
ap.add_argument("--frames", type=int, nargs="+", default=[600, 3000, 6000, 9000, 12000, 15000])
ap.add_argument("--classes", type=int, nargs="+", default=[0])
ap.add_argument("--overlap", type=float, default=0.2)
ap.add_argument("--centre", action="store_true", help="a 5th tile in the middle, over the seams of the 4")
a = ap.parse_args()
m = YOLO("yolo26m.pt")
x0, y0, x1, y1 = a.crop
TH = (0.2, 0.35, 0.5, 0.6)


def detect(imgs):
    rs = m.predict(imgs, imgsz=1280, conf=0.1, classes=a.classes, verbose=False, max_det=300)
    return [torch.cat([r.boxes.xyxy, r.boxes.conf[:, None]], 1).float().cpu() for r in rs]


cap = cv2.VideoCapture(a.video)
tot = {"full": np.zeros(len(TH), int), "tiles": np.zeros(len(TH), int)}
n = 0   # frames that were read
for f in a.frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        print(f"frame {f}: not read")
        continue
    img = img[y0:y1, x0:x1]
    H, W = img.shape[:2]
    tw, th = int(W / 2 * (1 + a.overlap)), int(H / 2 * (1 + a.overlap))
    tiles = [(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]
    if a.centre:
        tiles.append(((W - tw) // 2, (H - th) // 2))
    full, *parts = detect([img] + [img[ty:ty + th, tx:tx + tw] for tx, ty in tiles])
    keep = [full]
    for (tx, ty), d in zip(tiles, parts):
        inner = ((d[:, 0] < 2) & (tx > 0)) | ((d[:, 1] < 2) & (ty > 0)) | ((d[:, 2] > tw - 2) & (tx + tw < W)) | ((d[:, 3] > th - 2) & (ty + th < H))
        d = d[~inner].clone()
        d[:, [0, 2]] += tx
        d[:, [1, 3]] += ty
        keep.append(d)
    allb = torch.cat(keep)
    allb = allb[nms(allb[:, :4], allb[:, 4], 0.6)]
    tot["full"] += [(full[:, 4] >= t).sum().item() for t in TH]
    tot["tiles"] += [(allb[:, 4] >= t).sum().item() for t in TH]
    if n == 0:
        f35, a35 = full[full[:, 4] >= 0.35], allb[allb[:, 4] >= 0.35]
        new = a35[(box_iou(a35[:, :4], f35[:, :4]).max(1).values < 0.5)] if len(f35) else a35
        for b in f35:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
        for b in new:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
        cv2.imwrite(a.out, img)
        print(f"frame {f}: full {len(f35)} boxes >= 0.35, tiles add {len(new)} (red)")
    n += 1
print("score >=", TH)
for k, v in tot.items():
    print(f"{k:6s}", v.tolist(), f"over {n} frames")
