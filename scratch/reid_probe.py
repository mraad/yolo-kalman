"""Can an appearance embedding veto a wrong IoU match? Measured on MOT17 val ground truth (no tracker).

For each ground-truth person a at frame t (visibility >= --vis) and a later frame t + gap:
  positive  = distance(a at t, a at t+gap)
  negative  = distance(a at t, b at t+gap) for another person b whose box at t+gap overlaps a's box at t
              (IoU > 0.2): the detections an IoU tracker can confuse with a.
A veto at threshold T rejects a match with distance > T. Printed: AUC, and the share of negatives rejected
when T rejects 1% / 2% / 5% of the positives. Higher is better.

usage: python -I scratch/reid_probe.py --root data/mot17/mot17/val --device 0 [--models resnet18 dinov2s ...]
"""
import argparse
import configparser
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, roi_align

from yolo_kalman.reid import AppearanceEncoder


class HFEncoder:
    """A transformers vision backbone on RoI crops: CLS token (or mean of the patch tokens)."""

    def __init__(self, name, device, crop_hw, pool):
        from transformers import AutoModel

        self.m = AutoModel.from_pretrained(name).eval().half().to(device)
        self.crop_hw, self.pool, self.device = crop_hw, pool, device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1).half()
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1).half()

    @torch.no_grad()
    def __call__(self, frames, boxes, idx):
        rois = torch.cat([idx[:, None].to(boxes.dtype), boxes], 1)
        x = roi_align(frames.half(), rois.half(), self.crop_hw, 1.0, 2, True)
        h = self.m(pixel_values=((x / 255) - self.mean) / self.std).last_hidden_state
        f = h[:, 0] if self.pool == "cls" else h[:, 1:].mean(1)
        return F.normalize(f.float(), dim=1)


class OSNetEncoder:
    """OSNet-AIN (Torchreid, MIT) trained on person re-ID data: 256x128 crops -> 512-d."""

    def __init__(self, name, device, src_dir, weights):
        import importlib.util

        spec = importlib.util.spec_from_file_location("osnet_ain", Path(src_dir) / "osnet_ain.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        self.m = getattr(mod, name)(num_classes=1, pretrained=False)
        missing, extra = self.m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
        assert all(k.startswith("classifier") for k in missing) and not extra, (missing, extra)
        self.m = self.m.eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames, boxes, idx):   # float32: instance norm in FP16 was not checked
        rois = torch.cat([idx[:, None].to(boxes.dtype), boxes], 1)
        x = roi_align(frames.float(), rois, (256, 128), 1.0, 2, True)
        return F.normalize(self.m(((x / 255) - self.mean) / self.std), dim=1)


def build(name, device):
    if name.startswith("osnet"):
        return OSNetEncoder(name, device, "../osnet/src", f"../osnet/weights/{name}.pt")
    if name == "resnet18":
        return AppearanceEncoder(device=device)
    if name == "resnet18_256":
        return AppearanceEncoder(device=device, crop_hw=(256, 128))
    size, pool = name.split("_")[0], (name.split("_") + ["cls"])[1]
    hub = {"dinov2s": "facebook/dinov2-small", "dinov2b": "facebook/dinov2-base"}[size]
    return HFEncoder(hub, device, (224, 112), pool)


def load_gt(seq, vis):
    g = np.loadtxt(seq / "gt" / "gt.txt", delimiter=",")
    g = g[(g[:, 6] == 1) & (g[:, 7] == 1) & (g[:, 8] >= vis)]
    c = configparser.ConfigParser(); c.read(seq / "seqinfo.ini")
    return g, sorted((seq / c["Sequence"]["imDir"]).glob("*" + c["Sequence"]["imExt"]))


def auc(pos, neg):
    """P(pos < neg) + P(pos == neg) / 2."""
    s = np.sort(pos)
    return (np.searchsorted(s, neg, "left").sum() + np.searchsorted(s, neg, "right").sum()) / (2 * len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mot17/mot17/val")
    ap.add_argument("--device", default="0")
    ap.add_argument("--models", nargs="+", default=["resnet18"], help="dinov2* need the transformers package, osnet_* need ../osnet")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 15, 30])
    ap.add_argument("--vis", type=float, default=0.3)
    ap.add_argument("--window", type=int, default=0, help="also compare means over K frames: the K frames up to t against the "
                    "K frames from t + gap (the track before and after a crossing)")
    ap.add_argument("--neg-iou", type=float, default=0.2, help="-1: every other person of the frame is a negative")
    a = ap.parse_args()
    dev = torch.device("cuda", int(a.device)) if a.device.isdigit() else torch.device(a.device)
    seqs = sorted(p for p in Path(a.root).iterdir() if p.name.endswith("-FRCNN"))
    for name in a.models:
        enc = build(name, dev)
        res = {g: ([], []) for g in a.gaps}
        wres = {g: ([], []) for g in a.gaps}
        for seq in seqs:
            gt, files = load_gt(seq, a.vis)
            first = int(files[0].stem)   # the frame number of the first image, also if no kept box is on it
            per = {}   # frame -> (ids, boxes xyxy, emb)
            for t in sorted(set(gt[:, 0].astype(int))):
                r = gt[gt[:, 0] == t]
                b = torch.tensor(np.c_[r[:, 2:4], r[:, 2:4] + r[:, 4:6]], dtype=torch.float32, device=dev)
                img = cv2.cvtColor(cv2.imread(str(files[t - first])), cv2.COLOR_BGR2RGB)
                f = torch.from_numpy(img).permute(2, 0, 1)[None].to(dev)
                per[t] = (r[:, 1].astype(int), b, enc(f, b, torch.zeros(len(b), dtype=torch.long, device=dev)))
            if a.window:
                K, of = a.window, {}   # id -> {frame: (emb, box)}
                for t, (ids, b, e) in per.items():
                    ec, bc = e.cpu(), b.cpu()
                    for i, pid in enumerate(ids):
                        of.setdefault(int(pid), {})[t] = (ec[i], bc[i])

                def wmean(pid, t0):
                    v = [of[pid][t][0] for t in range(t0, t0 + K) if t in of[pid]]
                    return F.normalize(torch.stack(v).mean(0), dim=0) if len(v) >= max(1, K // 2) else None

                for g in a.gaps:
                    for pid, tr in of.items():
                        for t in sorted(tr)[::5]:
                            pre = wmean(pid, t - K + 1)
                            if pre is None or t + g not in per:
                                continue
                            post = wmean(pid, t + g)
                            if post is not None:
                                wres[g][0].append(1 - float(pre @ post))
                            ids2, b2, _ = per[t + g]
                            for j in (box_iou(tr[t][1][None], b2.cpu())[0] > a.neg_iou).nonzero()[:, 0].tolist():
                                m = wmean(int(ids2[j]), t + g) if int(ids2[j]) != pid else None
                                if m is not None:
                                    wres[g][1].append(1 - float(pre @ m))
            for g in a.gaps:
                for t, (ids, b, e) in per.items():
                    if t + g not in per:
                        continue
                    ids2, b2, e2 = per[t + g]
                    d = (1 - e @ e2.T).cpu().numpy()
                    same = ids[:, None] == ids2[None, :]
                    near = (box_iou(b, b2) > a.neg_iou).cpu().numpy()
                    res[g][0].append(d[same]); res[g][1].append(d[~same & near])
        for g, (p, n) in res.items():
            p, n = (np.concatenate(v) if v else np.empty(0) for v in (p, n))
            if not len(p) or not len(n):
                print(f"{name:14s} gap {g:3d}: no pairs", flush=True)
                continue
            row = [f"T@{q}%pos={np.quantile(p, 1 - q / 100):.3f} rejects {100 * (n > np.quantile(p, 1 - q / 100)).mean():.0f}% neg"
                   for q in (1, 2, 5)]
            print(f"{name:14s} gap {g:3d}: pos {len(p)} neg {len(n)} AUC {auc(p, n):.3f} | " + " | ".join(row), flush=True)
        for g, (p, n) in wres.items():
            if p and n:
                p, n = np.array(p), np.array(n)
                row = [f"T@{q}%pos={np.quantile(p, 1 - q / 100):.3f} rejects {100 * (n > np.quantile(p, 1 - q / 100)).mean():.0f}% neg"
                       for q in (0.2, 1, 5)]
                print(f"{name:14s} WINDOW {a.window} gap {g:3d}: pos {len(p)} neg {len(n)} AUC {auc(p, n):.3f} | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
