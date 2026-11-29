"""MOT17 val (half split, roboflow `trackers download mot17 --split val`) with our detector + re-ID + tracker.

Runs without NVDEC/TensorRT (JPEG frames, TorchYolo, any torch device), so it also runs on a Mac (mps).
  detect: YOLO person boxes + ResNet-18 embeddings per frame, cached to <out>/dets/<seq>.npz
  track:  replay cached detections through tracker variants (all sequences as parallel streams) and
          roboflow trackers baselines; score with trackers.eval (TrackEval parity, MOT17 class config)

usage: python -I scratch/eval_mot17.py --root data/mot17/mot17/val --device mps [--skip-detect]
       python -I scratch/eval_mot17.py --out results/mot17_1280 --render MOT17-09-FRCNN [--variant 'lib ByteTrack']
"""
import argparse
import configparser
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from yolo_kalman.detector import TorchYolo
from yolo_kalman.preprocess import letterbox_into
from yolo_kalman.reid import AppearanceEncoder
from yolo_kalman.tracker import MultiStreamTracker, TrackerConfig

ROOT = Path(__file__).resolve().parents[1]
REID_MIN_SCORE = 0.5  # PipelineConfig.reid_min_score


def seqinfo(d):
    c = configparser.ConfigParser()
    c.read(d / "seqinfo.ini")
    s = c["Sequence"]
    return float(s["frameRate"]), int(s["seqLength"]), sorted((d / s["imDir"]).glob("*" + s["imExt"]))


def detect(seqs, out, device, weights, imgsz, chunk=16):
    det = TorchYolo(weights, device=device, imgsz=imgsz, conf=0.1, iou=0.6, max_det=150, classes=[0])
    enc = AppearanceEncoder(device=device)
    for d in seqs:
        _, _, files = seqinfo(d)
        B, S, E, F = [], [], [], []
        for i in range(0, len(files), chunk):
            imgs = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files[i:i + chunk]]
            f = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous().to(device)
            x = torch.empty(f.shape[0], 3, *det.input_hw, dtype=torch.float16, device=device)
            r, (top, left) = letterbox_into(x, f)
            dd = det(x)
            h, w = f.shape[-2:]
            off = torch.tensor([left, top, left, top], device=device, dtype=torch.float32)
            boxes = ((dd.boxes - off) / r).clamp(min=0)
            boxes = torch.minimum(boxes, torch.tensor([w, h, w, h], device=device, dtype=torch.float32))
            wh = boxes[..., 2:] - boxes[..., :2]
            valid = dd.valid & (wh[..., 0] * wh[..., 1] >= TrackerConfig.min_box_area)
            emb = torch.zeros(*valid.shape, enc.dim, device=device)
            ti, ki = (valid & (dd.scores >= REID_MIN_SCORE)).nonzero(as_tuple=True)
            if len(ti):
                emb[ti, ki] = enc(f, boxes[ti, ki], ti)
            for t in range(f.shape[0]):
                v = valid[t]
                B.append(boxes[t][v].cpu().numpy()); S.append(dd.scores[t][v].cpu().numpy())
                E.append(emb[t][v].half().cpu().numpy()); F.append(np.full(int(v.sum()), i + t))
        np.savez_compressed(out / f"{d.name}.npz", boxes=np.concatenate(B), scores=np.concatenate(S),
                            emb=np.concatenate(E), frame=np.concatenate(F))
        print(f"[detect] {d.name}: {len(files)} frames, {sum(map(len, S))} boxes", flush=True)


def load_dets(path, n):
    z = np.load(path)
    idx = [np.flatnonzero(z["frame"] == t) for t in range(n)]
    return [(z["boxes"][i], z["scores"][i], z["emb"][i].astype(np.float32)) for i in idx]


def write_mot(path, frames):
    with open(path, "w") as f:
        for t, (ids, boxes) in enumerate(frames, 1):
            for i, b in zip(ids, boxes):
                f.write(f"{t},{int(i) + 1},{b[0]:.2f},{b[1]:.2f},{b[2] - b[0]:.2f},{b[3] - b[1]:.2f},1,-1,-1,-1\n")


def run_ours(dets, fps, cfg, use_emb):
    S, T = len(dets), max(map(len, dets))
    trk = MultiStreamTracker(S, fps, cfg, device="cpu", emb_dim=512)
    outs = [[] for _ in range(S)]
    for t in range(T):
        active = np.array([t < len(d) for d in dets])
        N = max(1, max(len(dets[s][t][1]) for s in range(S) if active[s]))
        B = np.zeros((S, N, 4), np.float32); Sc = np.zeros((S, N), np.float32)
        V = np.zeros((S, N), bool); E = np.zeros((S, N, 512), np.float32)
        for s in np.flatnonzero(active):
            b, sc, e = dets[s][t]
            B[s, :len(sc)], Sc[s, :len(sc)], V[s, :len(sc)], E[s, :len(sc)] = b, sc, True, e
        res = trk.step(torch.from_numpy(B), torch.from_numpy(Sc), torch.zeros(S, N, dtype=torch.int64),
                       torch.from_numpy(V), torch.from_numpy(E) if use_emb else None, active=active)
        for s in np.flatnonzero(active):
            outs[s].append((res[s].ids, res[s].boxes))
    return outs


def run_lib(dets, fps, name):
    import supervision as sv
    import trackers

    outs = []
    for d, f in zip(dets, fps):
        trk = getattr(trackers, name)(frame_rate=f, **({"enable_cmc": False} if name in ("BoTSORTTracker", "McByteTracker") else {}))
        o = []
        for b, s, _ in d:
            r = trk.update(sv.Detections(xyxy=b.astype(np.float64), confidence=s, class_id=np.zeros(len(s), int)))
            k = r.tracker_id >= 0 if len(r) else np.zeros(0, bool)
            o.append((r.tracker_id[k], r.xyxy[k]) if len(r) else (np.zeros(0, int), np.zeros((0, 4))))
        outs.append(o)
    return outs


def render(seq_dir, mot_txt, out_mp4):
    from yolo_kalman.overlay import OverlayWriter
    fps, n, files = seqinfo(seq_dir)
    rows = np.loadtxt(mot_txt, delimiter=",", ndmin=2)
    img = cv2.imread(str(files[0]))
    ow = OverlayWriter(out_mp4, fps, img.shape[:2], names={0: "person"})
    for t, f in enumerate(files, 1):
        r = rows[rows[:, 0] == t]
        b = r[:, 2:6].copy(); b[:, 2:] += b[:, :2]
        ow.write(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), r[:, 1].astype(int), b, r[:, 6], np.zeros(len(r), int))
    ow.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mot17/mot17/val")
    ap.add_argument("--out", default="results/mot17")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--weights", default="models/yolo26m.pt")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[384, 640])
    ap.add_argument("--skip-detect", action="store_true")
    ap.add_argument("--render", metavar="SEQ", help="only draw <out>/tracks/<variant>/SEQ.txt to <out>/SEQ_<variant>.mp4")
    ap.add_argument("--variant", default="ours")
    a = ap.parse_args()
    a.device = int(a.device) if a.device.isdigit() else a.device  # "0" = CUDA device 0 (torch.device("0") is invalid)
    if a.render:
        v = a.variant.replace(" ", "_")
        out_mp4 = Path(a.out) / f"{a.render}_{v}.mp4"
        render(Path(a.root) / a.render, Path(a.out) / "tracks" / v / f"{a.render}.txt", out_mp4)
        print(out_mp4)
        return
    from trackers.eval.evaluate import evaluate_mot_sequences

    root, out = Path(a.root), Path(a.out)
    seqs = sorted(p for p in root.iterdir() if p.name.endswith("-FRCNN"))  # frames + gt live in the FRCNN copies
    (out / "dets").mkdir(parents=True, exist_ok=True)
    if not a.skip_detect:
        detect(seqs, out / "dets", a.device, a.weights, tuple(a.imgsz))
    info = [seqinfo(d) for d in seqs]
    fps = [i[0] for i in info]
    dets = [load_dets(out / "dets" / f"{d.name}.npz", i[1]) for d, i in zip(seqs, info)]
    seqmap = out / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(d.name for d in seqs) + "\n")
    base = dict(assign="lapjv", compile=False, cuda_graph=False)
    variants = {
        "ours": lambda: run_ours(dets, fps, TrackerConfig(**base), True),
        "ours no-reid": lambda: run_ours(dets, fps, TrackerConfig(**base, use_appearance=False), False),
        "ours ByteTrack-like": lambda: run_ours(dets, fps, TrackerConfig(
            **base, use_appearance=False, use_oru=False, ocm_weight=0.0, ocr_max_gap=0, lost_buffer_s=1.0), False),
        # optional crowd setting: position R not inflated with re-ID (swaps ids behind large occluders, see tracker.py)
        "ours crowd": lambda: run_ours(dets, fps, TrackerConfig(**base, low_quality_r_scale_reid=1.0), True),
        # chosen on this val split (optimistic): low-quality R inflation off, no re-ID, no Mahalanobis gate
        "ours tuned": lambda: run_ours(dets, fps, TrackerConfig(
            **base, low_quality_r_scale=1.0, low_quality_size_r_scale=1.0, use_appearance=False, gate_chi2=1e9), False),
    }
    for n in ("ByteTrackTracker", "OCSORTTracker", "BoTSORTTracker"):
        variants[f"lib {n[:-7]}"] = lambda n=n: run_lib(dets, fps, n)
    rows = {}
    for name, fn in variants.items():
        tdir = out / "tracks" / name.replace(" ", "_")
        tdir.mkdir(parents=True, exist_ok=True)
        for d, o in zip(seqs, fn()):
            write_mot(tdir / f"{d.name}.txt", o)
        r = evaluate_mot_sequences(root, tdir, seqmap=seqmap, metrics=["CLEAR", "HOTA", "Identity"])
        g = r.aggregate
        rows[name] = dict(HOTA=g.HOTA.HOTA, DetA=g.HOTA.DetA, AssA=g.HOTA.AssA, MOTA=g.CLEAR.MOTA,
                          IDF1=g.Identity.IDF1, IDSW=int(g.CLEAR.IDSW))
        print(name, {k: round(v, 4) for k, v in rows[name].items()}, flush=True)
        if name == "ours":
            print(r.table())
    (out / "metrics.json").write_text(json.dumps(rows, indent=1))
    lines = ["| tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {n} | " + " | ".join(f"{v * 100:.1f}" if k != "IDSW" else str(v) for k, v in m.items()) + " |"
              for n, m in rows.items()]
    (out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
