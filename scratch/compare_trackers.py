"""Compare MultiStreamTracker with roboflow `trackers` (SORT/ByteTrack/OC-SORT/BoT-SORT/C-BIoU/McByte)
on the synthetic scenes: identical simulated detections in, our metrics out. CPU-only (lapjv path).

usage: python scratch/compare_trackers.py [--fp 0 0.5] [--seeds 3]   (needs `trackers` importable)
"""
import argparse
import time
import types

import numpy as np
import supervision as sv
import torch

import trackers
import trackers.core.botsort.tracker as botsort_mod
from yolo_kalman.metrics import clear_id, hota, id_consistency
from yolo_kalman.simrun import run_scenes
from yolo_kalman.synthetic import Obj, crossing_scene, gap_scene
from yolo_kalman.tracker import TrackerConfig


def speed_change_scene():
    """tests/test_synthetic.py::test_gap_with_speed_change_needs_reid: slows to 0.6x while hidden."""
    sc = gap_scene(60, n_lanes=1)
    o, x_enter = sc.objs[0], sc.bars[0][0] + 20
    slow = Obj(1, o.box0, o.vel, cls=0)

    def box(self, t, _o=o):
        b = _o.box(t)
        if b[0] > x_enter:
            b[0] = x_enter + (b[0] - x_enter) * 0.6
        return b

    slow.box = types.MethodType(box, slow)
    sc.objs, sc.length = [slow], sc.length + 60
    return sc


SCENES = {f"gap{g:03d}": (lambda g=g: gap_scene(g)) for g in (10, 30, 60, 120)}
SCENES["crossing"] = crossing_scene
SCENES["speed_change"] = speed_change_scene

# BoT-SORT re-ID fed with the simulator's embeddings instead of an image encoder.
_EMB = {}
botsort_mod.extract_detection_embeddings = lambda _m, _f, boxes: np.stack(
    [_EMB[tuple(np.round(b, 3))] for b in boxes])
_FRAME = np.zeros((8, 8, 3), np.uint8)  # BoT-SORT only uses the frame for the (patched) encoder


def lib_trackers(fps, buffer):
    kw = dict(frame_rate=fps, lost_track_buffer=buffer)
    return {
        "SORT": lambda: trackers.SORTTracker(**kw),
        "ByteTrack": lambda: trackers.ByteTrackTracker(**kw),
        "OC-SORT": lambda: trackers.OCSORTTracker(**kw),
        "BoT-SORT": lambda: trackers.BoTSORTTracker(enable_cmc=False, **kw),
        "BoT-SORT+reid": lambda: trackers.BoTSORTTracker(enable_cmc=False, reid_model=object(), **kw),
        "C-BIoU": lambda: trackers.CBIoUTracker(**kw),
        "McByte": lambda: trackers.McByteTracker(enable_cmc=False, **kw),
    }


def run_lib(make, dets, reid):
    trk, out = make(), []
    for b, s, c, e, _ in dets:
        if reid:
            _EMB.clear()
            _EMB.update({tuple(np.round(bb.astype(np.float64), 3)): ee for bb, ee in zip(b, e)})
        d = sv.Detections(xyxy=b.astype(np.float64), confidence=s, class_id=c)
        r = trk.update(d, frame=_FRAME if reid else None)
        keep = r.tracker_id >= 0 if r.tracker_id is not None else np.zeros(0, bool)
        out.append((r.tracker_id[keep].astype(np.int64), r.xyxy[keep]) if len(r) else
                   (np.zeros(0, np.int64), np.zeros((0, 4))))
    return out


def score(gt, out):
    h, m = hota(gt, out), clear_id(gt, out)
    ids = id_consistency(gt, out)
    return dict(HOTA=h["HOTA"], AssA=h["AssA"], IDF1=m["idf1"], IDSW=m["num_switches"],
                ids_per_obj=np.mean([len(v) for v in ids.values()]) if ids else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    rows = []  # (fp, scene, tracker, metrics, ms/frame)
    for fp in a.fp:
        for name, mk in SCENES.items():
            for seed in range(a.seeds):
                sc = mk()
                dets = sc.detections(seed=seed, emb_dim=64, fp_rate=fp)
                gt = [(np.array([x[0] for x in f if x[2] >= 0.3], np.int64),
                       np.array([x[1] for x in f if x[2] >= 0.3]).reshape(-1, 4)) for f in sc.gt()]
                for label, use_emb in (("ours", True), ("ours no-reid", False)):
                    t0 = time.perf_counter()
                    cfg = TrackerConfig(assign="lapjv", compile=False, cuda_graph=False)
                    _, outs, _ = run_scenes([sc], cfg, use_emb=use_emb, seed=seed, device="cpu", fp_rate=fp)
                    rows.append((fp, name, label, score(gt, outs[0]), (time.perf_counter() - t0) / sc.length))
                for buffer in (30, int(8 * sc.fps)):
                    for label, make in lib_trackers(sc.fps, buffer).items():
                        t0 = time.perf_counter()
                        out = run_lib(make, dets, reid=label.endswith("reid"))
                        rows.append((fp, name, f"{label} (buf {buffer})", score(gt, out),
                                     (time.perf_counter() - t0) / sc.length))
    labels = list(dict.fromkeys(r[2] for r in rows))
    keys = ["HOTA", "AssA", "IDF1", "IDSW", "ids_per_obj"]
    for fp in a.fp:
        print(f"\n### fp_rate={fp} (mean over scenes x {a.seeds} seeds)\n")
        print("| tracker | " + " | ".join(keys) + " | ms/frame |\n|---" * 1 + "|---" * (len(keys) + 1) + "|")
        for lb in labels:
            rr = [r for r in rows if r[0] == fp and r[2] == lb]
            print(f"| {lb} | " + " | ".join(f"{np.mean([r[3][k] for r in rr]):.3f}" for k in keys)
                  + f" | {np.mean([r[4] for r in rr]) * 1e3:.2f} |")
        print("\nper-scene IDSW (sum over seeds):\n")
        print("| tracker | " + " | ".join(SCENES) + " |\n|---" + "|---" * len(SCENES) + "|")
        for lb in labels:
            print(f"| {lb} | " + " | ".join(
                str(int(sum(r[3]["IDSW"] for r in rows if r[0] == fp and r[2] == lb and r[1] == s))) for s in SCENES)
                + " |")


if __name__ == "__main__":
    main()
