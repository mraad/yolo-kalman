"""Track one or more clips (as parallel streams on one GPU); write overlays, MOT txt, tracks JSON and stats.

usage: ./run.sh scripts/track.py clips/*.webm --out results/real --overlay
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from yolo_kalman.overlay import OverlayWriter
from yolo_kalman.pipeline import Pipeline, PipelineConfig
from yolo_kalman.summary import track_stats, write_json, write_mot
from yolo_kalman.tracker import TrackerConfig


# same settings as "ours crowd" and "ours tuned" in scratch/eval_mot17.py
PRESETS = {
    "default": {},
    "crowd": dict(low_quality_r_scale_reid=1.0),
    "tuned": dict(low_quality_r_scale=1.0, low_quality_size_r_scale=1.0, use_appearance=False, gate_chi2=1e9),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--engine", default="models/yolo26m_384x640_b64_e2e_fp16.engine")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--no-reid", action="store_true")
    ap.add_argument("--lost-s", type=float, default=8.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--assign", choices=["gpu_hungarian", "lapjv"], default="gpu_hungarian",
                    help="assignment solver: batched GPU Hungarian (cascade on GPU) or CPU lap.lapjv reference")
    ap.add_argument("--classes", type=int, nargs="*", default=[0, 1, 2, 3, 5, 7, 14, 15, 16],
                    help="COCO ids: person, bicycle, car, motorcycle, bus, truck, bird, cat, dog")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="track inside this rectangle only (e.g. a screen recording without its title and side bars)")
    ap.add_argument("--preset", choices=PRESETS, default="default",
                    help="default: ids survive occlusion (vehicles). crowd / tuned: the MOT17 val settings for "
                         "crowded pedestrians (README, MOT17 val); tuned also turns re-ID off")
    ap.add_argument("--tiles", type=int, default=0, metavar="N",
                    help="detect also on N x N overlapping tiles of the frame (small or far objects): 1 + N*N "
                         "detector images per frame, one tracker on the merged boxes")
    ap.add_argument("--min-travel", type=float, default=0.0, metavar="PX",
                    help="tracks JSON only: leave out tracks whose travel_px is less than this (the diagonal of the "
                         "rectangle round all box centres, not the path length: objects that never move, fragments); "
                         "the overlay and the MOT file keep them")
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="TrackerConfig fields, applied after the preset, e.g. --set new_track_thresh=0.35 "
                         "high_thresh=0.3 for steep camera views, where the detector scores real people at 0.2-0.5")
    a = ap.parse_args()
    if a.tiles == 1 or a.tiles < 0:
        ap.error("--tiles: 0 (off), or 2 and more (1 tile is the frame again)")
    if len({Path(p).stem for p in a.clips}) < len(a.clips):
        ap.error("two clips have the same file name: they would write the same output files")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tcfg = TrackerConfig(lost_buffer_s=a.lost_s, assign=a.assign, **PRESETS[a.preset])
    for kv in a.set:
        try:
            k, v = kv.split("=", 1)
            old = getattr(tcfg, k, None)
            if not isinstance(old, (bool, int, float)):
                raise ValueError("not a numeric TrackerConfig field")
            setattr(tcfg, k, v.lower() in ("1", "true") if isinstance(old, bool) else type(old)(float(v)))
        except ValueError as e:
            ap.error(f"--set {kv}: {e} (use FIELD=VALUE)")
    cfg = PipelineConfig(engine=a.engine, chunk=a.chunk, use_reid=not a.no_reid and tcfg.use_appearance,
                         max_frames=a.max_frames, classes=a.classes, crop=tuple(a.crop) if a.crop else None, tiles=a.tiles,
                         tracker=tcfg)
    pipe = Pipeline(a.clips, gpu=a.gpu, cfg=cfg)
    writers = []
    if a.overlay:
        for p, s in zip(a.clips, pipe.srcs):
            writers.append(OverlayWriter(out / (Path(p).stem + "_tracks.mp4"), s.fps, s.hw, pipe.det.names))

        def on_chunk(frames, results, n):
            for i, f in enumerate(frames):
                if f is None:
                    continue
                imgs = f.permute(0, 2, 3, 1).cpu().numpy()
                trs = results[i].tracks[-int(n[i]):]
                for img, (ids, b, s, c) in zip(imgs, trs):
                    writers[i].write(img, ids, b, s, c)
        pipe.on_chunk = on_chunk
    t = time.time()
    try:
        pipe.run()
    finally:   # also after an error (disk full, GPU fault): the frames that were tracked are written
        wall = time.time() - t
        for w in writers:
            w.close()
        offset = a.crop[:2] if a.crop else (0, 0)
        summary = {}
        for r in pipe.results:
            st = track_stats(r.tracks, r.fps)
            summary[Path(r.path).name] = st
            write_mot(r.tracks, out / (Path(r.path).stem + ".mot.txt"), offset)
            write_json(r.tracks, out / (Path(r.path).stem + ".tracks.json"), r.fps, pipe.det.names,
                       offset=offset, video=Path(r.path).name, min_travel=a.min_travel)
            print(f"{Path(r.path).name[:50]:50s} frames={st['frames']:5d} ids={st['unique_ids']:4d} "
                  f"ids>=1s={st['ids_ge_1s']:4d} frag={st['fragmentations']:4d} reacq>=1s={st['reappear_after_gap_ge_1s']:3d}")
        stats = pipe.tracker.stats
        summary["_run"] = {"wall_s": wall, "frames": pipe.frames_done, "fps": pipe.frames_done / wall,
                           "timing_s": pipe.timing, "tracker_timing_s": pipe.tracker.timing,
                           "tracker_stats": stats, "overlay": a.overlay}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary["_run"], indent=1))
        if stats["slots_full"] or stats["dropped_dets"]:
            print(f"WARNING: objects were left out: {stats['slots_full']} new tracks had no free slot, "
                  f"{stats['dropped_dets']} boxes were over the limit. Use --set max_tracks=N max_dets=N.", file=sys.stderr)


if __name__ == "__main__":
    main()
