"""Does camera motion compensation (CMC) help on MOT17 val? Library BoT-SORT / OC-SORT with CMC off vs on.

Replays the cached detections of scratch/eval_mot17.py (same boxes for every run) and gives the trackers the
real frames, from which their CMC estimates the camera motion (sparse optical flow). Per-sequence HOTA, so
moving-camera sequences (MOT17-05/10/11/13) can be compared with static ones (02/04/09).

usage: python -I scratch/cmc_mot17.py [--out results/mot17_1280]   (needs `trackers` and the MOT17 frames)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import trackers
from trackers.eval.evaluate import evaluate_mot_sequences

sys.path.insert(0, str(Path(__file__).parent))
from eval_mot17 import load_dets, seqinfo, write_mot  # noqa: E402

MOVING = {"MOT17-05", "MOT17-10", "MOT17-11", "MOT17-13"}


def run(cls, dets, files, fps, cmc):
    if len(files) != len(dets):   # zip would pair detections with the wrong frames
        raise SystemExit(f"{len(files)} frames but {len(dets)} detection frames in {files[0].parent if files else '?'}")
    trk = cls(frame_rate=fps, enable_cmc=cmc)
    out = []
    for (b, s, _), f in zip(dets, files):
        frame = cv2.imread(str(f)) if cmc else None
        if cmc and frame is None:   # the trackers would silently skip compensation for this step
            raise SystemExit(f"cannot read {f}")
        r = trk.update(sv.Detections(xyxy=b.astype(np.float64), confidence=s, class_id=np.zeros(len(s), int)), frame=frame)
        k = r.tracker_id >= 0 if len(r) else np.zeros(0, bool)
        out.append((r.tracker_id[k], r.xyxy[k]) if len(r) else (np.zeros(0, int), np.zeros((0, 4))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mot17/mot17/val")
    ap.add_argument("--out", default="results/mot17_1280")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    seqs = sorted(p for p in root.iterdir() if p.name.endswith("-FRCNN"))
    info = [seqinfo(d) for d in seqs]
    dets = [load_dets(out / "dets" / f"{d.name}.npz", i[1]) for d, i in zip(seqs, info)]
    rows = {}
    for name, cls in (("BoT-SORT", trackers.BoTSORTTracker), ("OC-SORT", trackers.OCSORTTracker)):
        for cmc in (False, True):
            label = f"{name} CMC {'on' if cmc else 'off'}"
            tdir = out / "tracks_cmc" / label.replace(" ", "_")
            tdir.mkdir(parents=True, exist_ok=True)
            for d, i, dd in zip(seqs, info, dets):
                write_mot(tdir / f"{d.name}.txt", run(cls, dd, i[2], i[0], cmc))
            r = evaluate_mot_sequences(root, tdir, seqmap=out / "seqmap.txt", metrics=["CLEAR", "HOTA", "Identity"])
            rows[label] = {s.sequence.replace("-FRCNN", ""): s.HOTA.HOTA * 100 for s in r.sequences.values()}
            rows[label]["COMBINED"] = r.aggregate.HOTA.HOTA * 100
            rows[label]["IDSW"] = int(r.aggregate.CLEAR.IDSW)
            print(label, {k: round(v, 1) for k, v in rows[label].items()}, flush=True)
    names = [d.name.replace("-FRCNN", "") for d in seqs]
    hdr = ["tracker"] + [n + (" (moving)" if n in MOVING else "") for n in names] + ["combined", "IDSW"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for label, v in rows.items():
        lines.append(f"| {label} | " + " | ".join(f"{v[n]:.1f}" for n in names) + f" | {v['COMBINED']:.1f} | {v['IDSW']} |")
    (out / "cmc.md").write_text("HOTA (%) on MOT17 val, cached detections of scratch/eval_mot17.py\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
