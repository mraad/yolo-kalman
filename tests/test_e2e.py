"""End-to-end: NVDEC -> TensorRT YOLO -> re-ID -> tracker on real and rendered clips."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "models/yolo26m_384x640_b64_e2e_fp16.engine"
REAL = ROOT / "clips/London_United_LTZ1130_passing_House_of_Commons_in_May_2015.webm"
SYN = ROOT / "data/synth/synth_gap030.mp4"


def _need(path: Path, how: str):
    """Skip when an artefact (gitignored) is missing; fail instead with REQUIRE_E2E=1."""
    if path.exists():
        return
    msg = f"{path.relative_to(ROOT)} missing: {how}"
    if os.environ.get("REQUIRE_E2E") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


def _pipe(paths, **kw):
    from yolo_kalman.pipeline import Pipeline, PipelineConfig
    from yolo_kalman.tracker import TrackerConfig

    cfg = PipelineConfig(engine=str(ENGINE), tracker=TrackerConfig(compile=False), **kw)
    return Pipeline([str(p) for p in paths], gpu=0, cfg=cfg)


def test_real_clip_runs_and_tracks_bus():
    _need(ENGINE, "run scripts/export_trt.py")
    _need(REAL, "run scripts/download_clips.py")
    from yolo_kalman.summary import track_stats

    pipe = _pipe([REAL], classes=[0, 1, 2, 3, 5, 7])
    res = pipe.run()[0]
    assert res.frames == pipe.srcs[0].num_frames > 100
    st = track_stats(res.tracks, res.fps)
    assert st["unique_ids"] >= 1
    # the bus crossing the frame is followed by one id for most of the clip
    counts = {}
    for ids, b, s, c in res.tracks:
        for i, cc in zip(ids, c):
            if cc in (2, 5, 7):
                counts[int(i)] = counts.get(int(i), 0) + 1
    assert max(counts.values()) >= 0.6 * res.frames, counts
    assert pipe.timing["detect"] > 0 and pipe.tracker.timing["match"] > 0


def test_synthetic_clip_same_id_after_full_occlusion():
    _need(ENGINE, "run scripts/export_trt.py")
    _need(SYN, "run scripts/make_synthetic.py")
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_synth import load_gt, occlusion_check

    meta = json.loads((SYN.parent / "synth_gap030.json").read_text())
    pipe = _pipe([SYN], classes=[0])
    res = pipe.run()[0]
    gt = load_gt("synth_gap030", meta["length"], 0.3)
    tr = [(ids, b) for ids, b, *_ in res.tracks]
    occ = occlusion_check(gt, tr, meta["fully_hidden_frames"])
    assert occ and all(o["same"] for o in occ.values()), occ


def test_tiles_keep_each_box_on_its_frame():
    """With tiles the detector batch holds 5 images per frame. A wrong order puts boxes on other frames:
    the object then has no box where the ground truth has it."""
    _need(ENGINE, "run scripts/export_trt.py")
    _need(SYN, "run scripts/make_synthetic.py")
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_synth import load_gt, occlusion_check
    from yolo_kalman.metrics import iou_xyxy

    meta = json.loads((SYN.parent / "synth_gap030.json").read_text())
    gt = load_gt("synth_gap030", meta["length"], 0.3)
    res = _pipe([SYN], classes=[0], tiles=2).run()[0]
    assert res.frames == meta["length"]
    hit = [iou_xyxy(gb, b).max(1) >= 0.7 if len(b) else np.zeros(len(gb), bool) for (_, gb), (_, b, *_) in zip(gt, res.tracks) if len(gb)]
    assert np.concatenate(hit).mean() >= 0.85   # measured: 0.89 (also without tiles); 0.84 with boxes 3 frames late, 0 with 8
    occ = occlusion_check(gt, [(ids, b) for ids, b, *_ in res.tracks], meta["fully_hidden_frames"])
    assert occ and all(o["same"] for o in occ.values()), occ
