# roboflow `trackers` vs yolo-kalman's tracker

Exploration on branch `explore/trackers-integration`. Library: [roboflow/trackers](https://github.com/roboflow/trackers) 2.7.1 (cloned to `../trackers`,
Apache-2.0): SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte, plus CMC, re-ID, TrackEval-style eval.

## What the library is

- One tracker object per stream, `update(sv.Detections, frame=None) -> sv.Detections`.
- CPU numpy and scipy; per-tracklet Python objects. No batching over streams, no GPU state.
- BoT-SORT re-ID needs an image encoder (`reid_model`) and the frame. Appearance only counts when
  IoU >= 1 - `proximity_threshold` (0.5), as in the BoT-SORT paper.
- CMC (sparse optical flow / ECC, OpenCV, CPU) in OC-SORT, BoT-SORT, McByte. BoT-SORT also takes a
  precomputed `cmc_transform` (2x3 affine).

## Experiment

`scratch/compare_trackers.py`: identical simulated detections (`Scene.detections`, the unit-test
simulator) go into our `MultiStreamTracker` (CPU, `assign="lapjv"`, eager) and into each library
tracker. The scenes are gap 10/30/60/120 (grey bar), crossing, and speed change while hidden.
There are 3 seeds, at `fp_rate` 0 and 0.5. Library trackers run with the default 30-frame buffer
and with 240 frames (= our `lost_buffer_s=8`). BoT-SORT+reid receives the simulator's embeddings
through a patched `extract_detection_embeddings`. Full tables: `results/compare_trackers.md`.

Summary (fp_rate 0.5, mean over 18 runs):

| tracker | HOTA | IDF1 | IDSW / run | ids per object |
|---|---|---|---|---|
| ours | 0.906 | 0.970 | 0.00 | 1.00 |
| ours, `low_quality_r_scale_reid=1` | 0.905 | 0.970 | 0.11 | 1.01 |
| ours, no re-ID | 0.865 | 0.909 | 0.22 | 1.18 |
| OC-SORT, buffer 240 | 0.839 | 0.898 | 0.17 | 1.17 |
| best of the others (any buffer) | 0.719 | 0.687 | 2.17 | 1.83 |

- Only OC-SORT with a long buffer keeps ids through the bar. It still fails speed-change (no
  long-range re-ID). SORT, ByteTrack, BoT-SORT, C-BIoU and McByte lose every bar-occluded object, even
  at gap 10. The cause is partial, low-score boxes while an object slides behind the bar: these drag the
  KF, so the reappearing box no longer overlaps the prediction. Our tracker guards against this
  (`low_quality_r_scale`, `freeze_size_when_lost`, ORU, OCR).
- BoT-SORT+reid = BoT-SORT exactly: the encoder ran on 221 of 223 frames, but the IoU proximity gate
  blocks appearance once a track has drifted. BoT-SORT's re-ID does not bridge gaps. Our S4 re-ID stage
  and id recovery do.
- With CMC off and a static scene, BoT-SORT, C-BIoU and McByte give near-identical results here.
- Speed: library ~0.35 ms/frame per stream on CPU. Ours at 4.3 ms/frame is CPU eager with a
  single stream, so the two numbers are not comparable. The production path is GPU-batched with one
  sync per batch (README throughput).
- Caveat: synthetic scenes favour exactly what our tracker was built for. The library's published
  MOT17, DanceTrack and SportsMOT numbers are not tested here.

## Metric cross-check

Library `evaluate_mot_sequence` (TrackEval parity) vs our `metrics.hota` / `metrics.clear_id`, on
gap030, crossing and speed_change (ours and ByteTrack outputs): HOTA, IDF1, MOTA and IDSW match to
4 decimals. Our HOTA re-implementation is confirmed.

## Verdict: use, do not replace

Replacing our tracker with a library tracker is not worth it. It is less accurate on our occlusion
cases. It would also need one GPU-to-CPU copy and one Python loop per stream per frame, which
breaks the `[S,M]` GPU state, the CUDA graphs and the one-sync-per-batch design.

Worth taking:

1. **Baselines and regression checks**: keep `scratch/compare_trackers.py`. To score the library on
   real data, run it on recorded real-pipeline detections (`scratch/real_replay.py` records them).
2. **Metric oracle**: `trackers.eval` as an independent check of `metrics.py` (done above). It can also
   score MOT17-format sequences if we ever evaluate on public benchmarks (`trackers download`).
3. **Camera motion compensation**: the one feature we lack. Port it as a precomputed per-stream 2x3
   affine applied to KF mean/cov on GPU, before predict. That is a small element-wise op in
   `_pre_core`, and it stays shape-static. Estimate the affine on GPU (or reuse the library's
   `CMC.estimate` on downscaled frames). Only worth doing if the target footage has a moving camera;
   check the real clips first.
4. Not worth taking: C-BIoU (it changed nothing here; our partial-occlusion handling covers the same
   case), and McByte masks (SAM/Cutie per frame is far outside the throughput budget).

## Reproduce

The library is not a project dependency. A throwaway venv (any OS, CPU torch) is enough:

```
git clone https://github.com/roboflow/trackers ../trackers
uv venv --python 3.12 /tmp/tv
uv pip install --python /tmp/tv/bin/python torch torchvision ultralytics lap motmetrics -e ../trackers
uv pip install --python /tmp/tv/bin/python --no-deps -e .   # project torch pin is CUDA-13-only
/tmp/tv/bin/python -I scratch/compare_trackers.py --fp 0 0.5 --seeds 3
```

## MOT17 val (real footage, ground truth)

> Update 2026-11-29: a crowd option `low_quality_r_scale_reid=1` gives 47.5 HOTA at 736x1280, but it is
> not the default (it swaps ids behind large occluders); see "Follow-up" at the end.

Data: `trackers download mot17 --split val` (equivalent: the three `mot17-val-*.zip` archives in
`data/mot17/`, gitignored, CC BY-NC-SA 3.0, so do not publish frames). It is the second half of the
7 MOT17 train sequences, 2,652 frames. Script: `scratch/eval_mot17.py`. It runs without
NVDEC/TensorRT: JPEG frames, `TorchYolo` (yolo26m.pt, FP16, conf 0.1, persons only),
`AppearanceEncoder`, and our tracker (CPU, lapjv, all 7 sequences as parallel streams). It ran on a
Mac (mps). Detections are cached once per input size and every tracker replays the same boxes.
Scored with `trackers.eval` (TrackEval parity, MOT17 class config). Library trackers use defaults.

| tracker | 384x640 HOTA | IDF1 | IDSW | 736x1280 HOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| ours (defaults) | 34.6 | 35.4 | 263 | 43.6 | 48.4 | 428 |
| ours, no re-ID | 36.5 | 39.2 | 235 | 46.8 | 54.4 | 416 |
| ours, ByteTrack-like | 36.4 | 38.7 | 260 | 46.6 | 54.2 | 426 |
| lib ByteTrack | 38.4 | 40.3 | 89 | 48.9 | 56.3 | 154 |
| lib OC-SORT | 37.4 | 39.5 | 55 | 43.4 | 50.3 | 131 |
| lib BoT-SORT (no CMC, no re-ID) | 38.9 | 41.0 | 72 | 48.0 | 55.3 | 138 |
| ours, `low_quality_r_scale=1`, no re-ID | 40.9 | 45.4 | 128 | 50.6 | 60.6 | 207 |
| ours, both low-q scales 1, no re-ID, no gate | 40.4 | 44.0 | 88 | **51.1** | 60.2 | 147 |

Results (unfavourable for our defaults):

- With defaults our tracker is the worst on association (most ID switches). The synthetic win does
  not carry over to MOT17.
- The main cause is `low_quality_r_scale=1e4`: every box with score < `high_thresh` (0.5) is treated
  as an occlusion artefact and barely updates the KF. In MOT17, many true pedestrians score below 0.5
  (small, crowded), so their tracks coast and switch. Turning this off gives +3.5 to +4 HOTA.
  The shape-based part (`low_quality_size_r_scale`) helps a little with re-ID on and is neutral
  without it.
- The ImageNet ResNet-18 embeddings hurt by 2-3 HOTA. Crowds of similar pedestrians produce wrong
  appearance matches, because the encoder is not trained for re-ID. The synthetic tests use
  idealised embeddings, which hides this.
- The Mahalanobis gate is roughly neutral for HOTA, but removing it cuts ID switches.
- With these three changes our tracker beats every library tracker at both input sizes
  (51.1 vs 48.9 HOTA at 736x1280).
- The detector dominates DetA. At 384x640 (the production engine size) recall is 32%. At 736x1280
  DetA rises from 26.5 to 40.9.
- Caveats: one split, no tuning on held-out data. These settings are chosen on the same val set,
  so they are optimistic. Defaults were not changed: the synthetic tests rely on low-q handling and
  re-ID, so any default change needs both suites (and the real-clip checks) re-run.

Reproduce: `python -I scratch/eval_mot17.py --device mps [--imgsz 736 1280 --out results/mot17_1280]`
(`--device 0` on the GPU host; add `--skip-detect` to replay the cached detections only).

## Follow-up 2026-11-29: low-quality R scale depends on re-ID

Three trials on the cached MOT17 detections, then GPU checks on gc5:

| change | MOT17 HOTA 736x1280 | synthetic / tests | kept |
|---|---|---|---|
| score limit only (`trusted_min_score` 0.1) | 43.6 -> 43.0 | not run | no |
| `low_quality_r_scale=1` always | 43.6 -> 47.5 | `test_full_occlusion_gaps_batched[motion-only]` fails; eval_synth "no re-ID" 0/3 on every gap | no |
| `low_quality_r_scale_reid=1` (only when embeddings are given), 1e4 otherwise | 43.6 -> **47.5**, IDSW 428 -> 242 | 25/25 tests; eval_synth full 13/13, 0 IDSW; "no re-ID" unchanged | merged (PR #7), then reverted to an option (see below) |

The gain comes from the shrink trigger, not the score trigger: crowded pedestrian boxes change size by
more than 10 % all the time, and R x 1e4 froze those tracks. With re-ID, the appearance stages bridge
real full occlusions, so the position R penalty is not needed. Without re-ID it still is.

Real clips (no ground truth, `results/real_lqreid` vs `results/real_dedup`): ids 590 -> 552,
fragmentations 2,902 -> 1,583, re-appearances after >= 1 s 458 -> 425, S4 re-IDs 1,209 -> 349
(more matches now happen in S1, because the Kalman state follows the boxes).

**Reverted to an option (same day).** Re-rendering the README GIF showed that the setting swaps ids in
the van occlusion of the GIF clip (frames 77-181). A recorded-input replay (identical inputs, both
solvers) gives: white SUV 11 -> 9, silver sedan 5 -> 14, white sedan 9 -> 5, black sedan 12 -> 8 with
the setting, and all four unchanged with 1e4. Without the position R inflation, the tracks of the
cars behind the van follow their partial boxes and drift onto neighbours. The fewer fragmentations
on the real clips came partly from such swaps. The default is back to 1e4 (43.6 HOTA); the option
stays for crowded scenes without large occluders (`ours crowd` in `scratch/eval_mot17.py`).

## Camera motion compensation (CMC) on MOT17 val (2026-11-29)

`scratch/cmc_mot17.py` replays the cached 736x1280 detections through library BoT-SORT and OC-SORT with
CMC off and on (sparse optical flow on the real frames). HOTA (%), full table in `results/mot17_1280/cmc.md`:

| tracker | static 02 / 04 / 09 | moving 05 / 10 / 11 / 13 | combined | IDSW |
|---|---|---|---|---|
| BoT-SORT, CMC off | 34.6 / 51.6 / 53.7 | 48.0 / 45.9 / 51.7 / 45.4 | 48.0 | 138 |
| BoT-SORT, CMC on | 34.6 / 51.6 / 53.7 | 48.6 / 48.8 / 50.5 / 48.8 | 48.5 | 111 |
| OC-SORT, CMC off | 32.5 / 44.0 / 53.1 | 44.3 / 43.9 / 52.2 / 39.7 | 43.4 | 131 |
| OC-SORT, CMC on | 31.6 / 44.0 / 53.3 | 44.7 / 45.4 / 49.1 / 44.9 | 43.5 | 104 |

- Combined gain is small (+0.5 / +0.1 HOTA); ID switches drop 20 %.
- Moving-camera sequences gain up to +3.4 (BoT-SORT) and +5.2 (OC-SORT) HOTA on MOT17-13 and +1.5 to
  +2.9 on MOT17-10, but lose 1.2 to 3.1 on MOT17-11. Static sequences do not change (within 1 point).
- Cost: the library estimate takes 2.8 ms per 854x480 frame on one CPU core (Apple M4 Max; 5.0 ms at
  1920x1080). At the pipeline's 5,749 fps that is about 16 fully busy M4 cores, more on the Xeon host.
  A port needs a GPU estimator, a much larger job than the measured gain justifies.

Decision: do not port CMC now. Revisit for footage with fast pans (the README GIF clip pans, and the
tracker already keeps its ids there).
