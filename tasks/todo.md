# yolo-kalman todo

## Setup
- [x] git init, .gitignore (exclude clips/, results/ videos, models)
- [x] uv project: torch 2.14+cu130, ultralytics 8.4, tensorrt-cu13 11.5, PyNvVideoCodec 2.2.4
- [x] run.sh wrapper (clean LD_LIBRARY_PATH: host cuDNN 9.20 broke torch convs; `python -I`)
- [x] CLAUDE.md

## Data
- [x] download Wikimedia 480p VP9 transcodes (generic UA) -> 12/14 clips (2 Hofer clips: no transcode, 4K originals 2.0-2.6 GB, skipped)
- [x] synthetic occlusion clips with GT (grey bar, gaps 10/30/60/120 + crossing) -> data/synth

## Detector
- [x] Detector interface (letterboxed GPU batch -> padded GPU tensors)
- [x] YOLO26m TensorRT FP16 export, dynamic batch <= 64, 384x640 (raw head + GPU NMS, and NMS-free end2end head)
- [x] torch FP16 fallback backend (TorchYolo)
- [x] GPU letterbox/normalise

## Decode
- [x] NVDEC via PyNvVideoCodec ThreadedDecoder (VP9 + MPEG-4 ok); OpenCV fallback

## Tracker (GPU, torch)
- [x] batched CV Kalman filter (cx,cy,w,h), NSA noise, exact multi-step predict
- [x] BYTE two-stage association, IoU + Mahalanobis gating
- [x] lost-track buffer (seconds), OC-SORT ORU + OCM (+OCR)
- [x] appearance re-ID (ResNet-18 RoI features, EMA), long-occlusion S4 re-ID + young-track id recovery
- [x] batched over streams; CUDA graphs + torch.compile for the dense GPU part
- [x] partial-occlusion handling (low-quality obs coast; size reference EMA)

## Tests
- [x] KF vs NumPy reference (+ multi-step predict, unrolled 4x4 Cholesky)
- [x] synthetic scenes: gaps 10/30/60/120 (batched streams), crossings, speed change, clutter
- [x] CUDA-graph/compiled path == eager path
- [x] e2e on short real clip (+ rendered synthetic clip with real detector)

## Metrics / bench
- [x] HOTA/IDF1/IDSW on synthetic GT clips + ablations (results/synth/metrics.md)
- [x] real clips: id count, fragmentation, overlays (results/real_table.md)
- [x] benchmark 1/4/8/16/32 streams over 2 GPUs, NVML util, time split
- [x] iterate on bottleneck / document it (CPU matching cascade in tracker consumer)

## Wrap-up
- [x] README (commands, results, licences)
- [x] demo in tmux `tracker-demo` -> results/demo (12 overlays, exit 0, session closed)
- [x] DONE summary

## GPU Hungarian
Decisions (made unattended):
- Method: exact Hungarian / Kuhn-Munkres, shortest-augmenting-path form with dual potentials (Dijkstra
  per row, e-maxx/JV family), as a custom CUDA kernel: one warp per stream problem, all streams in one
  launch, data-dependent loops stay inside the kernel -> CUDA-graph capturable, sync-free.
  A pure-PyTorch batched variant needs a host sync per Dijkstra step (data-dependent termination) ->
  kept only as a reference/fallback and measured.
- cost_limit semantics = lap's extend_cost: minimise sum(c_ij - limit) over matched pairs, so pairs
  with c > limit are forbidden; implemented with n zero-cost dummy columns (row unmatched).
- Whole cascade (S1..S5, new tracks, id recovery, bookkeeping) ported to GPU tensors for
  assign="gpu_hungarian"; assign="lapjv" keeps the old CPU cascade byte-for-byte as the reference.
- [x] CUDA kernel + torch custom op (a pure-torch variant was measured 300x slower: host sync per Dijkstra step; removed in the audit)
- [x] solver tests vs scipy / lapjv (tests/test_assign.py)
- [x] GPU cascade in tracker, assign option, equivalence vs lapjv path (frame-identical on synthetic scenes)
- [x] async step (one sync per chunk) in pipeline
- [x] CLI flags track.py / bench.py / eval_synth.py
- [x] bench both solvers 1/4/8/16/32 streams, 2 GPUs (5,270 vs 3,164 fps at 16)
- [x] README / CLAUDE.md / DONE_HUNGARIAN
- [x] iterate: fusable KF (no 8x8 bmm), solver kernel shared-mem staging, split producer (reader + detector)
- [x] found + fixed: NVDEC copy-out race (exposed by sync-free reader), benchmark lost-"done" hang
- Decision: default assign="gpu_hungarian" (exact, output-identical to lapjv on synthetic suites, 1.4-1.7x faster end to end).
- [x] real clips: recorded-input replay, every solver call vs lapjv: equal total cost 8,536/8,536, 222 tie
  alternatives; full runs 591/595 ids (gpu) vs 619/601 (lapjv): run-to-run noise (pipeline not deterministic)
- Not done: fused single-kernel cascade (next step if more tracker speed is needed under TRT contention);
  root cause of 3 fast rc=1 benchmark failures right after the queue-flush fix not recorded.

## Audit fixes (2026-11-27)
- [x] solver: stage costs in shared memory up to the device opt-in limit (99 KB on RTX PRO 6000 = ~22.6k
  cells), global-memory path above it; clear error if even the fixed arrays do not fit
- [x] test_crowd_size_dense: both kernel paths, size for the global path derived from the device limit
- [x] e2e tests fail instead of skip with REQUIRE_E2E=1 (engine/clips are gitignored)
- [x] removed lap_batch_torch (no caller outside tests); lap_batch raises on CPU tensors
- [x] removed dead code: unletterbox_boxes, motion_matrix, Pipeline keep_frames, Detections.__getitem__
- [x] bench.py --repeats (median-FPS run reported, all runs in fps_runs); engine path recorded relative
- [x] pytest moved to the uv dev group (motmetrics stays runtime: metrics.clear_id imports it)
- [x] /simplify pass: cached device props (CUDAGuard + sharedMemPerBlockOptin), comments, test cleanup
- [x] verified: 23/23 tests strict; synth metrics identical to before; bench median of 3 (5,272 fps at 16
  streams, 5,664 at 32; lapjv 3,200 / 3,798) -> results/bench/bench_audit_*.json

## Docs and release prep
- [x] docs/index.html manual (STE100 style; diagrams, procedures, config, results); source
  docs/index.src.html, rebuild with `python3 docs/build_docs.py`
- [x] README: solver usage example + how the cascade calls it
- [x] PII review: git history author rewritten to the GitHub noreply identity, server paths and
  host names scrubbed from all commits and files
- [x] LICENSE (Apache-2.0) + NOTICE (third-party material)
- [x] synthetic clips and docs/img/strip_g120.jpg use person cut-outs from Ultralytics
  bus.jpg / zidane.jpg (AGPL-3.0 assets, real people): published as is (owner decision), listed in NOTICE
- [x] public repo https://github.com/mraad/yolo-kalman, branch main; CLAUDE.md updated

## Tracking review after the README GIF correction (2026-11-27)
- [x] README GIF caption was wrong (pedestrian 27 was never hidden): replaced with a verified
  occlusion (van hides cars 5, 9, 12 in "Inbound B Branch train"), caption + NOTICE corrected
- [x] root cause of two ids on one object: duplicate detections from the head (2,794 pairs IoU > 0.8 in
  10,560 frames) -> `detector.duplicate_of_better`, test in tests/test_detector.py; duplicate track
  pair-frames 244 -> 25 (results/real_dedup); synthetic table unchanged for the full tracker
- [x] manual (docs/index.html): section 3.2 duplicate detections, 25 tests, note on old tables, 2 limitations
- [x] README + manual real-clip and throughput tables re-run after the duplicate fix (results/real_dedup, real_noreid_dedup, bench/bench_dedup_*.json)
- [ ] open: a lost track can match the wrong object for a few frames (after the 2026-11-29 re-render: car 12 box 58-79% on the van, frames 137-139; before: car 11, 138-140)

## roboflow `trackers` exploration (branch explore/trackers-integration, 2026-11-28)
- [x] harness scratch/compare_trackers.py: same simulated detections -> ours vs SORT/ByteTrack/OC-SORT/
  BoT-SORT(+reid)/C-BIoU/McByte; results/compare_trackers.md, findings docs/TRACKERS.md
- [x] verdict: do not replace (ours HOTA 0.906 vs best library 0.839, OC-SORT 8 s buffer; CPU per-stream API
  breaks the batched GPU design); trackers.eval matches metrics.py to 4 decimals
- [x] CMC decided (2026-11-29): not ported. MOT17 val with library BoT-SORT/OC-SORT: combined +0.5/+0.1 HOTA,
  IDSW -20 %, moving sequences -3.1..+5.2; CPU estimate 2.8 ms/frame at 480p (~16 cores at 5,749 fps), GPU port too
  costly for the gain (scratch/cmc_mot17.py, results/mot17_1280/cmc.md, docs/TRACKERS.md)
- [x] closed (2026-11-29, superseded): library trackers on recorded real detections; MOT17 val compares them with ground truth (docs/TRACKERS.md), the 12 clips have none
- [x] MOT17 val (2,652 frames) with own detector + tracker on Mac mps: scratch/eval_mot17.py, results/mot17*,
  docs/TRACKERS.md. Defaults lose to library ByteTrack/BoT-SORT (43.6 vs 48.9 HOTA at 736x1280);
  low_quality_r_scale=1 + no re-ID + no gate -> 51.1 (beats all, tuned on val = optimistic)
- [x] TorchYolo / AppearanceEncoder accept a device string (cpu/mps) like MultiStreamTracker
- [x] low-quality R inflation default (2026-11-29): all three trials reverted; default stays 1e4:
  - score limit only (`trusted_min_score` 0.1): MOT17 736x1280 HOTA 43.6 -> 43.0, no gain
  - `low_quality_r_scale=1`: MOT17 43.6 -> 47.5 (IDSW 428 -> 242), eval_synth full 13/13, real clips ids 590 -> 550,
    frag 2902 -> 1592; but tests/test_synthetic.py::test_full_occlusion_gaps_batched[motion-only] fails and the
    eval_synth "no re-ID" variant drops to 0/3 on every gap -> without re-ID the bar occlusion needs the R inflation
  - merged (PR #7) then reverted to an option: `low_quality_r_scale_reid=1` (position R not inflated with re-ID):
    MOT17 47.5 HOTA (IDSW 242), 25/25 tests, eval_synth full 13/13 (GPU = lapjv table), no-re-ID unchanged,
    real clips 552 ids / 1,583 frag (results/real_lqreid), 1.4 below library ByteTrack;
    but it swapped 4 of 5 parked-car ids behind the van in the README GIF clip (recorded-input replay) ->
    default back to 1e4; option kept (`ours crowd` in eval_mot17.py); media re-rendered (scripts/render_docs_media.py)
- [ ] proper re-ID weights (person re-ID model instead of ImageNet ResNet-18) before trusting S4 on real crowds
- [x] throughput re-run after the low-quality change (2026-11-29): bench.py lost "done" messages
  ("all workers exited but results are missing") -> start barrier for workers; results/bench/bench_lqreid_*.json:
  5,749 fps at 32 streams (was 5,751), lapjv 3,863; README, manual, CLAUDE.md updated
