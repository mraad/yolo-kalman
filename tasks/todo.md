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
- [x] proper re-ID weights (person re-ID model instead of ImageNet ResNet-18) before trusting S4 on real crowds:
      measured 2026-12-02 with OSNet person weights on MOT17 ground truth, not viable (README "Fixed camera views",
      results bullet on the appearance veto). Closed, do not repeat.
- [x] throughput re-run after the low-quality change (2026-11-29): bench.py lost "done" messages
  ("all workers exited but results are missing") -> start barrier for workers; results/bench/bench_lqreid_*.json:
  5,749 fps at 32 streams (was 5,751), lapjv 3,863; README, manual, CLAUDE.md updated

## Fixed CCTV views: people and vehicles (2026-12-02, branch feat/cctv-tracks, not committed)
Input: three private CCTV recordings (kerbside, gate lounge, toll plaza; 10-14 min, 30 fps, screen recordings
with a title bar and side bars). The footage and its outputs stay out of git. Ran on spark3 (full pipeline works
on the aarch64 Sparks); outputs copied to the Mac, outside the repo.
Decision: no merge with TrackAnything (SAM cost grows per object; its licence stays free of the AGPL detector).
- [x] `--crop` (decode.Cropped, PipelineConfig.crop), `--set FIELD=VALUE`, `--preset crowd|tuned`, `--min-travel`
- [x] `summary.write_json` -> `<clip>.tracks.json` (one entry per id, full-frame pixels, `travel_px`); tests/test_summary.py (3)
- [x] `scripts/track_sheet.py` contact sheets (`--top N [--moving]` / `--ids`)
- [x] engine 736x1280 b16 (export 83 s on GB10); 115 fps without overlay, 23-28 fps with it
- [x] settings from first-minute sheets: `--no-reid --lost-s 1` everywhere (defaults moved lost tracks to other
      objects: ~9/20 rows gate lounge, most rows toll plaza); people `new_track_thresh=0.35 high_thresh=0.3`
      (48 boxes >= 0.1 but 15 >= 0.6 on one lounge frame; YOLO26x no better); `--preset tuned` and `crowd` were worse
- [x] full runs: lounge 18,040 frames / 920 ids; kerbside 25,192 / 1,287 ids (594 under 1 s, far kerb and doors);
      toll plaza 18,818 / 256 vehicle tracks in JSON (681 raw ids)
- [x] proof (sheets viewed): 20 farthest-moving rows with one object: lounge 15-16, kerbside 14 (3 switches, 3 drivers
      in cars), toll plaza 20; toll plaza first minute 30/30
- [x] README, manual (9.7, 9.14, 10.2, 11.8, troubleshooting), CLAUDE.md
- [x] head-to-head on the first lounge minute (gc6, RTX PRO 6000): TrackAnything `--redetect 15` (EfficientTAM-S + LLMDet)
      3.3 FPS, 9-10 of 20 farthest-moving rows change object, against 4 of 20 here at 115 fps -> no merge; TrackAnything
      now writes the same tracks.json layout (its branch feat/redetect-json), so `track_sheet.py` reads both
- [x] manual rebuilt on the Mac (`python3 docs/build_docs.py`, 308 KiB)
- [x] id moves to another person in ~1 of 5 long walks: the appearance veto with person re-ID weights was measured
      and is not viable (see the item above). What is still open is in the last item of this file.
- [ ] open: drivers inside cars are tracked as people (kerbside); a toll-plaza track can stay on a white structure
- [ ] idea (user asked about Jetson_Nano_People_Counting): line-crossing counts from the tracks JSON; idea only,
      that repo has no licence and copies GPL-3.0 SORT

## Follow the person: tiles + appearance veto (2026-12-02, user said go)
- [x] user idea "four quads": measured (scratch/tile_probe.py, 18 frames): quads + whole frame give +46% person boxes >= 0.35
      on the lounge (213 -> 312), +14% kerbside; red boxes viewed = real people. Built as detection tiles with ONE tracker
      (`PipelineConfig.tiles`, `detector.tile_grid/merge_tiles`, `track.py --tiles 2`, test in tests/test_detector.py);
      separate trackers per quad were not built: each border crossing would need the id hand-off that fails today
- [x] first lounge minute with `--tiles 2`: 52.8 boxes/frame (was 32), 3 of 20 farthest-moving rows change person (was 4), 17-25 fps
- [x] full lounge clip with `--tiles 2`: 54.6 boxes/frame (was 32.8), 1,585 ids (was 920), 16 fps with overlay;
      14 of the 20 farthest-moving rows stay on one person (was 15-16): more people, same identity quality
- [x] appearance check measured on MOT17 val GT (scratch/reid_probe.py, gc6): NOT viable with off-the-shelf features.
      Same person vs a neighbour whose box overlaps (IoU > 0.2), threshold that rejects 1% of the true matches:
      1 frame later it rejects 32-44% of the neighbours; 15 frames later 6-9%; AUC 0.98 / 0.85 / 0.81 (gap 1 / 15 / 30).
      OSNet-AIN x0.25 and x1.0 (person re-ID, MIT, Torchreid multi-source) = ImageNet ResNet-18 = DINOv2-S within noise;
      clean crops only (visibility >= 0.8): AUC 0.89-0.92 at gap 15; means over 15 frames: 0.87-0.88. FP32 = FP16.
      1% of true matches rejected = one break per 100 track frames, so a veto would cut good tracks far more often
      than it stops a swap. Not built: `TrackerConfig.emb_veto`, a post-run track splitter.
- [x] user idea "centre quad over the seams + Hungarian stitching": centre tile adds 0 boxes >= 0.35 when the quads
      overlap (312 -> 312 lounge, 50 -> 50 kerbside); per-quad trackers not built (same local crossings, more seams)
- [x] kerbside clip with `--tiles 2`: 10.3 boxes/frame (was 9.6), 1,475 ids (was 1,287), 18 fps; of the 20 farthest-moving
      rows 15 stay on one pedestrian, 1 changes person, 4 are drivers (was 14 / 3 / 3); outputs on the Mac; docs done
- [x] appearance measured on the lounge footage itself (scratch/reid_probe_tracks.py, gc6; stand-in identities = track
      segments that overlap no other box): same answer as MOT17. Walking people vs people within 2 box heights:
      AUC 0.90-0.93 at 0.5-1 s, 0.88 at 2 s, 0.76-0.78 at 5 s; 1% threshold rejects 13-21% of the neighbours (OSNet-AIN
      a little better than ResNet-18). Seated: AUC 0.998. The largest appearance step inside a track does not pick out
      the 6 sheet rows that changed person from the 14 that did not (ranges overlap: 0.30-0.44 vs 0.24-0.51).
- [x] masks only while two track boxes cross (user: "try route 1", all three views): scratch/cross_masks.py on gc6,
      EfficientTAM-S from the TrackAnything checkout on a window round each pair, first 3 minutes of each clip.
      Crossings tested / masks disagree with the tracker / unclear: lounge 143 / 10 / 2, kerbside 75 / 13 / 4, toll plaza
      20 / 0 / 0. Strips of every disagreement viewed: lounge 4 clear tracker errors + 3 probable + 3 mask failures (mask on
      the floor, a suitcase, a group); kerbside 6 clear + 3 probable + 2 not decidable (12 distinct; one walker changed
      id at three crossings in a row). Not covered: 496 (lounge) / 243 (kerbside) overlaps where the two tracks were never
      apart before (no clean frame for the prompt), switches to a person without a track; "agree" strips not viewed.
- [x] repair post-pass (user: "go ahead", 2026-12-02): scratch/cross_masks.py (events, 8 time-sliced shards, 10 min for
      the three full clips on gc6) + yolo_kalman/repair.py + scripts/track_repair.py + tests/test_repair.py (4 tests).
      First full run tested 663 lounge crossings and touched none of the 6 known wrong rows: the filter "one of them
      moves half a body height during the overlap" dropped slow walkers in a queue. Now only pairs where both tracks
      never move are skipped. Results (lounge / kerbside / plaza): crossings 1,755 / 841 / 59; box on the wrong mask
      143 / 146 / 1; repairs 74 (41 ids given back + 33 cuts) / 79 (40 + 39) / 0; rejected by a mask check 46 / 61 / 1
      events, 20 / 6 "off" without another track on the mask.
      By eye: 7 of 8 sampled repairs right. Top-20 rows on one person: lounge 14 -> 15 (id 944 cut before it moved,
      id 587 got its end back; 1003, 1106, 1100, 1395 unchanged: their crossings were tested and the masks agree),
      kerbside 15 -> 15 (id 7 not fixed; id 864 cut in two wrongly: mask on luggage that has a "person" track).
      Mask checks: fill and iou0 catch a mask on a suitcase, not a mask on the floor inside a bad box or on a group.
      Fixed on the way: a swap whose two boxes left at different frames lost its tail to the collision guard.
      Repaired files: <clip>.repaired.tracks.json next to the originals (originals unchanged). No pyright here.
      After the PR #13 review (same day): an id that is still on the old track is now taken after its last box or the
      track gets a new id when the event is applied (was: at the end, so a later takeover read a wrong id); a box that
      is back on its own mask at the end is "unknown" (was: switch at the last frame); cross_masks keeps only the
      frames of the crossing in work and has --ids. The 18 crossings with a switch at the last frame were computed
      again on spark3 (7 lost their switch). New numbers: wrong mask 139 / 145 / 1; repairs 72 (40 + 32) / 78 (37 + 41)
      / 0; top-20 lounge 15, kerbside 14 (id 326 became longer and starts on another person). The numbers above this
      note are from before these fixes.
- [ ] open (PR #13 review): merge_tiles uses duplicate_of_better, where a dropped box can still drop a lower box. Greedy
      NMS changes the tracks, so the full clips and the mask check must run again with it. Not done.
- [ ] open: ids still move to another person in about 1 of 4 long walks. Not tried: re-ID features trained in-domain,
      masks for a track against people who have no track, the 380 / 575 overlaps where a track starts inside the overlap

## Audit fixes (2026-12-02, user: "Start a new branch and fix 1 to 15", branch fix/audit-findings)
- [x] 1 clip with a rotation flag: OpenCV decode (NVDEC gave the stored picture; measured 360x640 against 640x360)
- [x] 2 write_mot adds the crop offset as write_json (the plaza MOT file was off by 162, 22)
- [x] 3 an engine that does not load is an error, no change to TorchYolo at 384x640; 4 execute_async_v3 result checked
- [x] 5 repair_tracks stops if a switch frame or id is not in the tracks file (events of another run)
- [x] 6 test: tiles through the pipeline against synthetic ground truth (finds boxes 3+ frames off, not 1 frame)
- [x] 7 scratch/cross_masks.py -> scripts/cross_masks.py; vote logic = repair.crossing_state with a test
- [x] 8 download to <name>.part, then rename; 9 warning if slots_full / dropped_dets > 0
- [x] 10 deleted 14 scratch files without a reference; 11 closed the two stale items above
- [x] 12 track.py writes the files also after an error; 13 same clip name twice, 14 bad --set, 15 --tiles 1 -> error
- Proof (spark3): 39 tests passed; repair of both saved clips byte-identical; 93 crossings of 12 lounge ids give the
  same verdict, end states and switch frames from scripts/cross_masks.py; a stopped run wrote 2,496 frames.
- Not done: the MOT files of earlier --crop runs (plaza) still have crop coordinates. No pyright here.
