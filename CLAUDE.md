# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Native multi-object tracker: Ultralytics YOLO (detector only) + own GPU Kalman / BYTE / OC-SORT /
re-ID tracker in PyTorch, batched over streams. See README.md for results and commands.

Needs Linux + NVIDIA GPU + CUDA 13 (NVDEC, TensorRT, nvcc). A checkout without `.venv/`, `models/`,
`clips/` (e.g. the macOS copy) can only edit code and docs, not run it.

## Commands (README "Commands" has the full set)
```
./run.sh scripts/download_clips.py                    # clips/ (untrusted)
./run.sh scripts/export_trt.py yolo26m.pt --nms-free  # models/ engine
./run.sh scripts/make_synthetic.py                    # data/synth clips + GT
REQUIRE_E2E=1 ./run.sh -m pytest -rs -q               # all tests
./run.sh -m pytest tests/test_synthetic.py::test_gpu_hungarian_cascade_matches_lapjv -q   # one test
./run.sh scripts/eval_synth.py --overlay              # HOTA/IDF1/IDSW -> results/synth
./run.sh scripts/track.py clips/*.webm --out results/real --overlay
./run.sh scripts/track_sheet.py clip.mp4 results/x/clip.tracks.json --out results/x/sheet --top 40 --moving   # one row per id
./run.sh scripts/bench.py --streams 1 4 8 16 32 --gpus 0 1 --frames 1200 --repeats 3 --assign gpu_hungarian
./run.sh scripts/bench_table.py "<tag>"               # results/bench/bench_<tag>*.json -> table.md
python3 docs/build_docs.py                            # docs/index.src.html -> docs/index.html
python3 scripts/render_docs_media.py --real results/real --synth results/synth   # docs/img from overlay videos (ffmpeg)
# MOT17 / roboflow trackers (separate venv, manual 9.10): scratch/eval_mot17.py, compare_trackers.py, cmc_mot17.py
```
No linter configured. Edit `docs/index.src.html`, never the generated `docs/index.html`; the build
reads `results/bench/bench_lqreid_{gpu_hungarian,lapjv}.json` and `results/mot17_1280/metrics.json`.

## Run things through `./run.sh`
- `./run.sh <script.py | -m pytest ...>` = `.venv/bin/python -I` with **LD_LIBRARY_PATH unset**.
  The host LD_LIBRARY_PATH puts /usr/local/cuda/lib (cuDNN 9.20) before the venv's cuDNN 9.24 →
  `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` on any conv. `-I` because clips are untrusted data.
- It also sets `TORCHINDUCTOR_COMPILE_THREADS=1` (parallel inductor compile hung intermittently
  when two benchmark worker processes compiled concurrently with a cold cache).
- Env managed by uv (`~/.local/bin/uv sync`); torch comes from the cu130 index (pyproject).

## Layout
- `src/yolo_kalman/kalman.py` batched CV KF (cx,cy,w,h), NSA R, `predict_dt` (exact multi-step),
  unrolled 4x4 Cholesky (`UNROLLED_4X4`, switched on by the tracker when `compile=True`).
- `src/yolo_kalman/assign.py` batched exact Hungarian (shortest augmenting path + duals) CUDA kernel,
  one block per stream; torch custom op `yolo_kalman::lap_batch(cost[B,R,C], row_mask, col_mask, limit)`
  = lap.lapjv(extend_cost=True, cost_limit) semantics; JIT-built via load_inline (needs nvcc in
  /usr/local/cuda + ninja from the venv; cache ~/.cache/torch_extensions). CUDA tensors only. Costs are
  staged in shared memory up to the device opt-in limit (example in README), else read from global.
- `src/yolo_kalman/tracker.py` `MultiStreamTracker`: fixed [S,M] slot tensors on GPU.
  `assign="gpu_hungarian"` (default): cascade + bookkeeping on GPU (`g_*` tensors), 3 CUDA graphs per
  step (gpre / gmatch / gpost), `submit()` + `collect()` = one sync per batch of steps.
  `assign="lapjv"`: reference path, 2 graphs (`_pre` / `_post`) + CPU cascade with lap.lapjv, numpy
  bookkeeping, one sync per graph. Both paths must stay output-identical
  (`tests/test_synthetic.py::test_gpu_hungarian_cascade_matches_lapjv`): change cascade logic in both.
- `detector.py` `Detector` protocol + `TRTYolo` (TensorRT, own runner, reads the Ultralytics
  metadata prefix) + `TorchYolo` (`.pt` only: an engine that does not load is an error); `postprocess_e2e` (NMS-free YOLO26) / `postprocess_raw`.
  Both drop near-duplicate boxes (`duplicate_of_better`, IoU > 0.8, any class): the head emits one object twice.
  `tile_grid` / `merge_tiles` (`PipelineConfig.tiles`, `track.py --tiles N`): detector on the frame + N x N
  overlapping tiles, boxes merged in frame pixels, still one tracker per stream.
- `decode.py` NVDEC (`PyNvVideoCodec.ThreadedDecoder`) / OpenCV fallback (also for clips with a rotation flag:
  NVDEC does not turn the frames); `preprocess.py` GPU letterbox.
- `reid.py` ResNet-18 RoI-aligned crops → 512-d embeddings.
- `pipeline.py` producer thread (decode+letterbox+detect+embed, low-prio CUDA stream) / consumer
  (tracker, high-prio stream). `synthetic.py`, `simrun.py`, `metrics.py` (HOTA re-impl + motmetrics).
- `overlay.py` CPU boxes/ids/trails (visualisation only); `summary.py` per-clip stats without GT and
  `write_json` / `write_mot` (`<clip>.tracks.json`, `<clip>.mot.txt`, boxes in full-frame pixels also with `--crop`).
- `repair.py` + `scripts/track_repair.py`: id repair of a tracks JSON from mask-check events (no GPU, no video).
  The events come from `scripts/cross_masks.py`, which imports `live` from a TrackAnything checkout (run it there);
  its vote logic is `repair.crossing_state` (tested).
  How-to: README "Fixed camera views: what was added and how to use it"; manual 9.14, 9.15, 10.3 to 10.5.
- `scripts/track.py` options for fixed camera views: `--crop`, `--set FIELD=VALUE` (TrackerConfig),
  `--preset crowd|tuned` (= "ours crowd" / "ours tuned" of `scratch/eval_mot17.py`), `--min-travel PX` (JSON only).
  `scripts/track_sheet.py` = contact sheets from the JSON (the check when there is no ground truth).
- `scratch/`: throwaway probes and logs; `warm.py` and `real_replay.py` are referenced below.

## Gotchas
- Tests: `REQUIRE_E2E=1 ./run.sh -m pytest -rs -q`. Without it, missing engine/clips make the e2e
  tests skip silently. pytest is in the uv dev group; motmetrics is a runtime dependency (metrics.clear_id).
- Benchmarks: `--repeats 3` (median-FPS run reported, all runs in `fps_runs`); clips cap a stream at
  ~1,350 frames, so repeat instead of lengthening runs.
- CUDA-graph capture: create the tracker **before** opening NVDEC decoders (decoder threads on
  the legacy stream invalidate captures); capture uses `capture_error_mode="thread_local"`.
- Anything inside `_pre_core/_post_impl` must be shape-static, sync-free (no `.item()`, no
  `nonzero`, `cholesky_ex` not `cholesky`), and must not create CPU tensors (inductor + graphs).
- Changing tracker defaults → also replay recorded inputs of the README GIF clip (Inbound B Branch, frames
  77-181) with old and new settings and compare ids per car: synthetic tests, MOT17 and id counts missed a
  4-car swap there (`low_quality_r_scale_reid=1`, reverted).
- Changing tracker GPU code → run `tests/test_synthetic.py::test_cuda_graph_compiled_matches_eager`
  (both assign modes) and `test_gpu_hungarian_cascade_matches_lapjv`.
- KF uses element-wise block formulas (no batched 8x8 matmuls) so inductor fuses it; keep it that way.
- Unit tests use `compile=False` (inductor compile ~30 s per new shape; cached in /tmp afterwards).
- NvDecSource.read syncs after the copy out of the decoder pool: the reader thread never syncs otherwise
  and the decoder recycles surfaces (corrupted frames without it). Keep it.
- bench workers must `q.close(); q.join_thread()` before exiting (lost "done" message = parent hang), and
  wait on the `go` start barrier (runs last ~1 s; without it a fast worker's "done" was dropped and fps assumed overlap).
- Pipeline output is not bit-deterministic run to run (detector/embedding numerics); compare solvers
  with recorded-input replays (`scratch/real_replay.py`), not two pipeline runs.
- First tracker construction per new [S] shape compiles ~30-60 s; warm the cache with
  `scratch/warm.py` before multi-worker benchmarks.
- Multiple tracker processes per GPU do **not** help (GPU time-slicing between contexts, no MPS).
- Engines: `models/yolo26m_384x640_b64_e2e_fp16.engine` (default, NMS-free) and `..._b64_fp16.engine`
  (raw head + GPU NMS). Rebuild: `./run.sh scripts/export_trt.py yolo26m.pt --nms-free` (from the repo root).
- Fixed CCTV views (README "Fixed camera views"): use `--no-reid --lost-s 1`; the defaults (8 s buffer + ImageNet
  re-ID) moved lost tracks to other people / vehicles. Steep views: `--set new_track_thresh=0.35 high_thresh=0.3`.
  Engine `models/yolo26m_736x1280_b16_e2e_fp16.engine`. Private footage and its outputs stay out of git.
  `--tiles 2` finds ~1.5x the people (16 fps) but id quality is the same. An appearance veto was measured on
  MOT17 GT (`scratch/reid_probe.py`, also OSNet person weights) and is not viable: see README before retrying.
- DGX Spark hosts (aarch64 GB10) run the full pipeline (TensorRT + NVDEC wheels exist). spark3 has a root-owned
  `~/.triton/cache`: `export TRITON_CACHE_DIR=$HOME/.cache/triton-yolo-kalman` first. No ffmpeg there.
- `clips/` holds untrusted downloads; never execute anything from there.
- Public repo: https://github.com/mraad/yolo-kalman (branch main). Push only when asked.
- Keep `tasks/todo.md` updated.
