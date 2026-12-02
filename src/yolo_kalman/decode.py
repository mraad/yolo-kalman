"""Video sources that yield frames as CUDA uint8 tensors ``[3,H,W]`` (RGB planar).

* :class:`NvDecSource` -- NVDEC hardware decode via PyNvVideoCodec ``ThreadedDecoder`` (background
  decode thread, frames stay in device memory, zero-copy to torch via DLPack).
* :class:`CpuSource`   -- OpenCV decode + upload (fallback, and for synthetic clips/tests).
* :class:`ArraySource` -- in-memory frames (tests).
* :class:`Cropped`     -- any of the above, cut to a rectangle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class NvDecSource:
    def __init__(self, path: str | Path, gpu: int = 0, chunk: int = 8, buffer: int = 32):
        import PyNvVideoCodec as nvc

        self.path = str(path)
        self.gpu = gpu
        self.chunk = chunk
        self.device = torch.device("cuda", gpu)
        # SimpleDecoder only for metadata (cheap; no frames decoded)
        meta = nvc.SimpleDecoder(self.path, gpu_id=gpu, use_device_memory=True).get_stream_metadata()
        self.fps = float(meta.average_fps) or 25.0
        self.num_frames = int(meta.num_frames)
        self.hw = (int(meta.height), int(meta.width))
        self._dec = nvc.ThreadedDecoder(self.path, buffer_size=buffer, gpu_id=gpu, use_device_memory=True,
                                        output_color_type=nvc.OutputColorType.RGBP)
        self.done = False

    def read(self, n: int | None = None) -> torch.Tensor | None:
        """Next up to ``n`` frames as one ``[n,3,H,W]`` uint8 CUDA tensor (copied out of the decoder pool)."""
        if self.done:
            return None
        frames = self._dec.get_batch_frames(n or self.chunk)
        if len(frames) == 0:
            self.done = True
            return None
        with torch.cuda.device(self.device):
            out = torch.stack([torch.from_dlpack(f) for f in frames])
            # the copy out of the decoder's surface pool is async: finish it before the decoder may
            # recycle those surfaces (next get_batch_frames).  Without this, a reader thread that
            # never syncs otherwise got corrupted frames.
            torch.cuda.current_stream(self.device).synchronize()
            return out


class CpuSource:
    def __init__(self, path: str | Path, gpu: int = 0, chunk: int = 8):
        import cv2

        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.num_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.hw = (int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        self.device = torch.device("cuda", gpu)
        self.chunk = chunk
        self.done = False

    def read(self, n: int | None = None):
        if self.done:
            return None
        out = []
        for _ in range(n or self.chunk):
            ok, f = self.cap.read()
            if not ok:
                self.done = True
                break
            out.append(f[:, :, ::-1].transpose(2, 0, 1))
        if not out:
            return None
        return torch.from_numpy(np.ascontiguousarray(np.stack(out))).to(self.device, non_blocking=True)


class ArraySource:
    def __init__(self, frames: np.ndarray, fps: float = 30.0, gpu: int = 0, chunk: int = 8):
        """frames: [T,H,W,3] uint8 RGB"""
        self.frames = frames
        self.fps = fps
        self.num_frames = len(frames)
        self.hw = frames.shape[1:3]
        self.device = torch.device("cuda", gpu)
        self.chunk = chunk
        self.i = 0
        self.done = False

    def read(self, n: int | None = None):
        if self.i >= self.num_frames:
            self.done = True
            return None
        f = self.frames[self.i:self.i + (n or self.chunk)]
        self.i += len(f)
        return torch.from_numpy(np.ascontiguousarray(f.transpose(0, 3, 1, 2))).to(self.device)


class Cropped:
    """A source that keeps only the picture inside ``crop`` = (x0, y0, x1, y1), e.g. without the title
    bar and side bars of a screen recording. Boxes are then in crop coordinates."""

    def __init__(self, src, crop):
        x0, y0, x1, y1 = crop
        h, w = src.hw
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"crop {crop} is outside the {w}x{h} frame")
        self.src, self.crop = src, crop
        self.fps, self.num_frames, self.hw = src.fps, src.num_frames, (y1 - y0, x1 - x0)

    def read(self, n: int | None = None):
        x0, y0, x1, y1 = self.crop
        f = self.src.read(n)
        return None if f is None else f[..., y0:y1, x0:x1].contiguous()


def rotation(path: str | Path) -> int:
    """The rotation flag of the video in degrees (portrait phone clips have one), 0 if none."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    r = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    cap.release()
    return r


def open_source(path: str | Path, gpu: int = 0, chunk: int = 8, prefer: str = "nvdec", crop=None):
    src = None
    if prefer == "nvdec" and rotation(path):
        # NVDEC gives the stored picture, OpenCV the turned one: people on their side, and boxes that do not fit
        # the frames that scripts/track_sheet.py and scripts/cross_masks.py read with OpenCV
        print(f"[decode] {path} has a rotation flag: using OpenCV, which turns the frames")
    elif prefer == "nvdec":
        try:
            src = NvDecSource(path, gpu=gpu, chunk=chunk)
        except Exception as e:  # noqa: BLE001
            print(f"[decode] NVDEC failed for {path}: {e!r}; using OpenCV")
    src = src or CpuSource(path, gpu=gpu, chunk=chunk)
    return Cropped(src, crop) if crop else src
