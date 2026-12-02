"""Tracks JSON writer and the crop wrapper (no GPU)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from yolo_kalman.decode import Cropped
from yolo_kalman.summary import write_json


def test_write_json_one_entry_per_id_in_full_frame_pixels(tmp_path):
    box = np.array([[10.0, 20.0, 30.0, 60.0]])
    one = lambda i, c: (np.array([i]), box, np.array([0.9]), np.array([c]))
    none = (np.array([], int), np.zeros((0, 4)), np.array([]), np.array([], int))
    # id 7: frames 0, 1, 3 (a gap), labelled car, truck, car; id 8: frame 2
    tracks = [one(7, 2), one(7, 7), one(8, 0), one(7, 2), none]
    n = write_json(tracks, tmp_path / "t.json", 10.0, {0: "person", 2: "car", 7: "truck"}, offset=(100, 5), video="v.mp4")
    d = json.loads((tmp_path / "t.json").read_text())
    assert n == 2 and d["frame_count"] == 5 and d["fps"] == 10.0 and d["video"] == "v.mp4"
    a, b = d["tracks"]
    assert (a["id"], a["class"], a["first_frame"], a["last_frame"], a["frames_seen"]) == (7, "car", 0, 3, 3)
    assert [f["frame"] for f in a["frames"]] == [0, 1, 3] and a["frames"][2]["t"] == 0.3
    assert a["frames"][0]["box"] == [110.0, 25.0, 130.0, 65.0]   # crop offset added
    assert (b["id"], b["class"], b["frames_seen"]) == (8, "person", 1)


def test_write_json_min_travel_leaves_out_tracks_that_do_not_move(tmp_path):
    at = lambda i, x: (np.array([i]), np.array([[x, 0.0, x + 10, 10.0]]), np.array([0.9]), np.array([2]))
    tracks = [at(1, 0), at(1, 30), at(1, 40)] + [at(2, 5)] * 3     # id 1 moves 40 px, id 2 stays
    assert write_json(tracks, tmp_path / "t.json", 10.0, min_travel=20) == 1
    (t,) = json.loads((tmp_path / "t.json").read_text())["tracks"]
    assert (t["id"], t["travel_px"]) == (1, 40.0)
    assert write_json(tracks, tmp_path / "t.json", 10.0) == 2


def test_cropped_source_cuts_frames_and_rejects_a_crop_outside_the_frame():
    frames = torch.arange(2 * 3 * 4 * 6).view(2, 3, 4, 6)
    src = SimpleNamespace(fps=30.0, num_frames=2, hw=(4, 6), read=lambda n=None: frames)
    c = Cropped(src, (1, 2, 5, 4))
    assert c.hw == (2, 4) and torch.equal(c.read(), frames[..., 2:4, 1:5])
    with pytest.raises(ValueError):
        Cropped(src, (0, 0, 7, 4))
