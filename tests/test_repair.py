"""Id repair of a tracks JSON from mask-check events (no GPU)."""
import pytest

from yolo_kalman.repair import crossing_state, repair_tracks

OK = {"iou0": 0.9, "fill": 0.5, "growth": 1.2, "claimed": True}


def track(i, frames, x=0.0):
    fr = [{"frame": f, "t": f / 10, "score": 0.9, "box": [x + f, 0.0, x + f + 10, 20.0]} for f in frames]
    return {"id": i, "class": "person", "frames": fr}


def event(a, b, final, switch, p=2, checks=None):
    return {"a": a, "b": b, "p": p, "final": {str(a): final[0], str(b): final[1]},
            "switch": {str(k): v for k, v in switch.items()}, "checks": checks or {str(a): OK, str(b): OK}}


def frames_of(tracks):
    return {t["id"]: [(f["frame"], f["box"][0]) for f in t["frames"]] for t in tracks}


def test_swap_exchanges_the_ids_from_the_switch_frame():
    tracks = [track(1, range(10)), track(2, range(10), x=100)]
    out, n = repair_tracks(tracks, [event(1, 2, ("other", "other"), {1: 5, 2: 5})])
    got = frames_of(out)
    assert got[1] == [(f, f) for f in range(5)] + [(f, 100 + f) for f in range(5, 10)]
    assert got[2] == [(f, 100 + f) for f in range(5)] + [(f, f) for f in range(5, 10)]
    assert n["relabelled"] == 2 and out[0]["travel_px"] == 109.0 and out[0]["last_t"] == 0.9
    # the two boxes left at different frames (4 and 6): one common frame, so no frame has an id twice
    out, n = repair_tracks(tracks, [event(1, 2, ("other", "other"), {1: 4, 2: 6})])
    assert n["collisions"] == 0 and [len(t["frames"]) for t in out] == [10, 10] and frames_of(out)[1][6] == (6, 106)


def test_id_that_is_still_on_the_old_track_is_taken_after_it_and_a_later_takeover_reads_it():
    # track 2 goes onto the object of track 1 at frame 5, but track 1 has boxes to frame 7; then track 3 takes it from 2
    tracks = [track(1, range(8)), track(2, range(21), x=50), track(3, range(10, 41), x=200)]
    events = [dict(event(1, 2, ("gone", "other"), {2: 5}), q=8), dict(event(2, 3, ("gone", "other"), {3: 22}, p=12), q=25)]
    out, n = repair_tracks(tracks, events)
    got = frames_of(out)
    assert [f for f, _ in got[1]] == list(range(21)) + list(range(22, 41))   # one id: tracks 1, 2 (from 8), 3 (from 22)
    assert [f for f, _ in got[2]] == list(range(8)) and [f for f, _ in got[3]] == list(range(10, 22))
    assert (n["relabelled"], n["delayed"], n["cut"], n["collisions"], len(out)) == (2, 1, 0, 0, 3)
    # the id stays on its track after the window (track 1 goes on to frame 30): a new id, no frame with the id twice
    tracks[0] = track(1, range(31))
    out, n = repair_tracks(tracks, [dict(event(1, 2, ("gone", "other"), {2: 5}), q=8)])
    assert (n["relabelled"], n["cut"], n["collisions"]) == (0, 1, 0) and [f for f, _ in frames_of(out)[4]] == list(range(5, 21))


def test_takeover_gives_the_object_its_id_back_and_chains():
    # object A: track 1 (frames 0-4), then track 2 took it (from 5), then track 3 took it (from 12)
    tracks = [track(1, range(5)), track(2, range(12), x=50), track(3, range(8, 20), x=200)]
    events = [event(2, 3, ("gone", "other"), {3: 12}, p=9), event(1, 2, ("gone", "other"), {2: 5})]
    got = frames_of(repair_tracks(tracks, events)[0])
    assert [f for f, _ in got[1]] == list(range(20))          # one id for the object over the three tracks
    assert [f for f, _ in got[2]] == list(range(5)) and [f for f, _ in got[3]] == list(range(8, 12))


def test_duplicate_on_a_tracked_object_and_a_track_that_left_get_new_ids():
    tracks = [track(1, range(10)), track(2, range(10), x=100)]
    out, n = repair_tracks(tracks, [event(1, 2, ("other", "own"), {1: 6})])
    assert sorted(frames_of(out)) == [1, 2, 3] and out[2]["first_frame"] == 6 and n["cut"] == 1
    out, n = repair_tracks(tracks, [event(1, 2, ("off", "own"), {1: 4})])
    assert out[2]["id"] == 3 and out[2]["first_frame"] == 4 and out[0]["last_frame"] == 3


def test_events_with_a_bad_mask_or_older_than_a_repair_change_nothing():
    tracks = [track(1, range(10)), track(2, range(10), x=100)]
    floor = {"1": {"iou0": 0.3, "fill": 0.5, "growth": 1.0, "claimed": True}, "2": OK}
    out, n = repair_tracks(tracks, [event(1, 2, ("other", "other"), {1: 5, 2: 5}, checks=floor)])
    assert frames_of(out) == frames_of(tracks) and n["bad_mask"] == 1
    luggage = {"1": dict(OK, claimed=False), "2": OK}   # track 1 left a mask that no other track follows: no cut
    out, n = repair_tracks(tracks, [event(1, 2, ("off", "own"), {1: 4}, checks=luggage)])
    assert (n["unclaimed"], n["cut"], len(out)) == (1, 0, 2)
    close = dict(event(1, 2, ("other", "other"), {1: 5, 2: 5}), p_iou=0.25)   # boxes overlapped at the prompt frame
    assert repair_tracks(tracks, [close])[1]["bad_mask"] == 1 and repair_tracks(tracks, [close], max_prompt_iou=0.3)[1]["relabelled"] == 2
    # the second event started its masks (p=2) before the first repair of track 1 (frame 4): not used for track 1
    events = [event(1, 2, ("off", "own"), {1: 4}), event(1, 2, ("other", "own"), {1: 8}, p=2)]
    out, n = repair_tracks(tracks, events)
    assert n["stale"] == 1 and n["cut"] == 1 and len(out) == 3


def test_events_of_another_tracking_run_stop_the_repair():
    tracks = [track(1, range(10)), track(2, range(10), x=100)]
    for switch in ({1: 5, 9: 5}, {1: 5, 2: 30}):   # an id that the file does not have; a frame where track 2 has no box
        with pytest.raises(ValueError, match="not from this tracks file"):
            repair_tracks(tracks, [event(1, 2, ("other", "other"), switch)])


def test_crossing_state_from_the_votes():
    own, other, off = (1, False), (-1, False), (0, True)
    votes = lambda *v: [(10 + k, s, o) for k, (s, o) in enumerate(v)]   # noqa: E731  frames 10, 11, ...
    assert crossing_state(votes(*[own] * 8), 10, 17) == ("own", None)
    assert crossing_state(votes(*[own] * 3, *[other] * 5), 10, 17) == ("other", 13)   # left at frame 13
    assert crossing_state(votes(*[own] * 3, *[off] * 5), 10, 17) == ("off", 13)
    # on the other mask, but its last vote is for its own mask: it came back, so no frame where it left
    assert crossing_state(votes(own, *[other] * 4, own), 10, 15) == ("unknown", None)
    assert crossing_state(votes(*[own] * 3), 10, 30) == ("gone", None)                 # no box in the last 10 frames
    assert crossing_state(votes(*[other] * 8), 10, 17, merged=5) == ("unknown", None)  # the two masks became one
