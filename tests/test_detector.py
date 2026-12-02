import torch

from yolo_kalman.detector import Detections, merge_tiles, postprocess_e2e, tile_grid


def test_e2e_drops_duplicate_boxes_of_one_object():
    """The NMS-free head emits one object twice (second box or second class): keep the better one."""
    raw = torch.tensor([[
        [100, 100, 130, 170, 0.90, 0],   # person
        [300, 100, 400, 200, 0.85, 2],   # car
        [101, 101, 130, 171, 0.74, 0],   # same person again (IoU 0.94)
        [300, 100, 400, 200, 0.60, 7],   # same car labelled truck
        [120, 100, 150, 170, 0.50, 0],   # second person, half hidden by the first (IoU 0.2): keep
        [0, 0, 0, 0, 0.00, 0],           # padding
    ]])
    d = postprocess_e2e(raw, conf=0.25, max_det=6, classes=None)
    assert d.valid[0].tolist() == [True, True, False, False, True, False]
    assert d.scores[0, 2] == 0 and d.scores[0, 3] == 0

    # a duplicate of a box that the class filter removed is not a duplicate of a kept box
    d = postprocess_e2e(raw, conf=0.25, max_det=6, classes=torch.tensor([0, 7]))
    assert d.valid[0].tolist() == [True, False, False, True, True, False]


def test_merge_tiles_keeps_the_best_box_and_drops_cut_boxes():
    """Frame 200 x 100: the whole frame + 2 x 2 tiles. Letterbox ratio 1 and no padding keep the numbers readable."""
    grid = tile_grid((100, 200), 2, overlap=0.2)
    assert grid == [(0, 0, 200, 100), (0, 0, 120, 60), (80, 0, 120, 60), (0, 40, 120, 60), (80, 40, 120, 60)]
    P, K = len(grid), 3
    boxes, scores = torch.zeros(1, P, K, 4), torch.zeros(1, P, K)
    boxes[0, 0, 0], scores[0, 0, 0] = torch.tensor([10.0, 10, 30, 50]), 0.5     # whole frame: object A
    boxes[0, 1, 0], scores[0, 1, 0] = torch.tensor([10.0, 10, 30, 50]), 0.9     # tile 1 (origin 0,0): A again, better
    boxes[0, 2, 0], scores[0, 2, 0] = torch.tensor([70.0, 5, 90, 45]), 0.8      # tile 2 (origin 80,0): object B at 150..170
    boxes[0, 2, 1], scores[0, 2, 1] = torch.tensor([0.0, 5, 20, 45]), 0.7       # tile 2: touches its left edge = cut
    boxes[0, 4, 0], scores[0, 4, 0] = torch.tensor([100.0, 20, 120, 60]), 0.6   # tile 4: touches the frame edge only: keep
    d = merge_tiles(Detections(boxes, scores, torch.zeros(1, P, K, dtype=torch.long), scores > 0),
                    torch.tensor(grid, dtype=torch.float32), torch.ones(P), torch.zeros(P, 2), (100, 200))
    assert d.valid[0].tolist() == [True, True, True]
    assert [round(x, 2) for x in d.scores[0].tolist()] == [0.9, 0.8, 0.6]
    assert d.boxes[0].tolist() == [[10, 10, 30, 50], [150, 5, 170, 45], [180, 60, 200, 100]]
