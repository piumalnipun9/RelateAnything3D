import numpy as np

from ra3d.regions import MAX_BOXES, from_id_image, select


def test_order_and_boxes():
    ids = np.zeros((100, 200), np.uint16)
    ids[10:20, 30:40] = 5          # 100 px
    ids[50:90, 100:180] = 7        # 3200 px
    ids[0, 0] = 9                  # 1 px: below 0.2 % of the image, dropped
    k, masks, boxes = from_id_image(ids)
    assert list(k) == [7, 5]
    assert boxes[0].tolist() == [100, 50, 180, 90]
    assert boxes[1].tolist() == [30, 10, 40, 20]
    assert masks[0].sum() == 3200


def test_at_most_max_boxes():
    masks = [np.ones((50, 50), bool)] * (MAX_BOXES + 5)
    k, kept, boxes = select(np.arange(len(masks)), masks)
    assert len(k) == MAX_BOXES and boxes.shape == (MAX_BOXES, 4)


def test_empty():
    k, kept, boxes = select(np.zeros(0, int), [])
    assert len(k) == 0 and boxes.shape == (0, 4)
