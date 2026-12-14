import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from src.s4_inference.scores import confusion, object_scores, scores


def test_scores_of_a_perfect_prediction() -> None:
    s = scores(np.diag([10, 5, 5]))
    assert s.F1.tolist() == pytest.approx([1, 1, 1])


def test_scores_per_class() -> None:
    cm = np.array([[8, 2, 0], [1, 3, 0], [0, 0, 0]])
    s = scores(cm)
    assert s.loc["new", "precision"] == pytest.approx(3 / 5)
    assert s.loc["new", "recall"] == pytest.approx(3 / 4)
    assert s.loc["demolished", "F1"] == 0


def test_confusion_leaves_masked_pixels_out() -> None:
    y = np.array([[0, 1], [2, 255]], np.uint8)
    p = np.array([[0, 1], [1, 2]], np.uint8)
    cm = confusion({(0, 0): p}, lambda _k: y)
    assert cm.sum() == 3
    assert cm[2, 1] == 1


def test_object_scores_count_touching_polygons() -> None:
    pred = gpd.GeoDataFrame(
        {"change": ["new", "new", "demolished"]},
        geometry=[box(0, 0, 5, 5), box(50, 0, 55, 5), box(100, 0, 105, 5)],
    )
    ref = gpd.GeoDataFrame(
        {"change": ["new", "demolished"]}, geometry=[box(4, 4, 10, 10), box(200, 0, 205, 5)]
    )
    ign = gpd.GeoDataFrame({"case": ["masked"]}, geometry=[box(49, -1, 56, 6)])
    s = object_scores(pred, ref, ign, box(-1000, -1000, 1000, 1000))
    assert object_scores(pred, ref, ign.iloc[:0], box(-1000, -1000, 1000, 1000)).n_pred.sum() == 3
    new = s.to_dict("index")["new"]
    assert (new["n_pred"], new["n_ref"], new["precision"], new["recall"]) == (1, 1, 1.0, 1.0)
    assert s.loc["demolished", "precision"] == 0
