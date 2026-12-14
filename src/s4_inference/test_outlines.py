import geopandas as gpd
import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from src.s4_inference.outlines import (
    axis_runs,
    dominant_angle,
    drop_short_runs,
    outline_quality,
    regularise,
)


def iou(a: BaseGeometry, b: BaseGeometry) -> float:
    return float(a.intersection(b).area / a.union(b).area)


def test_dominant_angle_of_a_turned_rectangle() -> None:
    assert dominant_angle(shapely.affinity.rotate(box(0, 0, 30, 10), 30)) == pytest.approx(30)


def test_axis_runs_of_a_rectangle() -> None:
    runs = axis_runs(np.asarray(box(0, 0, 30, 10).exterior.coords))
    assert sorted((v, round(p), round(n)) for v, p, n in runs) == [
        (False, 0, 30),
        (False, 10, 30),
        (True, 0, 10),
        (True, 30, 10),
    ]


def test_drop_short_runs_merges_a_jog() -> None:
    runs = [
        (True, 0.0, 10.0),
        (False, 10.0, 15.0),
        (True, 15.0, 1.0),
        (False, 10.5, 15.0),
        (True, 30.0, 10.0),
    ]
    runs += [(False, 0.0, 30.0)]
    out = drop_short_runs(runs, 2.5)
    assert len(out) == 4
    assert [r[0] for r in out] == [False, True, False, True]


def test_regularise_squares_a_wobbly_turned_building() -> None:
    wobbly = Polygon([(0, 0), (20, 0.4), (20.3, 5), (19.8, 12), (0.2, 12), (-0.3, 6)])
    turned = shapely.affinity.rotate(wobbly, 25)
    out = regularise(turned)
    assert isinstance(out, Polygon)
    assert len(out.exterior.coords) == 5
    assert iou(out, turned) > 0.95
    assert dominant_angle(out) == pytest.approx(dominant_angle(turned), abs=1)


def test_runs_merge_collinear_edges_and_fallbacks() -> None:
    xy = np.array([(5, 0), (10, 0), (10, 10), (0, 10), (0, 0), (2, 0), (5, 0)], float)
    assert len(axis_runs(xy)) == 4
    assert regularise(box(0, 0, 10, 10), min_iou=2).area == 100
    assert outline_quality([box(0, 0, 1, 1)], gpd.GeoDataFrame(geometry=[box(5, 5, 6, 6)])).empty
