from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from src.aliases import Pair
from src.s1_sources.footprints import coverage
from src.s2_dataset import labels
from src.s2_dataset.labels import change_candidates, label_changes

PAIR = Pair(pair="2019_2022", t1=2019, t2=2022, r1="2023-03", r2="2025-03", unseen=set())


def squares(
    *corners: tuple[float, float], size: float = 10, **cols: list[object]
) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        cols, geometry=[box(x, y, x + size, y + size) for x, y in corners], crs=2056
    )


def test_coverage() -> None:
    a = squares((0, 0), (100, 0), (200, 0))
    b = squares((5, 0), (95, -5), size=20)
    assert coverage(a, b).tolist() == pytest.approx([0.5, 1.0, 0.0])


def test_coverage_unions_overlapping_covers() -> None:
    a = squares((0, 0))
    b = squares((0, 0), (2, 0), size=5)
    assert coverage(a, b).iloc[0] == pytest.approx(0.35)


def test_change_candidates() -> None:
    old = squares((0, 0), (50, 0), uuid=["a", "b"])
    new = squares((0, 0), (100, 0), uuid=["a", "c"])
    cand = change_candidates(old, new)
    assert sorted(zip(cand.uuid, cand.change, strict=True)) == [("b", "demolished"), ("c", "new")]


def test_label_changes_masks_doubtful_new_buildings() -> None:
    old = squares(
        (0, 0), uuid=["x"], objektart=["Gebaeude"], grund_aenderung=["Real"], herkunft_jahr=[2016]
    )
    new = squares(
        (0, 0),
        (100, 0),
        (200, 0),
        (300, 0),
        (400, 0),
        uuid=["x", "built", "too old", "under construction", "not real"],
        objektart=["Gebaeude", "Gebaeude", "Gebaeude", "Im Bau", "Gebaeude"],
        grund_aenderung=["Real", "Real", "Real", "Real", "Verbessert"],
        herkunft_jahr=[2016, 2021, 2019, 2021, 2021],
    )
    ref, ign = label_changes(old, new, PAIR)
    assert ref.uuid.tolist() == ["built"]
    assert sorted(ign.uuid) == ["not real", "too old", "under construction"]


def test_national_labels_and_tile_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = squares((2600000, 1200000), uuid=["x"], objektart=["Gebaeude"], herkunft_jahr=[2016])
    new = squares(
        (2600000, 1200000), (2600100, 1200000), uuid=["x", "y"], objektart=["Gebaeude"] * 2
    ).assign(grund_aenderung="Real", herkunft_jahr=[2016, 2021])
    monkeypatch.setattr(labels, "DATA", tmp_path)
    monkeypatch.setattr(labels, "footprints", lambda r, *_: old if r == PAIR["r1"] else new)
    labels.national([PAIR], {}, {})
    stats = labels.national([PAIR], {}, {(2600, 1200): {2019, 2022}})[PAIR["pair"]][2]
    assert stats.to_dict("records") == [
        {"n_bld": 2, "n_new": 1, "n_dem": 0, "n_change": 1, "has_pair": True}
    ]
