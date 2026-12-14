from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from src.s2_dataset import select


def test_training_tiles_and_folds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(select, "DATA", tmp_path)
    monkeypatch.setattr(select, "N_RURAL", 2)
    n = [5, 3, 0, 0, 0, 0]
    stats = pd.DataFrame(
        {"x": range(2600, 2720, 20), "y": 1200, "n_new": n, "n_dem": 0, "n_change": n}
    ).assign(n_bld=[200, 200, 200, 200, 10, 10], has_pair=True)
    national = {"p": (gpd.GeoDataFrame(), gpd.GeoDataFrame(), stats.set_index(["x", "y"]))}
    tiles = select.training_tiles(national)
    assert tiles.equals(select.training_tiles(national))
    assert tiles.role.value_counts().to_dict() == {"change": 2, "negative": 2, "rural": 2}
    assert set(select.train_set(tiles, {}, national).fold.values()) == {0, 1, 2}
