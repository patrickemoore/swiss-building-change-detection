import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from src.config import STAC
from src.conftest import fake_web, zipped
from src.s1_sources import footprints, imagery, tiles

SHP = "tlm_2056_5728.shp.zip"
ITEMS = {"swissimage-dop10": "swissimage-dop10_2019_2600-1200", "swisstlm3d": "swisstlm3d_2023-03"}


def test_catalog_footprints_and_tiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (footprints, tiles, imagery):
        monkeypatch.setattr(module, "DATA" if module != imagery else "TILES", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    cols = {"UUID": ["a"], "OBJEKTART": ["Gebaeude"], "GRUND_AEND": ["Real"], "HERKUNFT_J": [2021]}
    gpd.GeoDataFrame(cols, geometry=[box(0, 0, 9, 9)], crs=2056).to_file(
        tmp_path / "TLM_GEBAEUDE_FOOTPRINT.shp"
    )
    bodies = {
        f"{STAC}/collections/ch.swisstopo.{c}/items": json.dumps(
            {"features": [{"id": i, "assets": {"a": {"href": SHP}}}], "links": []}
        ).encode()
        for c, i in ITEMS.items()
    }
    bodies[SHP] = zipped(
        {f"x/{p.name}": p.read_bytes() for p in tmp_path.glob("TLM_*")} | {"x/a.txt": b""}
    )
    fake_web(monkeypatch, {**bodies, "bad": b"<"}, footprints, tiles)
    avail, tlm, years = tiles.catalog()
    assert (
        (avail, tlm, years) == ({(2600, 1200): {2019}}, {"2023-03": SHP}, {2019}) == tiles.catalog()
    )
    for _ in range(2):
        assert footprints.footprints("2023-03", (0, 0, 9, 9), tlm).uuid.tolist() == ["a"]
    assert (
        footprints.all_digitising_counts(tlm)
        == footprints.all_digitising_counts(tlm)
        == {"2023-03": {2021: 1}}
    )
    with pytest.raises(RuntimeError):
        tiles.get_json("bad")
    with rasterio.open(tmp_path / "t.tif", "w", width=4, height=4, count=3, dtype="uint8") as dst:
        dst.write(np.full((3, 4, 4), 7, np.uint8))
    monkeypatch.setattr(imagery, "tile_href", lambda *_: str(tmp_path / "t.tif"))
    assert tiles.tile_href((2600, 1200), 2019).endswith("_2056.tif")
    imagery.fetch_tiles([(2600, 1200)], [2019], avail)
    imagery.fetch_tile((2600, 1200), 2019)
    assert np.load(imagery.tile_file((2600, 1200), 2019)).max() == 7
