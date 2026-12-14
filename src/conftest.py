"""A small synthetic scene of three tiles and a fake web shared by the tests."""

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
from shapely.geometry import box

from src.aliases import Pair
from src.config import TP
from src.s1_sources import imagery
from src.s2_dataset import labels
from src.s2_dataset.select import TrainSet

PAIR = Pair(pair="2019_2022", t1=2019, t2=2022, r1="2023-03", r2="2025-03", unseen=set())
KEYS = [(2600, 1200), (2610, 1200), (2620, 1200)]
NEW = gpd.GeoDataFrame(
    {"uuid": ["a", "b", "c"], "objektart": "Gebaeude", "change": "new"},
    geometry=[box(x * 1000 + 300, y * 1000 + 300, x * 1000 + 340, y * 1000 + 330) for x, y in KEYS],
    crs=2056,
)


class Reply:
    """A response with a body as content, as a raw stream and as JSON."""

    def __init__(self, body: bytes) -> None:
        """Keep the body."""
        self.content, self.raw, self.headers = body, io.BytesIO(body), {"content-length": len(body)}

    def json(self) -> Any:  # noqa: ANN401
        """The body as JSON."""
        return json.loads(self.content)

    def raise_for_status(self) -> None:
        """Never fails."""

    def __enter__(self) -> Self:
        """Itself."""
        return self

    def __exit__(self, *_: object) -> None:
        """Nothing to close."""


def fake_web(monkeypatch: pytest.MonkeyPatch, bodies: dict[str, bytes], *modules: object) -> None:
    """Serve the bodies by URL, with byte ranges, to the requests of some modules."""

    def get(url: str, headers: dict[str, str] | None = None, **_: object) -> Reply:
        body = bodies[url]
        if headers:
            lo, hi = (int(v) for v in headers["Range"][6:].split("-"))
            body = body[lo : hi + 1]
        return Reply(body)

    web = SimpleNamespace(get=get, head=get, RequestException=requests.RequestException)
    web.Session = lambda: web
    for m in modules:
        monkeypatch.setattr(m, "requests", web)


def zipped(files: dict[str, bytes]) -> bytes:
    """A zip archive of some named files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


@pytest.fixture
def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TrainSet:
    """Tiles with one new building each, which appears as a bright patch in the second flight."""
    monkeypatch.setattr(imagery, "TILES", tmp_path / "tiles")
    monkeypatch.setattr(labels, "LABELS", tmp_path / "labels")
    imagery.tile.cache_clear()
    for k in KEYS:
        for year in (PAIR["t1"], PAIR["t2"]):
            arr = np.zeros((3, TP, TP), np.uint8)
            arr[:, 1340:1400, 600:680] = 200 if year == PAIR["t2"] else 0
            imagery.tile_file(k, year).parent.mkdir(parents=True, exist_ok=True)
            np.save(imagery.tile_file(k, year), arr)
    ign = gpd.GeoDataFrame({"case": ["masked"]}, geometry=[box(2600900, 1200900, 2600910, 1200910)])
    return TrainSet(
        KEYS,
        dict.fromkeys(KEYS, PAIR["pair"]),
        {k: i for i, k in enumerate(KEYS)},
        {PAIR["pair"]: PAIR},
        {PAIR["pair"]: (NEW, ign.set_crs(2056), pd.DataFrame())},
        {PAIR["pair"]: imagery.identity_lut()},
    )
