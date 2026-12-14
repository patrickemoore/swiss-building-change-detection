"""The 1 km tile grid and the swisstopo STAC listings."""

import json
import re
import time
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import requests
from affine import Affine
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from src.aliases import Avail, BBox, Key, Releases
from src.config import BLOCK_KM, DATA, RES, STAC
from src.util import log

# a STAC item reduced to its id and asset URLs, or a cached triple of x, y and year
Item = dict[str, Any] | list[int]


def tile_transform(key: Key) -> Affine:
    """Affine transform of a tile at the working resolution."""
    transform: Affine = from_origin(key[0] * 1000, key[1] * 1000 + 1000, RES, RES)
    return transform


def tile_box(key: Key) -> Polygon:
    """Polygon of a tile."""
    return box(key[0] * 1000, key[1] * 1000, key[0] * 1000 + 1000, key[1] * 1000 + 1000)


def tiles_in(bbox: BBox) -> list[Key]:
    """Keys of the tiles whose lower left corner lies inside a bbox."""
    xs = range(int(bbox[0] // 1000), int(bbox[2] // 1000))
    ys = range(int(bbox[1] // 1000), int(bbox[3] // 1000))
    return [(x, y) for x in xs for y in ys]


def key_of(x: float, y: float) -> Key:
    """Key of the tile containing a point."""
    return int(x // 1000), int(y // 1000)


def block_of(key: Key) -> Key:
    """Region block of a tile."""
    return key[0] // BLOCK_KM, key[1] // BLOCK_KM


def neighbourhood(keys: Iterable[Key], km: int) -> set[Key]:
    """All keys within a distance of a set of keys, in whole tiles."""
    return {
        (x + dx, y + dy) for x, y in keys for dx in range(-km, km + 1) for dy in range(-km, km + 1)
    }


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
    """GET a JSON document, retrying a few times."""
    for attempt in range(5):
        try:
            return requests.get(url, params=params, timeout=60).json()
        except (requests.RequestException, ValueError) as e:
            log("retry", attempt, e)
            time.sleep(5)
    msg = f"giving up on {url}"
    raise RuntimeError(msg)


def stac_items(collection: str, tag: str = "all") -> list[Item]:
    """All items of a STAC collection, following pagination, cached on disk."""
    cache = DATA / f"stac_{collection}_{tag}.json"
    if cache.exists():
        items: list[Item] = json.loads(cache.read_text())
        return items
    url: str | None = f"{STAC}/collections/{collection}/items"
    params: dict[str, Any] | None = {"limit": 100}
    items = []
    while url:
        js = get_json(url, params)
        items += [
            {"id": f["id"], "assets": [a["href"] for a in f["assets"].values()]}
            for f in js["features"]
        ]
        url = next((link["href"] for link in js["links"] if link["rel"] == "next"), None)
        params = None
    cache.write_text(json.dumps(items))
    return items


def parse_tile_id(item_id: str) -> tuple[int, int, int] | None:
    """The x, y and year of a SWISSIMAGE item id, or None."""
    m = re.search(r"_(\d{4})_(\d{4})-(\d{4})$", item_id)
    return (int(m.group(2)), int(m.group(3)), int(m.group(1))) if m else None


def flight_years(items: Iterable[Item]) -> Avail:
    """The flight years of every tile in the SWISSIMAGE listing, maybe cached as triples."""
    years: Avail = defaultdict(set)
    for it in items:
        t = (it[0], it[1], it[2]) if isinstance(it, list) else parse_tile_id(it["id"])
        if t:
            years[(t[0], t[1])].add(t[2])
    return years


def tile_href(key: Key, year: int) -> str:
    """Download URL of the 10 cm asset of a tile."""
    stem = f"swissimage-dop10_{year}_{key[0]}-{key[1]}"
    return f"https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10/{stem}/{stem}_0.1_2056.tif"


def tlm_archives(items: Iterable[Item]) -> Releases:
    """The shapefile archive URL of every release in the TLM listing."""
    out = {}
    for it in items:
        if isinstance(it, dict):
            shp = [a for a in it["assets"] if a.endswith("_2056_5728.shp.zip")]
            if shp:
                out[it["id"].split("_", 1)[1]] = shp[0]
    return out


def catalog() -> tuple[Avail, Releases, set[int]]:
    """Flight years per tile, shapefile archive per TLM release, and all flight years."""
    avail = flight_years(stac_items("ch.swisstopo.swissimage-dop10"))
    tlm = tlm_archives(stac_items("ch.swisstopo.swisstlm3d"))
    return avail, tlm, {y for v in avail.values() for y in v}
