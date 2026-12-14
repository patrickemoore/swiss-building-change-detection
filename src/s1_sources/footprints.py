"""swissTLM3D building footprints, their overlap, and the pairing of flights with releases."""

import io
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import requests
import shapely

from src.aliases import Avail, BBox, Counts, Key, Pair, Releases
from src.config import (
    ABSORBED,
    CYCLE,
    DATA,
    FIRST_FLIGHT,
    LEAK,
    MIN_DENSITY,
    SETTLED,
    STORE_BLOCK,
)
from src.util import log


class HttpRangeFile(io.RawIOBase):
    """Seekable read only file over HTTP range requests, so zipfile can read one remote member."""

    def __init__(self, url: str) -> None:
        """Open the remote file and read its size."""
        self.url, self.pos, self.session = url, 0, requests.Session()
        self.size = int(self.session.head(url, timeout=60).headers["content-length"])

    def readable(self) -> bool:
        """Always true."""
        return True

    def seekable(self) -> bool:
        """Always true."""
        return True

    def tell(self) -> int:
        """Current position."""
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move the cursor, absolute, relative or from the end."""
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        """Fetch exactly the requested byte range."""
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        r.raise_for_status()
        b[: len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def extract_member(z: zipfile.ZipFile, member: str, target: Path) -> None:
    """Stream one archive member to disk unless it is already there."""
    if target.exists() and target.stat().st_size == z.getinfo(member).file_size:
        return
    log("extracting", member)
    with z.open(member) as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst, 8 << 20)


def footprint_shapefiles(release: str, tlm: Releases) -> list[Path]:
    """The footprint shapefile parts of a release, extracted from the remote archive once."""
    dest = DATA / f"swisstlm3d_{release}_footprints"
    dest.mkdir(exist_ok=True)
    if not list(dest.glob("*.shp")):
        z = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(tlm[release]), 8 << 20))
        for n in z.namelist():
            if re.search(r"TLM_GEBAEUDE_FOOTPRINT[^/]*\.(shp|shx|dbf|prj|cpg)$", n, re.IGNORECASE):
                extract_member(z, n, dest / Path(n).name)
    return sorted(dest.glob("*.shp"))


def clean_footprints(gdf: pd.DataFrame) -> gpd.GeoDataFrame:
    """Harmonise column names, drop z, make geometries valid, drop seam duplicates."""
    gdf = gpd.GeoDataFrame(gdf).set_crs(2056, allow_override=True).reset_index(drop=True)
    gdf.columns = [c.lower() for c in gdf.columns]
    gdf = gdf.rename(columns={"grund_aend": "grund_aenderung", "herkunft_j": "herkunft_jahr"})
    gdf["geometry"] = shapely.make_valid(shapely.force_2d(gdf.geometry.values))
    gdf = gdf.drop_duplicates("uuid")
    return gdf[["uuid", "objektart", "grund_aenderung", "herkunft_jahr", "geometry"]].reset_index(
        drop=True
    )


def footprint_store(release: str, tlm: Releases) -> Path:
    """National footprints of a release as an indexed GeoPackage, converted once in blocks."""
    out = DATA / f"swisstlm3d_{release}_footprints.gpkg"
    if out.exists():
        return out
    tmp, written = out.with_name("partial_" + out.name), 0
    tmp.unlink(missing_ok=True)
    for p in footprint_shapefiles(release, tlm):
        for start in range(0, pyogrio.read_info(p)["features"], STORE_BLOCK):
            part = clean_footprints(
                pyogrio.read_dataframe(p, skip_features=start, max_features=STORE_BLOCK)
            )
            pyogrio.write_dataframe(
                part, tmp, layer="footprints", driver="GPKG", append=written > 0
            )
            written += len(part)
            log(f"{release}: {written} footprints stored")
    tmp.rename(out)
    return out


def footprints(release: str, bbox: BBox, tlm: Releases) -> gpd.GeoDataFrame:
    """Footprints of a release inside a bbox, without duplicates along the shapefile seams."""
    gdf: gpd.GeoDataFrame = pyogrio.read_dataframe(footprint_store(release, tlm), bbox=bbox)
    return gdf.drop_duplicates("uuid").reset_index(drop=True)


def coverage(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame) -> "pd.Series[float]":
    """Share of each polygon in a that is covered by the polygons in b."""
    pairs = gpd.sjoin(a[["geometry"]], b[["geometry"]], predicate="intersects", how="inner")
    inside = shapely.covered_by(
        np.asarray(a.geometry.loc[pairs.index]), np.asarray(b.geometry.loc[pairs.index_right])
    )
    full = pd.Series(inside.tolist(), index=pairs.index, dtype=bool).groupby(level=0).any()
    whole = full.index[full]
    rest = pairs[~pairs.index.isin(whole)]
    ga, gb = np.asarray(a.geometry.loc[rest.index]), np.asarray(b.geometry.loc[rest.index_right])
    pieces = pd.Series(shapely.intersection(ga, gb).tolist(), index=rest.index)
    area = pieces.groupby(level=0).agg(lambda g: shapely.area(shapely.union_all(g.to_numpy())))
    cov = area.reindex(a.index, fill_value=0.0) / a.area
    return cov.mask(cov.index.isin(whole), 1.0).astype(float)


def digitising_counts(release: str, tlm: Releases) -> dict[int, int]:
    """National footprint counts per digitising year of a release, from the attributes alone."""
    counts: Counter[int] = Counter()
    for p in footprint_shapefiles(release, tlm):
        src = pyogrio.read_dataframe(p, read_geometry=False, columns=["HERKUNFT_J"]).HERKUNFT_J
        counts.update(
            pd.to_numeric(src, errors="coerce").dropna().astype(int).value_counts().to_dict()
        )
    return {int(y): int(n) for y, n in counts.items() if y >= FIRST_FLIGHT}


def all_digitising_counts(tlm: Releases) -> Counts:
    """Footprint counts per release and digitising year, cached."""
    cache = DATA / "tlm_flight_counts.json"
    if not cache.exists():
        cache.write_text(json.dumps({r: digitising_counts(r, tlm) for r in sorted(tlm)}))
    return {r: {int(y): n for y, n in c.items()} for r, c in json.loads(cache.read_text()).items()}


def release_for_flight(year: int, counts: Counts) -> str | None:
    """The release in which a flight is digitised, with most of its peak count and no growth after."""
    rels = sorted(counts)
    n = [counts[r].get(year, 0) for r in rels]
    for i, r in enumerate(rels[:-1]):
        if n[i] and n[i] >= ABSORBED * max(n) and n[i + 1] <= SETTLED * n[i]:
            return r
    return None


def flight_density(year: int, counts: Counts, avail: Avail) -> float:
    """Digitised footprints per flown tile of a flight year, to tell whether it was digitised at all."""
    return max(c.get(year, 0) for c in counts.values()) / max(
        sum(year in v for v in avail.values()), 1
    )


def barely_digitised(release: str, counts: Counts) -> set[int]:
    """Flight years a release holds too little of for its footprints to reflect them yet."""
    peak = {y: max(c.get(y, 0) for c in counts.values()) for y in range(2015, 2040)}
    return {y for y, n in peak.items() if counts[release].get(y, 0) <= LEAK * n}


def flight_pairs(counts: Counts, avail: Avail, flown: set[int]) -> list[Pair]:
    """Flight pairs one cycle apart whose first release holds almost none of the second flight."""
    rel = {
        y: release_for_flight(y, counts)
        for y in flown
        if flight_density(y, counts, avail) >= MIN_DENSITY
    }
    pairs = []
    for t1 in sorted(rel):
        r1, r2 = rel[t1], rel.get(t1 + CYCLE)
        if r1 and r2 and t1 + CYCLE in barely_digitised(r1, counts):
            unseen = barely_digitised(r2, counts)
            pairs.append(
                Pair(pair=f"{t1}_{t1 + CYCLE}", t1=t1, t2=t1 + CYCLE, r1=r1, r2=r2, unseen=unseen)
            )
    return pairs


def tile_fits(key: Key, p: Pair, avail: Avail) -> bool:
    """Whether the flights of a tile from T1 on that the second release reflects are just T1 and T2."""
    flights = {
        y for y in avail.get(key, ()) if p["t1"] <= y < int(p["r2"][:4]) and y not in p["unseen"]
    }
    return flights == {p["t1"], p["t2"]}
