"""The federal register of buildings and dwellings, GWR, as a second yardstick."""

import shutil
import zipfile
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import box

from src.aliases import Key, Pair
from src.config import (
    DATA,
    GWR_STANDING,
    GWR_URL,
    MIN_AREA,
    REBUILD_M,
    RETAINED,
    SKIP_OBJEKTART,
)

from .footprints import coverage


def gwr_table() -> Path:
    """The national register table, downloaded and unpacked once."""
    csv = DATA / "gwr" / "ch" / "gebaeude_batiment_edificio.csv"
    if not csv.exists():
        z = DATA / "gwr" / "ch.zip"
        z.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(GWR_URL, stream=True, timeout=120) as r, z.open("wb") as f:
            shutil.copyfileobj(r.raw, f, 8 << 20)
        zipfile.ZipFile(z).extractall(csv.parent)
    return csv


@cache
def register_table() -> pd.DataFrame:
    """Status, construction and demolition year, area and position of every register building."""
    cols = ["EGID", "GSTAT", "GBAUJ", "GABBJ", "GAREA", "GKODE", "GKODN"]
    g = pd.read_csv(gwr_table(), sep="	", usecols=cols, low_memory=False).dropna(
        subset=["GKODE", "GKODN"]
    )
    return g.reset_index(drop=True)


def register_points(keys: Iterable[Key]) -> gpd.GeoDataFrame:
    """Register buildings on some tiles as points."""
    g = register_table()
    code = (g.GKODE // 1000).astype(int) * 10_000 + (g.GKODN // 1000).astype(int)
    g = g[code.isin([x * 10_000 + y for x, y in keys])]
    return gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(g.GKODE, g.GKODN), crs=2056).reset_index(
        drop=True
    )


def containing(polys: gpd.GeoDataFrame, points: gpd.GeoDataFrame) -> pd.Index:
    """Index of the polygons that contain at least one of the points."""
    return gpd.sjoin(polys[["geometry"]], points[["geometry"]], predicate="contains").index.unique()


def retained_footprints(fp1: gpd.GeoDataFrame, fp2: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Footprints of the first release that the second still shows, which a TLM diff can never flag."""
    return fp1[(coverage(fp1, fp2) >= RETAINED) & ~fp1.objektart.isin(SKIP_OBJEKTART)]


def register_demolitions(
    p: Pair, pts: gpd.GeoDataFrame, retained: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Register demolitions in retained footprints, demolished if before T2 and masked if in T2."""
    razed = containing(retained, pts[pts.GABBJ.between(p["t1"], p["t2"] - 1)])
    late = containing(retained, pts[pts.GABBJ == p["t2"]]).difference(razed)
    return (
        retained.loc[razed].assign(change="demolished", case="register demolition"),
        retained.loc[late].assign(case="demolition dated in the T2 year"),
    )


def contradicted(
    p: Pair, ref: gpd.GeoDataFrame, pts: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """TLM labels the register contradicts, such as old buildings marked new or standing ones marked demolished."""
    old = pts[pts.GBAUJ < p["t1"] - 1]
    standing = pts[(pts.GSTAT == GWR_STANDING) & pts.GABBJ.isna()]
    n1 = containing(ref[ref.change == "new"], old)
    b1 = containing(ref[ref.change == "demolished"], standing)
    return (
        ref.loc[n1].assign(case="new but built long before T1"),
        ref.loc[b1].assign(case="demolished but still standing"),
    )


def rebuild_sites(
    p: Pair, pts: gpd.GeoDataFrame, fp1: gpd.GeoDataFrame, fp2: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Rebuild sites, where a completion lies near a demolition, as their footprints plus a disc around them."""
    built = pts[pts.GBAUJ.between(p["t1"] + 1, p["t2"])]
    razed = pts[pts.GABBJ.between(p["t1"], p["t2"])]
    razed = razed.set_geometry(razed.buffer(REBUILD_M))
    near = gpd.sjoin(built[["geometry"]], razed[["geometry"]], predicate="within")
    sites = built.loc[near.index.unique()]
    fps = pd.concat([fp1.loc[containing(fp1, sites)], fp2.loc[containing(fp2, sites)]])
    geoms = list(fps.geometry) + list(sites.buffer(8))
    return gpd.GeoDataFrame({"case": ["rebuild site"] * len(geoms)}, geometry=geoms, crs=2056)


def unmapped_completions(
    p: Pair, pts: gpd.GeoDataFrame, fp1: gpd.GeoDataFrame, fp2: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Completions in no footprint of either release, as a square of their registered area."""
    built = pts[pts.GBAUJ.between(p["t1"] + 1, p["t2"]) & pts.GAREA.ge(MIN_AREA)]
    mapped = set(
        gpd.sjoin(
            built[["geometry"]], pd.concat([fp1, fp2])[["geometry"]], predicate="within"
        ).index
    )
    u = built[~built.index.isin(mapped)]
    half = np.sqrt(u.GAREA) / 2
    squares = [
        box(x - h, y - h, x + h, y + h)
        for x, y, h in zip(u.geometry.x, u.geometry.y, half, strict=True)
    ]
    return gpd.GeoDataFrame({"case": ["unmapped completion"] * len(u)}, geometry=squares, crs=2056)


def reconcile(
    p: Pair,
    ref: gpd.GeoDataFrame,
    ign: gpd.GeoDataFrame,
    pts: gpd.GeoDataFrame,
    fp1: gpd.GeoDataFrame,
    fp2: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """TLM labels minus contradicted ones, plus register demolitions, doubtful ones masked."""
    d1, d2 = register_demolitions(p, pts, retained_footprints(fp1, fp2))
    n1, b1 = contradicted(p, ref, pts)
    keep = ref.drop(index=n1.index.union(b1.index)).assign(case="tlm")
    sites = rebuild_sites(p, pts, fp1, fp2)
    sites = sites[~sites.intersects(shapely.union_all(keep.geometry.values))]
    d1 = d1[~d1.intersects(shapely.union_all(sites.geometry.values))] if len(sites) else d1
    changes = gpd.GeoDataFrame(pd.concat([keep, d1], ignore_index=True), crs=2056)
    masks = [
        ign.assign(case="tlm masked"),
        d2,
        n1,
        b1,
        sites,
        unmapped_completions(p, pts, fp1, fp2),
    ]
    masked = gpd.GeoDataFrame(
        pd.concat([m[["case", "geometry"]] for m in masks], ignore_index=True), crs=2056
    )
    return changes[changes.area >= MIN_AREA].reset_index(drop=True), masked
