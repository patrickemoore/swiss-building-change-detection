"""Change labels from the difference of two TLM releases, nationally and as tile rasters."""

from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from rasterio.features import rasterize

from src.aliases import U8, Avail, BBox, Key, Pair, PairLabels, Releases
from src.config import DATA, LABELS, MAX_OVERLAP, MIN_AREA, SKIP_OBJEKTART, SWITZERLAND, TP
from src.s1_sources.footprints import coverage, footprints, tile_fits
from src.s1_sources.tiles import key_of, tile_box, tile_transform
from src.util import log


def change_candidates(old: gpd.GeoDataFrame, new: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """New and demolished footprint candidates between two releases."""
    cov_new, cov_old = coverage(new, old), coverage(old, new)
    parts = [
        new[cov_new < MAX_OVERLAP].assign(change="new"),
        old[cov_old < MAX_OVERLAP].assign(change="demolished"),
    ]
    cand = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=2056)
    return cand[cand.area >= MIN_AREA].reset_index(drop=True)


def label_changes(
    old: gpd.GeoDataFrame, new: gpd.GeoDataFrame, p: Pair
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Split the candidates of a pair into labels and masked footprints using the TLM attributes."""
    cand = change_candidates(old, new)
    is_new = cand.change == "new"
    src = pd.to_numeric(cand.herkunft_jahr, errors="coerce")
    real = cand.grund_aenderung.fillna("Real").eq("Real")
    ok = ~is_new | (real & (src.isna() | ((src > p["t1"]) & (src <= p["t2"]))))
    ok &= ~cand.objektart.isin(SKIP_OBJEKTART)
    cand["area_m2"] = cand.area.round(1)
    return cand[ok].reset_index(drop=True), cand[~ok].reset_index(drop=True)


def chunks(bbox: BBox, km: int = 50) -> list[BBox]:
    """Square chunks of a side in km covering a bbox."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    step = km * 1000
    return [
        (cx, cy, min(cx + step, x1), min(cy + step, y1))
        for cx in range(x0, x1, step)
        for cy in range(y0, y1, step)
    ]


def label_chunk(
    bbox: BBox, p: Pair, tlm: Releases
) -> tuple[gpd.GeoDataFrame | None, gpd.GeoDataFrame | None, Counter[Key]]:
    """Labels, masked footprints and building counts per tile for one chunk of a pair."""
    old, new = footprints(p["r1"], bbox, tlm), footprints(p["r2"], bbox, tlm)
    pts = new.representative_point()
    inside = (pts.x >= bbox[0]) & (pts.x < bbox[2]) & (pts.y >= bbox[1]) & (pts.y < bbox[3])
    counts = Counter(key_of(x, y) for x, y in zip(pts.x[inside], pts.y[inside], strict=True))
    ref, ign = label_changes(old, new, p) if len(old) and len(new) else (None, None)
    n_labels = 0 if ref is None else len(ref)
    log(f"{p['pair']} chunk {bbox[0]},{bbox[1]}: {len(new)} buildings, {n_labels} labels")
    return ref, ign, counts


def write_national_labels(p: Pair, tlm: Releases, out: Path, stats: Path) -> None:
    """Label the country chunk by chunk, and write labels, masked footprints and buildings per tile."""
    refs, igns, counts = [], [], Counter[Key]()
    for bbox in chunks(SWITZERLAND):
        ref, ign, c = label_chunk(bbox, p, tlm)
        refs.append(ref)
        igns.append(ign)
        counts.update(c)
    gpd.GeoDataFrame(pd.concat(refs, ignore_index=True), crs=2056).drop_duplicates("uuid").to_file(
        out, layer="changes"
    )
    gpd.GeoDataFrame(pd.concat(igns, ignore_index=True), crs=2056).drop_duplicates("uuid").to_file(
        out, layer="ignore"
    )
    rows = [(k[0], k[1], n) for k, n in counts.items()]
    pd.DataFrame(rows, columns=["x", "y", "n_bld"]).to_csv(stats, index=False)


def national_labels(p: Pair, tlm: Releases) -> PairLabels:
    """National labels, masked footprints and buildings per tile of a pair, cached."""
    tag = f"{p['pair']}_{p['r1']}_{p['r2']}"
    out, stats = DATA / f"labels_national_{tag}.gpkg", DATA / f"national_tile_stats_{tag}.csv"
    if not out.exists():
        write_national_labels(p, tlm, out, stats)
    changes = pyogrio.read_dataframe(out, layer="changes")
    return changes, pyogrio.read_dataframe(out, layer="ignore"), pd.read_csv(stats)


def tile_stats(
    ref: gpd.GeoDataFrame, buildings: pd.DataFrame, p: Pair, avail: Avail
) -> pd.DataFrame:
    """Label counts per tile joined to the building counts, with the pair membership of the tile."""
    pts = ref.representative_point()
    keys = pd.DataFrame(
        {"x": (pts.x // 1000).astype(int), "y": (pts.y // 1000).astype(int), "change": ref.change}
    )
    n = pd.crosstab([keys.x, keys.y], keys.change)
    n = n.reindex(columns=["new", "demolished"], fill_value=0).rename(
        columns={"new": "n_new", "demolished": "n_dem"}
    )
    stats = buildings.set_index(["x", "y"]).join(n).fillna(0).astype(int)
    stats["n_change"] = stats.n_new + stats.n_dem
    stats["has_pair"] = [tile_fits(k, p, avail) for k in stats.index]
    return stats


def national(pairs: list[Pair], tlm: Releases, avail: Avail) -> dict[str, PairLabels]:
    """Labels, masked footprints and tile statistics for every pair."""
    out = {}
    for p in pairs:
        ref, ign, buildings = national_labels(p, tlm)
        stats = tile_stats(ref, buildings, p, avail)
        out[p["pair"]] = (ref, ign, stats)
        in_pair = int(stats.has_pair.sum())
        with_change = int(((stats.n_change > 0) & stats.has_pair).sum())
        log(
            f"{p['pair']}: labels {ref.change.value_counts().to_dict()}, masked {len(ign)}, "
            f"tiles with buildings {len(stats)}, in the pair {in_pair}, with change {with_change}"
        )
    return out


def rasterize_into(lab: U8, g: gpd.GeoDataFrame, val: int, key: Key) -> None:
    """Burn the polygons that touch a tile into its raster with one value."""
    g = g.iloc[g.sindex.query(tile_box(key), predicate="intersects")]
    if len(g):
        rasterize(
            zip(g.geometry, [val] * len(g), strict=True), out=lab, transform=tile_transform(key)
        )


def make_label(key: Key, ref: gpd.GeoDataFrame, ign: gpd.GeoDataFrame) -> U8:
    """Label raster of a tile with 0 for no change, 1 for new, 2 for demolished and 255 for masked."""
    lab = np.zeros((TP, TP), np.uint8)
    rasterize_into(lab, ign, 255, key)
    rasterize_into(lab, ref[ref.change == "demolished"], 2, key)
    rasterize_into(lab, ref[ref.change == "new"], 1, key)
    return lab


def train_label(key: Key, pair: str, labels_of_pair: PairLabels) -> U8:
    """Memory mapped training label of a tile from the national labels of its pair, cached on disk."""
    p = LABELS / pair / f"{key[0]}_{key[1]}.npy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, make_label(key, labels_of_pair[0], labels_of_pair[1]))
    arr: U8 = np.load(p, mmap_mode="r")
    return arr
