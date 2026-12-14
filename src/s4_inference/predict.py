"""Inference on tiles and boxes, and vectorising the class rasters."""

from collections.abc import Iterable, Sequence

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
import torch
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape
from torch import nn
from tqdm.auto import tqdm

from src.aliases import U8, Key
from src.config import DEVICE, MIN_AREA, NAMES, RES, TP, WIN
from src.s1_sources.imagery import recolour, tile
from src.s1_sources.tiles import tile_transform
from src.s2_dataset.sampling import norm

Probs = npt.NDArray[np.float32]


def tile_pair(
    key: Key, ya: int, yb: int, lut_a: torch.Tensor, lut_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A tile at two dates as normalised tensors on the device, each recoloured by its table."""
    a = recolour(torch.from_numpy(np.asarray(tile(key, ya))).to(DEVICE)[None], lut_a)
    b = recolour(torch.from_numpy(np.asarray(tile(key, yb))).to(DEVICE)[None], lut_b)
    return norm(a.float() / 255), norm(b.float() / 255)


def tta_softmax(models: Sequence[nn.Module], a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Softmax probabilities averaged over the models, the image and its two flips."""
    p = torch.zeros((), device=DEVICE)
    with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
        for m in models:
            p = p + m(a, b).float().softmax(1)
            p = p + m(a.flip(-1), b.flip(-1)).float().softmax(1).flip(-1)
            p = p + m(a.flip(-2), b.flip(-2)).float().softmax(1).flip(-2)
    return p[0] / (3 * len(models))


@torch.no_grad()
def predict_tile(
    models: Sequence[nn.Module],
    key: Key,
    ya: int,
    yb: int,
    lut_a: torch.Tensor,
    lut_b: torch.Tensor,
) -> Probs:
    """Class probabilities of one tile, 3 x TP x TP, from four overlapping windows."""
    a, b = tile_pair(key, ya, yb, lut_a, lut_b)
    prob = torch.zeros(3, TP, TP, device=DEVICE)
    cnt = torch.zeros(TP, TP, device=DEVICE)
    for r in {0, TP - WIN}:
        for c in {0, TP - WIN}:
            win = (slice(None), slice(None), slice(r, r + WIN), slice(c, c + WIN))
            prob[:, r : r + WIN, c : c + WIN] += tta_softmax(models, a[win], b[win])
            cnt[r : r + WIN, c : c + WIN] += 1
    out: Probs = (prob / cnt).cpu().numpy()
    return out


def vectorize(pred: U8, prob: Probs, key: Key) -> gpd.GeoDataFrame:
    """Connected change blobs of a tile as polygons with their mean probability."""
    recs = []
    for cls in (1, 2):
        lab, n = ndimage.label(ndimage.binary_opening(pred == cls))
        if n:
            conf = ndimage.mean(prob[cls], lab, np.arange(1, n + 1))
            for geom, v in shapes(
                lab.astype(np.int32), mask=lab > 0, transform=tile_transform(key)
            ):
                recs.append((NAMES[cls], float(conf[int(v) - 1]), shape(geom)))
    gdf = gpd.GeoDataFrame(recs, columns=["change", "confidence", "geometry"], crs=2056)
    gdf["geometry"] = gdf.geometry.simplify(RES / 2)
    return gdf[gdf.area >= MIN_AREA]


def merge_class(g: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
    """Glue the detections of one class that tile borders cut apart back together."""
    u = shapely.get_parts(shapely.union_all(g.geometry.buffer(RES).values))
    m = gpd.GeoDataFrame({"change": [name] * len(u)}, geometry=list(u), crs=2056)
    j = gpd.sjoin(g[["confidence", "geometry"]], m[["geometry"]], predicate="intersects")
    m["confidence"] = j.groupby("index_right").confidence.mean().round(3)
    m["geometry"] = m.buffer(-RES)
    return m


def merge_seams(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Merge tile seams for both classes."""
    parts = [
        merge_class(gdf[gdf.change == n], n)
        for n in ("new", "demolished")
        if (gdf.change == n).any()
    ]
    out = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=2056) if parts else gdf
    out["area_m2"] = out.area.round(1)
    return out[out.area >= MIN_AREA].reset_index(drop=True)


def predict_tiles(
    models: Sequence[nn.Module],
    keys: Iterable[Key],
    ya: int,
    yb: int,
    lut_a: torch.Tensor,
    lut_b: torch.Tensor,
    name: str = "tiles",
) -> tuple[gpd.GeoDataFrame, dict[Key, U8]]:
    """Predict tiles and return detections merged across tile edges, and class rasters per tile."""
    polys, preds = [], {}
    for k in tqdm(list(keys), desc=name):
        prob = predict_tile(models, k, ya, yb, lut_a, lut_b)
        preds[k] = prob.argmax(0).astype(np.uint8)
        polys.append(vectorize(preds[k], prob, k))
    return merge_seams(gpd.GeoDataFrame(pd.concat(polys, ignore_index=True), crs=2056)), preds
