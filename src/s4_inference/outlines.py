"""Building outlines, from a segmentation model, the gate it provides and right angle snapping."""

import math
import random
from collections.abc import Iterable, Mapping

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
import shapely.affinity
import torch
from affine import Affine
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import Polygon, shape
from shapely.geometry.base import BaseGeometry

from src.aliases import F32, U8, BBox, Key, Releases
from src.config import (
    BATCH,
    BUILDING_P,
    BUILDING_STEPS,
    DATA,
    DEVICE,
    MIN_AREA,
    MIN_EDGE_M,
    MODELS,
    N_BUILDING_TILES,
    NO_BUILDING_P,
    P_FLIP,
    PATCH,
    RES,
    SEED,
    SKIP_OBJEKTART,
    TP,
    WIN,
)
from src.s1_sources.footprints import footprints
from src.s1_sources.imagery import paste, tile
from src.s1_sources.tiles import tile_box
from src.s2_dataset.labels import rasterize_into
from src.s2_dataset.sampling import jitter, norm, window_origin
from src.s2_dataset.select import TrainSet
from src.s3_training.model import BuildingUNet, building_loss, fit
from src.s3_training.train import fold_split

# building probability rasters per tile at one date
Rasters = Mapping[Key, F32]
# a run of edges along one axis as a vertical flag, the length weighted position and the total length
Run = tuple[bool, float, float]
NO_ANCHORS = np.zeros((0, 3), np.int64)

# a right angled outline needs at least four sides
RECT_SIDES = 4
# an outline is matched to a footprint only above this overlap
MIN_MATCH_IOU = 0.3


def building_label(key: Key, release: str, tlm: Releases) -> U8:
    """Building raster of a tile for a release, with 1 for building and 0 on edges so neighbours stay apart."""
    p = DATA / f"buildings_{RES}m" / release / f"{key[0]}_{key[1]}.npy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        fp, lab = footprints(release, tile_box(key).bounds, tlm), np.zeros((TP, TP), np.uint8)
        clear = fp[~fp.objektart.isin(SKIP_OBJEKTART)]
        rasterize_into(lab, fp[fp.objektart.isin(SKIP_OBJEKTART)], 255, key)
        rasterize_into(lab, clear, 1, key)
        rasterize_into(lab, clear.set_geometry(clear.boundary.buffer(RES / 2)), 0, key)
        np.save(p, lab)
    arr: U8 = np.load(p, mmap_mode="r")
    return arr


def building_crop(
    ts: TrainSet, key: Key, date: int, r: int, c: int, tlm: Releases
) -> tuple[U8, U8]:
    """A crop of one date of a training tile, 0 or 1, and its building raster."""
    p = ts.pair_info[ts.pair_of[key]]
    year, release = (p["t1"], p["r1"]) if date == 0 else (p["t2"], p["r2"])
    rows, cols = slice(r, r + PATCH), slice(c, c + PATCH)
    return np.asarray(tile(key, year)[:, rows, cols]), np.asarray(
        building_label(key, release, tlm)[rows, cols]
    )


def building_batch(
    ts: TrainSet, keys: list[Key], tlm: Releases
) -> tuple[torch.Tensor, torch.Tensor]:
    """An augmented, normalised batch of single images and building rasters."""
    origins = (window_origin(len(keys), NO_ANCHORS, near_change=False) for _ in range(BATCH))
    crops = [building_crop(ts, keys[i], random.randrange(2), r, c, tlm) for i, r, c in origins]
    x, y = (torch.from_numpy(np.stack(v)).to(DEVICE) for v in zip(*crops, strict=True))
    k = random.randrange(4)
    x, y = torch.rot90(x.float() / 255, k, dims=(-2, -1)), torch.rot90(y.long(), k, dims=(-2, -1))
    if random.random() < P_FLIP:
        x, y = x.flip(-1), y.flip(-1)
    return norm(jitter(x)).contiguous(), y.contiguous()


def building_model(ts: TrainSet, tlm: Releases, f: int) -> BuildingUNet:
    """The building model of a fold, trained once on the footprint rasters of its training tiles, cached."""
    model, path = BuildingUNet().to(DEVICE), MODELS / f"building_unet_fold{f}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model.eval()
    keys = random.Random(SEED).sample(fold_split(ts, f)[0], N_BUILDING_TILES)
    model, _ = fit(
        model, lambda: building_batch(ts, keys, tlm), BUILDING_STEPS, building_loss, every=500
    )
    torch.save(model.state_dict(), path)
    return model


@torch.no_grad()
def building_prob(model: BuildingUNet, key: Key, year: int) -> F32:
    """Building probability of a tile at one year from four overlapping windows."""
    x = norm(torch.from_numpy(np.asarray(tile(key, year))).to(DEVICE)[None].float() / 255)
    prob, cnt = torch.zeros(TP, TP, device=DEVICE), torch.zeros(TP, TP, device=DEVICE)
    for r in {0, TP - WIN}:
        for c in {0, TP - WIN}:
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                prob[r : r + WIN, c : c + WIN] += (
                    model(x[:, :, r : r + WIN, c : c + WIN]).float().sigmoid()[0]
                )
            cnt[r : r + WIN, c : c + WIN] += 1
    out: F32 = (prob / cnt).cpu().numpy()
    return out


def prob_window(rasters: Rasters, bbox: BBox) -> tuple[F32, Affine]:
    """Building probability of a window, assembled from rasters per tile, with its transform."""
    x0, y0 = (math.floor(v / RES) * RES for v in bbox[:2])
    x1, y1 = (math.ceil(v / RES) * RES for v in bbox[2:])
    out = np.zeros((1, round((y1 - y0) / RES), round((x1 - x0) / RES)), np.float32)
    for k, arr in rasters.items():
        paste(
            out, arr[None], round((y1 - k[1] * 1000 - 1000) / RES), round((k[0] * 1000 - x0) / RES)
        )
    return out[0], from_origin(x0, y1, RES, RES)


def mean_prob(rasters: Rasters, geom: BaseGeometry) -> float:
    """Mean building probability inside a polygon."""
    pr, tr = prob_window(rasters, geom.bounds)
    m = rasterize([(geom, 1)], out_shape=pr.shape, transform=tr).astype(bool)
    return float(pr[m].mean()) if m.any() else 0.0


def gate_new(det: gpd.GeoDataFrame, rasters1: Rasters, rasters2: Rasters) -> gpd.GeoDataFrame:
    """Building probability at both dates in each detection, so new passes if empty first and built later."""
    det = det.copy()
    det["bld_t1"] = [round(mean_prob(rasters1, g), 3) for g in det.geometry]
    det["bld_t2"] = [round(mean_prob(rasters2, g), 3) for g in det.geometry]
    det["gated"] = (det.change != "new") | (
        (det.bld_t1 < NO_BUILDING_P) & (det.bld_t2 > BUILDING_P)
    )
    return det


def ring(poly: BaseGeometry) -> npt.NDArray[np.float64]:
    """Vertices of the exterior ring of a polygon, the first repeated at the end."""
    return shapely.get_coordinates(shapely.get_exterior_ring(poly))


def dominant_angle(poly: BaseGeometry) -> float:
    """Dominant edge direction of a polygon in degrees modulo 90, weighted by squared length."""
    d = np.diff(ring(poly), axis=0)
    ang, w = np.arctan2(d[:, 1], d[:, 0]), (d**2).sum(1)
    return math.degrees(np.arctan2((w * np.sin(4 * ang)).sum(), (w * np.cos(4 * ang)).sum()) / 4)


def summarise_run(seg: list[tuple[float, float]], *, vertical: bool) -> Run:
    """A run of edges given by position and length, as its axis, weighted position and total length."""
    pos, w = zip(*seg, strict=True)
    return vertical, float(np.average(pos, weights=w)), sum(w)


def axis_runs(xy: npt.NDArray[np.float64]) -> list[Run]:
    """Runs of consecutive edges of a closed ring that are closer to vertical or to horizontal."""
    d = np.diff(xy, axis=0)
    vertical = np.abs(d[:, 0]) < np.abs(d[:, 1])
    runs: list[tuple[bool, list[tuple[float, float]]]] = []
    for i, v in enumerate(vertical):
        pos = (xy[i, 0] + xy[i + 1, 0]) / 2 if v else (xy[i, 1] + xy[i + 1, 1]) / 2
        w = abs(d[i, 1] if v else d[i, 0]) + 1e-9
        if runs and runs[-1][0] == v:
            runs[-1][1].append((pos, w))
        else:
            runs.append((bool(v), [(pos, w)]))
    if len(runs) > 1 and runs[0][0] == runs[-1][0]:
        runs[0][1].extend(runs.pop()[1])
    return [summarise_run(seg, vertical=v) for v, seg in runs]


def drop_short_runs(runs: list[Run], min_len: float) -> list[Run]:
    """Drop the shortest runs below the minimum length and merge their neighbours, but never go below four runs."""
    while len(runs) > RECT_SIDES and min(r[2] for r in runs) < min_len:
        i = min(range(len(runs)), key=lambda j: runs[j][2])
        runs = runs[i + 1 :] + runs[:i]
        a, b = runs.pop(), runs[0]
        runs[0] = (a[0], (a[1] * a[2] + b[1] * b[2]) / (a[2] + b[2]), a[2] + b[2])
    return runs


def corners(runs: list[Run]) -> Polygon | None:
    """The polygon whose corners lie where consecutive vertical and horizontal runs meet."""
    pts = [
        (p1, p2) if v1 else (p2, p1)
        for (v1, p1, _), (_, p2, _) in zip(runs, runs[1:] + runs[:1], strict=True)
    ]
    out = shapely.make_valid(shapely.Polygon(pts))
    parts = [g for g in shapely.get_parts(out) if isinstance(g, Polygon)]
    return max(parts, key=lambda g: g.area) if parts else None


def orthogonalise(poly: Polygon, tol: float = 1.5) -> BaseGeometry | None:
    """Snap a polygon to right angles along its dominant direction, or None if that fails."""
    ang = dominant_angle(poly.simplify(tol))
    rot = shapely.affinity.rotate(poly, -ang, origin=poly.centroid).simplify(tol)
    runs = drop_short_runs(axis_runs(ring(rot)), MIN_EDGE_M)
    out = corners(runs) if len(runs) >= RECT_SIDES else None
    return shapely.affinity.rotate(out, ang, origin=poly.centroid) if out is not None else None


def regularise(blob: BaseGeometry, min_iou: float = 0.8) -> BaseGeometry:
    """The best regular shape of a blob, as a right angled outline, a rotated rectangle or simplified."""
    poly = shapely.Polygon(ring(max(shapely.get_parts(blob), key=lambda g: g.area)))
    for cand in (orthogonalise(poly), poly.minimum_rotated_rectangle):
        if (
            cand is not None
            and cand.is_valid
            and cand.intersection(poly).area / cand.union(poly).area >= min_iou
        ):
            return cand
    return poly.simplify(2 * RES)


def building_blobs(rasters: Rasters, det: BaseGeometry, pad: float = 20) -> list[BaseGeometry]:
    """Building blobs overlapping a detection, grown back by the half pixel gap and regularised."""
    pr, tr = prob_window(rasters, det.buffer(pad).bounds)
    lab, _ = ndimage.label(ndimage.binary_opening(pr > BUILDING_P))
    out = []
    for geom, _ in shapes(lab.astype(np.int32), mask=lab > 0, transform=tr):
        g = shape(geom).buffer(RES / 2, join_style="mitre")
        if g.area >= MIN_AREA and g.intersection(det).area >= 0.3 * min(g.area, det.area):
            out.append(regularise(g))
    return out


def outline_detections(
    det: gpd.GeoDataFrame, rasters1: Rasters, rasters2: Rasters
) -> gpd.GeoDataFrame:
    """Outlines of all detections, as building blobs when the building stands and else the detection."""
    rows = []
    for i, r in det.iterrows():
        blobs = building_blobs(rasters2 if r.change == "new" else rasters1, r.geometry)
        for g in blobs or [r.geometry.simplify(RES)]:
            attrs = {
                "change": r.change,
                "confidence": r.confidence,
                "flag": r.flag,
                "gated": r.gated,
            }
            probs = {
                "bld_t1": round(mean_prob(rasters1, g), 3),
                "bld_t2": round(mean_prob(rasters2, g), 3),
            }
            rows.append({"detection": i, **attrs, "outlined": bool(blobs), **probs, "geometry": g})
    out = gpd.GeoDataFrame(rows, crs=2056)
    out["area_m2"] = out.area.round(1)
    return out


def match_quality(g: BaseGeometry, f: BaseGeometry) -> dict[str, float]:
    """IoU, mean edge offset over 60 points, Hausdorff distance and area ratio of g against f."""
    probes = shapely.line_interpolate_point(
        shapely.get_exterior_ring(g), np.linspace(0, 1, 60), normalized=True
    )
    return {
        "iou": g.intersection(f).area / g.union(f).area,
        "edge_m": float(shapely.distance(f.boundary, probes).mean()),
        "hausdorff_m": shapely.hausdorff_distance(g, f),
        "area_ratio": g.area / f.area,
    }


def outline_quality(polys: Iterable[BaseGeometry], fp: gpd.GeoDataFrame) -> pd.DataFrame:
    """How close polygons come to the footprint they overlap most, by IoU, offsets and area ratio."""
    rows = []
    for g in polys:
        cand = fp.iloc[fp.sindex.query(g, predicate="intersects")]
        if not len(cand):
            continue
        row = match_quality(g, cand.geometry.iloc[cand.intersection(g).area.argmax()])
        if row["iou"] >= MIN_MATCH_IOU:
            rows.append(row)
    return pd.DataFrame(rows)
