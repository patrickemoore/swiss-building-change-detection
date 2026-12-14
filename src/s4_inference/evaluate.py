"""Out of fold assessment of the model of each fold on its held out tiles, against both references."""

from collections.abc import Sequence
from dataclasses import dataclass

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry
from torch import nn

from src.aliases import U8, Key, Pair, PairLabels, Releases
from src.s1_sources.footprints import footprints
from src.s1_sources.imagery import identity_lut
from src.s1_sources.register import reconcile, register_points
from src.s1_sources.tiles import tile_box
from src.s2_dataset.labels import make_label
from src.s2_dataset.select import TrainSet
from src.s3_training.model import BuildingUNet

from .outlines import building_prob, gate_new, outline_detections, outline_quality
from .predict import predict_tiles
from .scores import confusion, flag_detections, object_scores, scores


@dataclass
class Assessed:
    """Predictions on some tiles of a pair, with outlines and the TLM and reconciled references."""

    pair: Pair
    keys: list[Key]
    area: BaseGeometry
    preds: dict[Key, U8]
    det: gpd.GeoDataFrame
    outlines: gpd.GeoDataFrame
    ref: gpd.GeoDataFrame
    ign: gpd.GeoDataFrame
    ref_rec: gpd.GeoDataFrame
    ign_rec: gpd.GeoDataFrame


def tiles_area(keys: Sequence[Key]) -> BaseGeometry:
    """Union of some tiles."""
    return shapely.union_all([tile_box(k) for k in keys])


def clip(gdf: gpd.GeoDataFrame, area: BaseGeometry) -> gpd.GeoDataFrame:
    """The rows of a GeoDataFrame that touch an area."""
    return gdf.iloc[gdf.sindex.query(area, predicate="intersects")]


def tiles_footprints(release: str, keys: Sequence[Key], tlm: Releases) -> gpd.GeoDataFrame:
    """Footprints of a release that touch some tiles."""
    parts = [footprints(release, tile_box(k).bounds, tlm) for k in keys]
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=2056)
    return gdf.drop_duplicates("uuid").reset_index(drop=True)


def tiles_reference(
    p: Pair, keys: Sequence[Key], labels: PairLabels, tlm: Releases
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """TLM labels and masked footprints of some tiles, and the same reconciled with the register."""
    area = tiles_area(keys)
    ref, ign = clip(labels[0], area), clip(labels[1], area)
    fp1, fp2 = tiles_footprints(p["r1"], keys, tlm), tiles_footprints(p["r2"], keys, tlm)
    ref_rec, ign_rec = reconcile(p, ref, ign, register_points(keys), fp1, fp2)
    return ref, ign, ref_rec, ign_rec


def assess(
    models: Sequence[nn.Module],
    bmodel: BuildingUNet,
    ts: TrainSet,
    p: Pair,
    keys: list[Key],
    tlm: Releases,
) -> Assessed:
    """Predict tiles, flag detections against both references, gate new ones and outline all."""
    det, preds = predict_tiles(
        models, keys, p["t1"], p["t2"], identity_lut(), ts.luts[p["pair"]], p["pair"]
    )
    ref, ign, ref_rec, ign_rec = tiles_reference(p, keys, ts.national[p["pair"]], tlm)
    bld1 = {k: building_prob(bmodel, k, p["t1"]) for k in keys}
    bld2 = {k: building_prob(bmodel, k, p["t2"]) for k in keys}
    det = gate_new(flag_detections(det, ref, ign, ref_rec, ign_rec), bld1, bld2)
    outl = outline_detections(det, bld1, bld2)
    return Assessed(p, keys, tiles_area(keys), preds, det, outl, ref, ign, ref_rec, ign_rec)


def both(s: "pd.Series[float]", prefix: str) -> dict[str, float]:
    """The new and demolished entries of a series per class, as named columns."""
    return {f"{prefix} new": float(s["new"]), f"{prefix} demolished": float(s["demolished"])}


def pixel_f1(a: Assessed) -> dict[str, float]:
    """Pixel F1 per class against both references, and precision and recall against TLM labels."""
    tlm = scores(confusion(a.preds, lambda k: make_label(k, a.ref, a.ign)))
    rec = scores(confusion(a.preds, lambda k: make_label(k, a.ref_rec, a.ign_rec))).F1
    return {
        **both(tlm.F1, "pixel F1"),
        **both(rec, "pixel F1 reconciled"),
        **both(tlm.precision, "pixel precision"),
        **both(tlm.recall, "pixel recall"),
    }


def object_f1(a: Assessed) -> dict[str, float]:
    """Object F1 against both references, gated new F1, precision and recall against TLM."""
    tlm = object_scores(a.det, a.ref, a.ign, a.area)
    rec = object_scores(a.det, a.ref_rec, a.ign_rec, a.area).F1
    gated = object_scores(a.det[a.det.gated], a.ref_rec, a.ign_rec, a.area).F1
    return {
        **both(tlm.F1, "object F1"),
        **both(rec, "object F1 reconciled"),
        "object F1 reconciled gated new": gated["new"],
        **both(tlm.precision, "object precision"),
        **both(tlm.recall, "object recall"),
    }


def outline_match(a: Assessed) -> dict[str, float]:
    """Median IoU, edge offset and area ratio of the outlines of confirmed changes against footprints."""
    confirmed = a.outlines[(a.outlines.flag == "confirmed by TLM") & a.outlines.outlined]
    q = outline_quality(confirmed.geometry, a.ref)
    cols = {"iou": "outline IoU", "edge_m": "outline edge m", "area_ratio": "outline area ratio"}
    return {name: float(q[c].median()) if len(q) else float("nan") for c, name in cols.items()}


def assessed_row(a: Assessed) -> dict[str, float]:
    """Every score of an assessment as one row."""
    return {
        "tiles": len(a.keys),
        "detections": len(a.det),
        **pixel_f1(a),
        **object_f1(a),
        **outline_match(a),
    }
