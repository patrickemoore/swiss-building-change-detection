"""Pixel and object level scores, and flags that say which reference confirms a detection."""

import random
from collections.abc import Callable, Mapping

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from src.aliases import U8, Key
from src.config import IGNORE, N_HELD_EVAL, NAMES, SEED
from src.s2_dataset.select import TrainSet


def scores(cm: npt.ArrayLike) -> pd.DataFrame:
    """Precision, recall, F1 and IoU per class from a confusion matrix with true classes in rows."""
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    prec, rec = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return pd.DataFrame(
        {"precision": prec, "recall": rec, "F1": f1, "IoU": tp / np.maximum(tp + fp + fn, 1)},
        index=NAMES,
    )


def confusion(preds: Mapping[Key, U8], labeller: Callable[[Key], U8]) -> npt.NDArray[np.int64]:
    """Confusion matrix of predictions per tile against a label function, with masked pixels left out."""
    cm = np.zeros((3, 3), np.int64)
    for k, p in preds.items():
        y = labeller(k)
        m = y != IGNORE
        cm += np.bincount(y[m].astype(int) * 3 + p[m], minlength=9).reshape(3, 3)
    return cm


def object_row(
    pred: gpd.GeoDataFrame,
    ref: gpd.GeoDataFrame,
    ign: gpd.GeoDataFrame,
    area: BaseGeometry,
    name: str,
) -> dict[str, str | int | float]:
    """Object precision and recall of a class in an area, where a polygon counts if it touches a match."""
    p = pred[(pred.change == name) & pred.intersects(area)]
    r = ref[(ref.change == name) & ref.intersects(area)]
    if len(ign):
        p = p[
            ~(
                p.intersects(shapely.union_all(ign.geometry.values))
                & ~p.intersects(shapely.union_all(ref.geometry.values))
            )
        ]
    tp_p = p.intersects(shapely.union_all(r.geometry.values)).sum() if len(r) else 0
    tp_r = r.intersects(shapely.union_all(p.geometry.values)).sum() if len(p) else 0
    prec, rec = tp_p / max(len(p), 1), tp_r / max(len(r), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "class": name,
        "n_pred": len(p),
        "n_ref": len(r),
        "precision": prec,
        "recall": rec,
        "F1": f1,
    }


def object_scores(
    pred: gpd.GeoDataFrame, ref: gpd.GeoDataFrame, ign: gpd.GeoDataFrame, area: BaseGeometry
) -> pd.DataFrame:
    """Object scores for both classes."""
    return pd.DataFrame(
        [object_row(pred, ref, ign, area, n) for n in ("new", "demolished")]
    ).set_index("class")


def held_sample(ts: TrainSet, f: int, pair: str) -> list[Key]:
    """A fixed sample of the held out tiles of a fold and pair."""
    held = [k for k in ts.keys if ts.fold[k] == f and ts.pair_of[k] == pair]
    return random.Random(SEED).sample(held, min(N_HELD_EVAL, len(held)))


def same_class_hit(det: gpd.GeoDataFrame, ref: gpd.GeoDataFrame) -> "pd.Series[bool]":
    """Whether each detection touches a reference polygon of its own class."""
    hit = pd.Series(data=False, index=det.index)
    for name in ("new", "demolished"):
        sel = det.change == name
        if sel.any() and (ref.change == name).any():
            hit[sel] = det[sel].intersects(
                shapely.union_all(ref[ref.change == name].geometry.values)
            )
    return hit


def flag_detections(
    det: gpd.GeoDataFrame,
    ref: gpd.GeoDataFrame,
    ign: gpd.GeoDataFrame,
    ref2: gpd.GeoDataFrame | None = None,
    ign2: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Flag each detection as confirmed by TLM, confirmed by the register only, masked, or a candidate."""
    det = det.copy()
    det["in_tlm"] = same_class_hit(det, ref)
    in_reg = (
        same_class_hit(det, ref2) if ref2 is not None else pd.Series(data=False, index=det.index)
    )
    masked = det.intersects(
        shapely.union_all(pd.concat([ign, ign2 if ign2 is not None else ign]).geometry.values)
    )
    flags = ["confirmed by TLM", "confirmed by register", "masked footprint"]
    det["flag"] = np.select([det.in_tlm, in_reg, masked], flags, "candidate")
    return det
