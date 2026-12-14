"""SWISSIMAGE tiles on disk, windows assembled from them, and colour matching of flights."""

import math
import random
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import rasterio
import torch
from rasterio.enums import Resampling
from tqdm.auto import tqdm

from src.aliases import U8, Avail, Key, Pair
from src.config import DEVICE, GDAL_ENV, RES, TILES, TP

from .tiles import tile_href, tiles_in


def tile_file(key: Key, year: int) -> Path:
    """Cache path of a tile."""
    return TILES / str(year) / f"{key[0]}_{key[1]}.npy"


def fetch_tile(key: Key, year: int) -> None:
    """Download one tile at the working resolution if it is not cached yet."""
    p = tile_file(key, year)
    if not p.exists():
        with rasterio.Env(**GDAL_ENV), rasterio.open(tile_href(key, year)) as src:
            arr = src.read([1, 2, 3], out_shape=(3, TP, TP), resampling=Resampling.average)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, arr)


def fetch_tiles(keys: Iterable[Key], years: Iterable[int], avail: Avail, workers: int = 4) -> None:
    """Fetch all missing tiles of some years, a few in parallel."""
    todo = [
        (k, y)
        for k in keys
        for y in years
        if y in avail.get(k, set()) and not tile_file(k, y).exists()
    ]
    with ThreadPoolExecutor(workers) as ex:
        list(
            tqdm(
                ex.map(lambda j: fetch_tile(*j), todo),
                total=len(todo),
                desc="tiles",
                disable=not todo,
            )
        )


@lru_cache(maxsize=2048)
def tile(key: Key, year: int) -> U8:
    """Memory mapped tile array of 3 by TP by TP."""
    arr: U8 = np.load(tile_file(key, year), mmap_mode="r")
    return arr


def paste(out: npt.NDArray[np.generic], arr: npt.NDArray[np.generic], rs: int, cs: int) -> None:
    """Paste a tile into a C x H x W window at a row and column offset, clipped to the overlap."""
    h, w = out.shape[1:]
    r0, c0, r1, c1 = max(rs, 0), max(cs, 0), min(rs + TP, h), min(cs + TP, w)
    if r1 > r0 and c1 > c0:
        out[:, r0:r1, c0:c1] = arr[:, r0 - rs : r1 - rs, c0 - cs : c1 - cs]


def read_window(year: int, x0: float, y0: float, x1: float, y1: float) -> U8:
    """RGB array of any window, assembled from the cached tiles, black where none is cached."""
    out = np.zeros((3, round((y1 - y0) / RES), round((x1 - x0) / RES)), np.uint8)
    outer = (
        x0 // 1000 * 1000,
        y0 // 1000 * 1000,
        math.ceil(x1 / 1000) * 1000,
        math.ceil(y1 / 1000) * 1000,
    )
    for k in tiles_in(outer):
        if tile_file(k, year).exists():
            paste(
                out,
                np.asarray(tile(k, year)),
                round((y1 - k[1] * 1000 - 1000) / RES),
                round((k[0] * 1000 - x0) / RES),
            )
    return out


def channel_cdf(year: int, keys: Iterable[Key]) -> npt.NDArray[np.float64]:
    """Per channel cumulative histogram over some tiles, every eighth pixel."""
    h = np.zeros((3, 256))
    for k in keys:
        a = np.asarray(tile(k, year)[:, ::8, ::8])
        for c in range(3):
            h[c] += np.bincount(a[c].ravel(), minlength=256)
    cdf: npt.NDArray[np.float64] = h.cumsum(1) / h.sum(1, keepdims=True)
    return cdf


def colour_lut(year: int, ref: int, keys: list[Key]) -> torch.Tensor:
    """Lookup table mapping the colours of one year onto those of the reference year, on the compute device."""
    s, r = channel_cdf(year, keys), channel_cdf(ref, keys)
    lut = np.stack(
        [np.interp(s[c], r[c], np.arange(256)).round().astype(np.uint8) for c in range(3)]
    )
    return torch.from_numpy(lut).to(DEVICE)


def pair_lut(p: Pair, pair_keys: list[Key]) -> torch.Tensor:
    """The lookup table of a pair, from a sample of its training tiles."""
    keys = random.Random(0).sample(pair_keys, 40)
    return colour_lut(p["t2"], p["t1"], keys)


def identity_lut() -> torch.Tensor:
    """The identity table, which leaves colours alone."""
    return torch.arange(256, dtype=torch.uint8, device=DEVICE).repeat(3, 1)


# a lookup table shared by the whole batch is 3 by 256, and ones per image add a batch axis
SHARED_LUT_DIMS = 2


def recolour(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Apply lookup tables to a batch of uint8 images, either one shared table or one table each."""
    lut = lut.expand(x.shape[0], 3, 256) if lut.dim() == SHARED_LUT_DIMS else lut
    return torch.gather(lut, 2, x.long().flatten(2)).view(x.shape)
