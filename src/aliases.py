"""Type aliases shared across the pipeline."""

from typing import TypedDict

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd

# a 1 km tile as x and y in kilometres of LV95, the key of every cached array
Key = tuple[int, int]
# xmin, ymin, xmax, ymax in LV95 metres
BBox = tuple[float, float, float, float]
# flight years with imagery per tile
Avail = dict[Key, set[int]]
# the name of a swissTLM3D release to the URL of its shapefile archive
Releases = dict[str, str]
# footprint counts per release and digitising year
Counts = dict[str, dict[int, int]]
# change labels, masked footprints and statistics per tile of one flight pair
PairLabels = tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]
# arrays of known element type
U8 = npt.NDArray[np.uint8]
F32 = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]


class Pair(TypedDict):
    """Two flights one cycle apart and the TLM releases that reflect them."""

    pair: str
    t1: int
    t2: int
    r1: str
    r2: str
    unseen: set[int]
