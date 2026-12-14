"""Constants and paths of the change detection pipeline."""

import os
from pathlib import Path

import torch

from .aliases import BBox

# the repository root, one level above this package
ROOT = Path(__file__).resolve().parents[1]
# the national extent in LV95, used for the label computation
SWITZERLAND: BBox = (2_485_000, 1_075_000, 2_834_000, 1_296_000)
# working resolution in metres, SWISSIMAGE is 0.1 m natively
RES = 0.5
# years between two flights of the same place
CYCLE = 3
# a flight counts as digitised in a release once it holds this share of its largest count over all releases
ABSORBED = 0.8
# and the count may grow by at most this factor in the release after
SETTLED = 1.1
# share of the eventual footprints of a flight that a release may hold without reflecting it
LEAK = 0.1
# a flight with fewer digitised footprints per flown tile than this was never systematically digitised
MIN_DENSITY = 8
# footprints per block when converting a national shapefile to a GeoPackage
STORE_BLOCK = 500_000
# TLM object types that are ambiguous or invisible from above
SKIP_OBJEKTART = ("Im Bau", "Einhausung", "Flugdach", "Offenes Gebaeude", "Verbindungsbruecke")
# footprint counts as changed if less than this share of it is covered by the other release
MAX_OVERLAP = 0.2
# smallest polygon kept, in square metres
MIN_AREA = 30
# a footprint still shown by the later release covers at least this share of itself there
RETAINED = 0.5
# first flight year whose footprints are counted
FIRST_FLIGHT = 2015
# chance of a flip, and of swapping the two dates in augmentation
P_FLIP = P_SWAP = 0.5
# a dense unchanged tile has at least this many buildings, a rural tile between these two
DENSE_BUILDINGS, RURAL_BUILDINGS = 150, (5, 50)

# training tiles by kind, per flight pair
N_CHANGE, N_NEGATIVE, N_RURAL = 600, 300, 30
# cap per 20 km block so that no single city dominates
CAP_CHANGE, CAP_NEGATIVE = 25, 12
# side of the region blocks that form the folds, in km
BLOCK_KM = 20
# number of folds and the buffer between training and held out tiles, in km
FOLDS, BUFFER_KM = 3, 2
# held out tiles scored per fold and pair
N_HELD_EVAL = 40

# training patch, batch size, optimiser steps per fold and learning rate
PATCH, BATCH, STEPS, LR = 256, 8, 6000, 3e-4
# steps of LEVIR pretraining, and the checkpoint is cached after the first run
PRETRAIN_STEPS = 20000
# reproducibility
SEED = 42
# lower the process priority and cap threads and GPU memory while training
GENTLE = True

# a register completion within this distance of a register demolition is a rebuild, in metres
REBUILD_M = 15
# register status code of a standing building
GWR_STANDING = 1004

# tiles used to train the building outline model, both dates of each
N_BUILDING_TILES = 400
# optimiser steps for the building outline model
BUILDING_STEPS = 3000
# a building probability above this is a building
BUILDING_P = 0.5
# a polygon with a mean building probability below this at a date holds no building then
NO_BUILDING_P = 0.3
# outline edges shorter than this are jogs from mask noise and are removed, in metres
MIN_EDGE_M = 2.5

# folders
DATA = Path(os.environ.get("CHANGEDET_DATA", ROOT / "data"))
OUT = Path(os.environ.get("CHANGEDET_OUTPUTS", ROOT / "outputs"))
MODELS = OUT / "models"
TILES, LABELS = DATA / f"tiles_{RES}m", DATA / f"labels_{RES}m"
# LEVIR folders and the Hugging Face mirror of its archives
LEVIR_RAW, LEVIR = DATA / "pretrain_raw", DATA / "pretrain"
LEVIR_URL = "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/main/{split}.zip"
# swisstopo services
STAC = "https://data.geo.admin.ch/api/stac/v1"
# the federal register of buildings and dwellings, whole country
GWR_URL = "https://public.madd.bfs.admin.ch/ch.zip"
# GDAL settings for reading cloud optimised GeoTIFFs over HTTP
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "3",
}
# label value of pixels left out of training and scoring
IGNORE = 255
# class names and map colours
NAMES = ["none", "new", "demolished"]
COL = {"new": "#00c853", "demolished": "#d50000"}
# pixels per tile side
TP = round(1000 / RES)
# inference window size, a multiple of 32 that covers a tile in four overlapping pieces
WIN = (TP // 2 + 64) // 32 * 32
# the compute device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
