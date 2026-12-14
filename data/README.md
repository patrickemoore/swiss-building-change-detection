# Data

Nothing in this folder except this file is in the repository. The notebook downloads every source on first use and
caches it here; the full set takes about 80 GB, most of it imagery tiles. Set `CHANGEDET_DATA` to keep it elsewhere.

## SWISSIMAGE 10 cm

| | |
|---|---|
| Provider | Federal Office of Topography swisstopo |
| Access | STAC API, `https://data.geo.admin.ch/api/stac/v1`, collection `ch.swisstopo.swissimage-dop10` |
| Downloaded | listing 2026-10-26, tiles 2026-10-25 to 2026-11-18 |
| Spatial coverage | Switzerland, 1 km tiles; only the tiles the pipeline needs are fetched |
| Temporal coverage | flights 2017 to 2025, each region about every three years |
| Format | cloud-optimised GeoTIFF, RGB, 0.1 m |
| CRS | LV95, EPSG:2056 |
| Licence | swisstopo free geodata, attribution required |
| Processing | averaged to 0.5 m on download |
| Shareable | yes under the licence, but too large for the repository |

## swissTLM3D building footprints

| | |
|---|---|
| Provider | Federal Office of Topography swisstopo |
| Access | STAC API, collection `ch.swisstopo.swisstlm3d`, shapefile archives `*_2056_5728.shp.zip`; only the `TLM_GEBAEUDE_FOOTPRINT` members are read, over HTTP range requests |
| Downloaded | 2026-10-25 to 2026-10-27 |
| Spatial coverage | Switzerland |
| Temporal coverage | releases 2020-03, 2021-04, 2022-03, 2023-03, 2024-03, 2025-03 and 2026-02 |
| Format | ESRI shapefile |
| CRS | LV95, EPSG:2056 (heights dropped) |
| Licence | swisstopo free geodata, attribution required |
| Processing | geometries made valid and two-dimensional, duplicates along shapefile seams removed by `uuid` |
| Shareable | yes under the licence, but too large for the repository |

## Federal register of buildings and dwellings (GWR)

| | |
|---|---|
| Provider | Federal Statistical Office (BFS) |
| Access | public extract, `https://public.madd.bfs.admin.ch/ch.zip` |
| Downloaded | 2026-10-26 |
| Spatial coverage | Switzerland |
| Temporal coverage | state of the register at download, with construction and demolition years |
| Format | tab-separated text, `gwr/ch/gebaeude_batiment_edificio.csv` |
| CRS | LV95 coordinates in the columns `GKODE` and `GKODN` |
| Licence | public open data from BFS, source must be named |
| Processing | only identifier, status, construction year, demolition year, area and coordinates are read; used to check labels, never to train |
| Shareable | yes, but there is no reason to copy it |

## LEVIR-CD

| | |
|---|---|
| Provider | H. Chen and Z. Shi, Beihang University; mirrored on Hugging Face as `satellite-image-deep-learning/LEVIR-CD` |
| Access | `https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD` |
| Downloaded | 2026-10-25 |
| Spatial coverage | cities in Texas, USA |
| Temporal coverage | image pairs from 2002 to 2018 |
| Format | PNG, 1024 x 1024 pixels at 0.5 m, with binary building change masks |
| CRS | none, image coordinates only |
| Licence | academic use |
| Processing | train and val splits, used only to pretrain the change model |
| Shareable | no, download it from the source |
