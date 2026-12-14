from src.s1_sources.tiles import (
    Item,
    block_of,
    flight_years,
    key_of,
    neighbourhood,
    parse_tile_id,
    tiles_in,
    tlm_archives,
)


def test_tiles_in_covers_bbox_by_lower_left_corner() -> None:
    assert tiles_in((2_681_000, 1_248_000, 2_683_000, 1_250_000)) == [
        (2681, 1248),
        (2681, 1249),
        (2682, 1248),
        (2682, 1249),
    ]


def test_key_and_block_of_point() -> None:
    assert key_of(2_681_999.9, 1_248_000.0) == (2681, 1248)
    assert block_of((2681, 1248)) == (134, 62)


def test_neighbourhood_is_a_square_around_each_key() -> None:
    assert len(neighbourhood([(0, 0)], 2)) == 25
    assert neighbourhood([(0, 0), (1, 0)], 0) == {(0, 0), (1, 0)}


def test_parse_tile_id() -> None:
    assert parse_tile_id("swissimage-dop10_2019_2681-1248") == (2681, 1248, 2019)
    assert parse_tile_id("swissimage-dop10_2681-1248") is None


def test_flight_years_reads_items_and_cached_triples() -> None:
    items: list[Item] = [
        {"id": "swissimage-dop10_2019_2681-1248"},
        [2681, 1248, 2022],
        {"id": "something else"},
    ]
    assert flight_years(items) == {(2681, 1248): {2019, 2022}}


def test_tlm_archives_picks_the_lv95_shapefile() -> None:
    items = [
        {"id": "swisstlm3d_2023-03", "assets": ["a_2056_5728.gpkg.zip", "a_2056_5728.shp.zip"]},
        {"id": "swisstlm3d_2024-03", "assets": ["b_2056_5728.gpkg.zip"]},
    ]
    assert tlm_archives(items) == {"2023-03": "a_2056_5728.shp.zip"}
