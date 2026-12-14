from src.aliases import Avail, Counts
from src.s1_sources.footprints import (
    barely_digitised,
    flight_pairs,
    release_for_flight,
    tile_fits,
)

# the 2019 flight is digitised by the March 2023 release, the 2022 flight only by the March 2025 release
COUNTS: Counts = {
    "2020-03": {2019: 5},
    "2023-03": {2019: 100, 2022: 2},
    "2025-03": {2019: 100, 2022: 100},
    "2026-02": {2019: 100, 2022: 100},
}
AVAIL: Avail = {(0, 0): {2016, 2019, 2022}, (1, 0): {2019, 2022}, (2, 0): {2019}}


def test_release_for_flight_waits_until_the_count_settles() -> None:
    assert release_for_flight(2019, COUNTS) == "2023-03"
    assert release_for_flight(2022, COUNTS) == "2025-03"
    assert release_for_flight(2021, COUNTS) is None


def test_release_for_flight_rejects_a_release_followed_by_growth() -> None:
    counts: Counts = {"a": {2019: 85}, "b": {2019: 100}, "c": {2019: 100}}
    assert release_for_flight(2019, counts) == "b"


def test_barely_digitised() -> None:
    assert 2022 in barely_digitised("2023-03", COUNTS)
    assert 2019 not in barely_digitised("2023-03", COUNTS)


def test_flight_pairs() -> None:
    (p,) = flight_pairs(COUNTS, AVAIL, {2016, 2019, 2022})
    assert (p["pair"], p["t1"], p["t2"], p["r1"], p["r2"]) == (
        "2019_2022",
        2019,
        2022,
        "2023-03",
        "2025-03",
    )


def test_tile_fits_needs_exactly_both_flights() -> None:
    (p,) = flight_pairs(COUNTS, AVAIL, {2016, 2019, 2022})
    assert tile_fits((0, 0), p, AVAIL)
    assert tile_fits((1, 0), p, AVAIL)
    assert not tile_fits((2, 0), p, AVAIL)
