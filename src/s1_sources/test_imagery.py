from src.conftest import KEYS, PAIR
from src.s1_sources.imagery import colour_lut, pair_lut, read_window
from src.s2_dataset.select import TrainSet


def test_window_and_colour_table(scene: TrainSet) -> None:
    w = read_window(PAIR["t2"], 2600200, 1200200, 2601200, 1200500)
    assert (w.shape, w.max()) == ((3, 600, 2000), 200)
    assert colour_lut(PAIR["t2"], PAIR["t1"], KEYS[:1] * len(scene.keys))[0, 0] == 0
    assert pair_lut(PAIR, KEYS * 14).shape == (3, 256)
