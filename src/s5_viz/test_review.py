import torch

from src.config import DEVICE
from src.s5_viz.review import plot_history, show_batch


def test_batch_and_loss_plots() -> None:
    x = torch.zeros(4, 3, 8, 8, device=DEVICE)
    assert len(show_batch(x, x, torch.zeros(4, 8, 8)).axes) == 12
    assert plot_history({0: [1.0] * 200, 1: []}) is not None
    assert plot_history({0: []}) is None
