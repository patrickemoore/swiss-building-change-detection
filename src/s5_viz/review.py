"""Plots of a training batch and of the training loss."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from src.config import COL
from src.s2_dataset.sampling import denorm


def show_batch(a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, n: int = 4) -> Figure:
    """A few windows of a training batch, with first date, second date and label."""
    cmap = ListedColormap(["black", COL["new"], COL["demolished"]])
    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
    for j in range(n):
        axes[0, j].imshow(denorm(a[j]))
        axes[1, j].imshow(denorm(b[j]))
        axes[2, j].imshow(
            np.ma.masked_equal(y[j].cpu().numpy(), 255),
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
    for ax in axes.flat:
        ax.set_axis_off()
    plt.tight_layout()
    return fig


def plot_history(history: Mapping[int, list[float]]) -> Axes | None:
    """Smoothed training loss per fold, for the folds trained in this run."""
    curves = {f: h for f, h in history.items() if h}
    if not curves:
        return None
    ax: Axes = (
        pd.DataFrame(curves)
        .rolling(100)
        .mean()
        .plot(figsize=(7, 3), title="training loss per fold")
    )
    return ax
