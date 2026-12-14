"""Training windows, augmentation and batches of the change model."""

import random

import numpy as np
import numpy.typing as npt
import torch

from src.aliases import U8, Ints, Key
from src.config import BATCH, DEVICE, NAMES, P_FLIP, P_SWAP, PATCH, TP
from src.s1_sources.imagery import recolour, tile

from .labels import train_label
from .select import TrainSet

# ImageNet normalisation constants
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(3, 1, 1)
# images of both dates and the label
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def norm(x: torch.Tensor) -> torch.Tensor:
    """ImageNet normalisation of an image scaled between 0 and 1."""
    return (x - MEAN) / STD


def denorm(x: torch.Tensor) -> npt.NDArray[np.float32]:
    """The inverse of norm, as an H x W x 3 array for plotting."""
    arr: npt.NDArray[np.float32] = (x * STD + MEAN).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return arr


def jitter(x: torch.Tensor) -> torch.Tensor:
    """Random brightness and contrast change of a batch of images scaled between 0 and 1."""
    return ((x - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.08, 0.08)).clamp(0, 1)


def augment(a: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> Batch:
    """Right angle turns, flips and the temporal swap, which turns new into demolished and back."""
    k = random.randrange(4)
    a, b, y = (torch.rot90(t, k, dims=(-2, -1)) for t in (a, b, y))
    if random.random() < P_FLIP:
        a, b, y = (t.flip(-1) for t in (a, b, y))
    if random.random() < P_SWAP:
        new, gone = NAMES.index("new"), NAMES.index("demolished")
        a, b, y = b, a, torch.where(y == new, gone, torch.where(y == gone, new, y))
    return jitter(a), jitter(b), y


def label_of(ts: TrainSet, key: Key) -> U8:
    """The training label of a tile of the training set."""
    return train_label(key, ts.pair_of[key], ts.national[ts.pair_of[key]])


def change_anchors(ts: TrainSet, keys: list[Key], n: int = 2000) -> Ints:
    """Up to n change pixels per tile, each as a tile index, row and column."""
    pts = []
    for i, k in enumerate(keys):
        rr, cc = np.nonzero(np.isin(label_of(ts, k), [1, 2]))
        if len(rr):
            sel = np.random.choice(len(rr), min(len(rr), n), replace=False)  # noqa: NPY002
            pts.append(np.stack([np.full(len(sel), i), rr[sel], cc[sel]], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 3), np.int64)


def window_origin(n_tiles: int, anchors: Ints, *, near_change: bool) -> tuple[int, int, int]:
    """One window origin as a tile index, row and column, around a random change pixel or uniform."""
    if near_change and len(anchors):
        i, r, c = anchors[random.randrange(len(anchors))]
        row = int(np.clip(r - random.randrange(PATCH), 0, TP - PATCH))
        col = int(np.clip(c - random.randrange(PATCH), 0, TP - PATCH))
        return int(i), row, col
    return (
        random.randrange(n_tiles),
        random.randrange(TP - PATCH + 1),
        random.randrange(TP - PATCH + 1),
    )


def crop(ts: TrainSet, key: Key, r: int, c: int) -> tuple[U8, U8, U8]:
    """A crop of both dates and the label at a window origin of a training tile."""
    p = ts.pair_info[ts.pair_of[key]]
    rows, cols = slice(r, r + PATCH), slice(c, c + PATCH)
    a = np.asarray(tile(key, p["t1"])[:, rows, cols])
    b = np.asarray(tile(key, p["t2"])[:, rows, cols])
    return a, b, np.asarray(label_of(ts, key)[rows, cols])


def make_batch(ts: TrainSet, keys: list[Key], anchors: Ints) -> Batch:
    """An augmented, normalised training batch on the device, half of it centred near change."""
    origins = [window_origin(len(keys), anchors, near_change=j < BATCH // 2) for j in range(BATCH)]
    crops = [crop(ts, keys[i], r, c) for i, r, c in origins]
    a, b, y = (torch.from_numpy(np.stack(x)).to(DEVICE) for x in zip(*crops, strict=True))
    luts = torch.stack([ts.luts[ts.pair_of[keys[i]]] for i, _, _ in origins])
    a, b, y = augment(a.float() / 255, recolour(b, luts).float() / 255, y.long())
    return norm(a).contiguous(), norm(b).contiguous(), y.contiguous()
