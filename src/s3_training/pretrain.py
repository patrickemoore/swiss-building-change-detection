"""Pretraining the change model on LEVIR."""

import io
import random
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from tqdm.auto import tqdm

from src.aliases import U8
from src.config import (
    BATCH,
    DEVICE,
    LEVIR,
    LEVIR_RAW,
    LEVIR_URL,
    MODELS,
    PATCH,
    PRETRAIN_STEPS,
)
from src.s2_dataset.sampling import Batch, augment, norm
from src.util import log

from .model import fit, make_criterion, new_model

# images A and B and the change mask of one LEVIR scene
Triple = tuple[U8, U8, U8]

# LEVIR masks are greyscale PNGs, and brighter than this is change
LEVIR_CHANGE_GREY = 127


def fetch_levir(split: str) -> Path:
    """Download one LEVIR split archive."""
    p = LEVIR_RAW / f"{split}.zip"
    if not p.exists():
        LEVIR_RAW.mkdir(parents=True, exist_ok=True)
        with (
            requests.get(LEVIR_URL.format(split=split), stream=True, timeout=120) as r,
            p.open("wb") as f,
        ):
            shutil.copyfileobj(r.raw, f, 8 << 20)
    return p


def read_png(z: zipfile.ZipFile, name: str, mode: str) -> U8:
    """Decode a PNG archive member as an array."""
    return np.asarray(Image.open(io.BytesIO(z.read(name))).convert(mode))


def levir_groups(z: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    """The archive member names of the images and label of every complete scene of a LEVIR archive."""
    groups: dict[str, dict[str, str]] = {}
    for n in z.namelist():
        m = re.search(r"(?:^|/)(A|B|label)/([^/]+)\.png$", n)
        if m:
            groups.setdefault(m.group(2), {})[m.group(1)] = n
    return {k: v for k, v in groups.items() if {"A", "B", "label"} <= set(v)}


def convert_levir(split: str) -> None:
    """Convert one split to numpy arrays."""
    dest = LEVIR / split
    if dest.exists():
        return
    dest.mkdir(parents=True)
    z = zipfile.ZipFile(fetch_levir(split))
    for k, g in tqdm(levir_groups(z).items(), desc=f"LEVIR {split}"):
        np.save(
            dest / f"{k}_a.npy", np.ascontiguousarray(read_png(z, g["A"], "RGB").transpose(2, 0, 1))
        )
        np.save(
            dest / f"{k}_b.npy", np.ascontiguousarray(read_png(z, g["B"], "RGB").transpose(2, 0, 1))
        )
        np.save(
            dest / f"{k}_y.npy", (read_png(z, g["label"], "L") > LEVIR_CHANGE_GREY).astype(np.uint8)
        )


def levir_scene(label: Path) -> Triple:
    """Memory mapped images and mask of the scene a saved mask belongs to."""
    stem = label.name.removesuffix("_y.npy")
    a, b, y = (np.load(label.with_name(f"{stem}_{s}.npy"), mmap_mode="r") for s in "aby")
    return a, b, y


def levir_pairs() -> list[Triple]:
    """Memory mapped image pairs and labels of the LEVIR train and val splits."""
    for split in ("train", "val"):
        convert_levir(split)
    return [
        levir_scene(p)
        for p in sorted(p for s in ("train", "val") for p in (LEVIR / s).glob("*_y.npy"))
    ]


def levir_crop(pairs: list[Triple], *, near_change: bool) -> Triple:
    """One LEVIR crop, centred on a change pixel if asked and there is one."""
    a, b, y = pairs[random.randrange(len(pairs))]
    h = y.shape[0] - PATCH
    r, c = random.randrange(h + 1), random.randrange(h + 1)
    if near_change:
        rr, cc = np.nonzero(y[::4, ::4])
        if len(rr):
            i = random.randrange(len(rr))
            r, c = (
                int(np.clip(rr[i] * 4 - PATCH // 2, 0, h)),
                int(np.clip(cc[i] * 4 - PATCH // 2, 0, h)),
            )
    rows, cols = slice(r, r + PATCH), slice(c, c + PATCH)
    return np.asarray(a[:, rows, cols]), np.asarray(b[:, rows, cols]), np.asarray(y[rows, cols])


def levir_batch(pairs: list[Triple]) -> Batch:
    """An augmented LEVIR batch, half of it centred on change."""
    crops = [levir_crop(pairs, near_change=j < BATCH // 2) for j in range(BATCH)]
    a, b, y = (torch.from_numpy(np.stack(x)).to(DEVICE) for x in zip(*crops, strict=True))
    a, b, y = augment(a.float() / 255, b.float() / 255, y.long())
    return norm(a).contiguous(), norm(b).contiguous(), y.contiguous()


def pretrained_checkpoint() -> Path:
    """The LEVIR pretrained checkpoint, trained on first use."""
    p = MODELS / "pretrained_levir.pt"
    if not p.exists():
        pairs = levir_pairs()
        log(f"pretraining on {len(pairs)} LEVIR pairs")
        partial = MODELS / "partial_levir.pt"
        model, _ = fit(
            new_model(),
            lambda: levir_batch(pairs),
            PRETRAIN_STEPS,
            make_criterion(),
            partial=partial,
        )
        torch.save(model.state_dict(), p)
    return p
