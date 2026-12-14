"""Logging, seeding and the gentle mode that keeps the machine usable during training."""

import ctypes
import logging
import os
import random
import sys
import time

import numpy as np
import torch

from .config import DATA, LABELS, MODELS, OUT, TILES

# start time of the process, for the log
START = time.time()
LOG = logging.getLogger("changedet")
if not LOG.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    LOG.addHandler(_handler)
    LOG.setLevel(logging.INFO)
# Windows priority class below normal
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def log(*args: object) -> None:
    """Log a line with the seconds elapsed since import."""
    LOG.info("[%6.0fs] %s", time.time() - START, " ".join(map(str, args)))


def lower_priority() -> None:
    """Drop the process to below normal priority."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(10)


def be_gentle(*, gentle: bool) -> None:
    """Lower the priority, thread count and GPU memory share so the machine stays responsive."""
    if not gentle:
        return
    lower_priority()
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.7)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True


def make_dirs() -> None:
    """Create the data and output folders."""
    for d in (DATA, OUT, MODELS, TILES, LABELS):
        d.mkdir(parents=True, exist_ok=True)
