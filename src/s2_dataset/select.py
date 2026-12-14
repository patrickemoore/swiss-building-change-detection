"""Choosing the training tiles and dealing the region folds."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from src.aliases import Key, Pair, PairLabels
from src.config import (
    CAP_CHANGE,
    CAP_NEGATIVE,
    DATA,
    DENSE_BUILDINGS,
    FOLDS,
    N_CHANGE,
    N_NEGATIVE,
    N_RURAL,
    RURAL_BUILDINGS,
    SEED,
)
from src.s1_sources.tiles import block_of


@dataclass
class TrainSet:
    """Training tiles with their pair and fold, the pairs, national labels and colour tables."""

    keys: list[Key]
    pair_of: dict[Key, str]
    fold: dict[Key, int]
    pair_info: dict[str, Pair]
    national: dict[str, PairLabels]
    luts: dict[str, torch.Tensor] = field(default_factory=dict)

    def keys_of(self, pair: str) -> list[Key]:
        """The keys of one pair."""
        return [k for k in self.keys if self.pair_of[k] == pair]


def candidate_pool(stats: pd.DataFrame) -> pd.DataFrame:
    """Candidate tiles of a pair, which are those whose flights fit it, with their region block."""
    pool = stats[stats.has_pair].copy()
    pool["block"] = [block_of(k) for k in pool.index]
    return pool


def take_capped(rows: pd.DataFrame, n: int, cap: int) -> list[Key]:
    """Take rows in order until n are chosen, at most cap per block."""
    chosen: list[Key] = []
    per_block: Counter[Key] = Counter()
    for k, r in rows.iterrows():
        if per_block[r.block] < cap and len(chosen) < n:
            chosen.append(k)  # type: ignore[arg-type]
            per_block[r.block] += 1
    return chosen


def select_tiles(pool: pd.DataFrame) -> pd.DataFrame:
    """Tiles rich in change, dense stable tiles and rural tiles, with their role."""
    change = take_capped(
        pool[pool.n_change > 0].sort_values("n_change", ascending=False), N_CHANGE, CAP_CHANGE
    )
    stable = pool[(pool.n_change == 0) & (pool.n_bld >= DENSE_BUILDINGS)].sample(
        frac=1, random_state=SEED
    )
    negative = take_capped(stable, N_NEGATIVE, CAP_NEGATIVE)
    rural = list(
        pool[(pool.n_change == 0) & pool.n_bld.between(*RURAL_BUILDINGS)]
        .sample(N_RURAL, random_state=SEED)
        .index
    )
    sel = pool.loc[change + negative + rural].copy()
    sel["role"] = ["change"] * len(change) + ["negative"] * len(negative) + ["rural"] * len(rural)
    return sel


def assign_folds(sel: pd.DataFrame) -> pd.DataFrame:
    """Deal blocks to folds greedily so that each fold gets a similar amount of change."""
    load, block_fold = [0] * FOLDS, {}
    for b, n in sel.groupby("block").n_change.sum().sort_values(ascending=False).items():
        f = int(np.argmin(load))
        block_fold[b] = f
        load[f] += n
    sel["fold"] = sel.block.map(block_fold)
    return sel


def training_tiles(national: dict[str, PairLabels]) -> pd.DataFrame:
    """The training tile table over all pairs, cached."""
    out = DATA / "training_tiles.csv"
    if not out.exists():
        parts = [
            select_tiles(candidate_pool(national[pair][2])).assign(pair=pair) for pair in national
        ]
        sel = assign_folds(pd.concat(parts)).reset_index()
        sel["block"] = [f"{b[0]}_{b[1]}" for b in sel.block]
        sel[["x", "y", "pair", "role", "fold", "block", "n_new", "n_dem", "n_bld"]].to_csv(
            out, index=False
        )
    return pd.read_csv(out)


def train_set(
    tiles: pd.DataFrame, pair_info: dict[str, Pair], national: dict[str, PairLabels]
) -> TrainSet:
    """The training set built from the tile table."""
    keys = [(int(x), int(y)) for x, y in zip(tiles.x, tiles.y, strict=True)]
    folds = [int(f) for f in tiles.fold]
    return TrainSet(
        keys,
        dict(zip(keys, tiles.pair, strict=True)),
        dict(zip(keys, folds, strict=True)),
        pair_info,
        national,
    )
