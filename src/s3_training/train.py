"""Training the fold models of the change detector."""

from collections import Counter
from pathlib import Path

import torch

from src.aliases import Key
from src.config import BUFFER_KM, FOLDS, MODELS, STEPS
from src.s1_sources.tiles import neighbourhood
from src.s2_dataset.sampling import change_anchors, make_batch
from src.s2_dataset.select import TrainSet
from src.util import log

from .model import SiameseUNet, fit, make_criterion, new_model


def fold_split(ts: TrainSet, f: int) -> tuple[list[Key], list[Key]]:
    """Training and held out tiles of a fold, with a buffer around the held out tiles removed from training."""
    held = [k for k in ts.keys if ts.fold[k] == f]
    near = neighbourhood(held, BUFFER_KM)
    train = [k for k in ts.keys if ts.fold[k] != f and k not in near]
    return train, held


def fold_model(ts: TrainSet, f: int, pretrained: Path) -> tuple[SiameseUNet, list[float]]:
    """The model of a fold, trained on first use, and its loss curve if it was trained now."""
    p = MODELS / f"siamese_unet_fold{f}.pt"
    if p.exists():
        return new_model(p), []
    train, held = fold_split(ts, f)
    per_pair = dict(Counter(ts.pair_of[k] for k in train))
    log(f"fold {f}: {len(train)} training tiles {per_pair}, {len(held)} held out")
    anchors, partial = change_anchors(ts, train), MODELS / f"partial_fold{f}.pt"
    model, losses = fit(
        new_model(pretrained),
        lambda: make_batch(ts, train, anchors),
        STEPS,
        make_criterion(),
        partial=partial,
    )
    torch.save(model.state_dict(), p)
    partial.unlink(missing_ok=True)
    return model, losses


def fold_models(
    ts: TrainSet, pretrained: Path
) -> tuple[dict[int, SiameseUNet], dict[int, list[float]]]:
    """Every fold model, and the loss curves of those trained in this run."""
    models, history = {}, {}
    for f in range(FOLDS):
        models[f], history[f] = fold_model(ts, f, pretrained)
        log(f"fold {f} ready")
    return models, history
