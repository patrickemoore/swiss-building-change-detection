import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import DEVICE, LEVIR_URL
from src.conftest import PAIR, fake_web, zipped
from src.s2_dataset import sampling
from src.s2_dataset.select import TrainSet
from src.s3_training import pretrain, train
from src.s3_training.model import SiameseUNet


def levir_zip() -> bytes:
    img = np.zeros((64, 64, 3), np.uint8)
    img[20:40, 20:40] = 255
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return zipped({f"{part}/scene.png": buf.getvalue() for part in ("A", "B", "label")})


def test_pretraining_then_fold_models(
    scene: TrainSet, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in {
        "LEVIR_RAW": tmp_path / "raw",
        "LEVIR": tmp_path / "levir",
        "PATCH": 32,
    }.items():
        monkeypatch.setattr(pretrain, name, value)
    for module in (pretrain, train):
        monkeypatch.setattr(module, "MODELS", tmp_path)
    monkeypatch.setattr(pretrain, "new_model", lambda: SiameseUNet(pretrained=False).to(DEVICE))
    monkeypatch.setattr(pretrain, "PRETRAIN_STEPS", 1)
    monkeypatch.setattr(train, "STEPS", 1)
    monkeypatch.setattr(sampling, "PATCH", 64)
    for module in (pretrain, sampling):
        monkeypatch.setattr(module, "BATCH", 2)
    fake_web(
        monkeypatch, {LEVIR_URL.format(split=s): levir_zip() for s in ("train", "val")}, pretrain
    )
    models, history = train.fold_models(scene, pretrain.pretrained_checkpoint())
    assert len(pretrain.levir_pairs()) == 2
    assert len(models) == len(history) == 3
    assert train.fold_model(scene, 0, Path())[1] == []
    assert scene.keys_of(PAIR["pair"]) == scene.keys
