from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.config import DEVICE, GWR_URL
from src.conftest import KEYS, NEW, PAIR, fake_web, zipped
from src.s1_sources import register
from src.s2_dataset.select import TrainSet
from src.s3_training.model import BuildingUNet
from src.s4_inference import evaluate, outlines
from src.s4_inference.scores import held_sample


class Brightening(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        if b is None:
            return a.mean(1) * 10
        d = (b - a).mean(1, keepdim=True) * 10
        return torch.cat([-d, d, -d], 1)


def test_assess_finds_the_new_building(
    scene: TrainSet, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = {"EGID": 1, "GSTAT": 1004, "GBAUJ": 2021, "GABBJ": np.nan, "GAREA": 1200}
    gwr = pd.DataFrame([{**row, "GKODE": 2600320.0, "GKODN": 1200315.0}]).to_csv(sep="\t")
    fake_web(
        monkeypatch, {GWR_URL: zipped({"gebaeude_batiment_edificio.csv": gwr.encode()})}, register
    )
    monkeypatch.setattr(register, "DATA", tmp_path)
    for module in (evaluate, outlines):
        monkeypatch.setattr(module, "footprints", lambda *_: NEW)
    a = evaluate.assess(
        [Brightening()], cast("BuildingUNet", Brightening()), scene, PAIR, KEYS[:1], {}
    )
    row = evaluate.assessed_row(a)
    assert row["object F1 new"] == row["object F1 reconciled gated new"] == 1
    assert row["outline IoU"] > 0.9
    assert held_sample(scene, 0, PAIR["pair"]) == KEYS[:1]
    for name, value in {"DATA": tmp_path, "MODELS": tmp_path, "PATCH": 64, "BATCH": 2}.items():
        monkeypatch.setattr(outlines, name, value)
    monkeypatch.setattr(outlines, "BuildingUNet", lambda: BuildingUNet(pretrained=False).to(DEVICE))
    monkeypatch.setattr(outlines, "N_BUILDING_TILES", 1)
    monkeypatch.setattr(outlines, "BUILDING_STEPS", 1)
    for _ in range(2):
        assert isinstance(outlines.building_model(scene, {}, 0), BuildingUNet)
