from pathlib import Path

import pytest
import torch

from src import util


def test_gentle_mode_seeding_and_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATA", "OUT", "MODELS", "TILES", "LABELS"):
        monkeypatch.setattr(util, name, tmp_path / name)
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _f: None)
    util.be_gentle(gentle=True)
    util.be_gentle(gentle=False)
    util.seed_everything(0)
    util.make_dirs()
    assert len(list(tmp_path.iterdir())) == 5
