import random
from pathlib import Path

import torch

from src.config import DEVICE
from src.s1_sources.imagery import identity_lut, recolour
from src.s2_dataset.sampling import augment
from src.s3_training.model import BuildingUNet, SiameseUNet, dice_loss, fit, make_criterion


def test_siamese_unet_keeps_the_input_size() -> None:
    x = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        assert SiameseUNet(pretrained=False).eval()(x, x).shape == (2, 3, 64, 64)
        assert BuildingUNet(pretrained=False).eval()(x).shape == (2, 64, 64)


def test_dice_loss_is_near_zero_for_a_confident_correct_prediction() -> None:
    y = torch.tensor([[[0, 1], [2, 255]]])
    logits = torch.nn.functional.one_hot(y.clamp(max=2), 3).permute(0, 3, 1, 2).float() * 20
    assert dice_loss(logits, y) < 1e-3


def test_augment_keeps_the_labels_consistent_with_the_dates() -> None:
    y = torch.tensor([[[0, 1, 2, 255], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 0]]])
    a = (y == 2).float()[:, None].expand(1, 3, 4, 4)
    b = (y == 1).float()[:, None].expand(1, 3, 4, 4)
    swapped = set()
    for seed in range(20):
        random.seed(seed)
        a2, b2, y2 = augment(a, b, y)
        assert torch.equal(a2[:, 0] > 0.5, y2 == 2)
        assert torch.equal(b2[:, 0] > 0.5, y2 == 1)
        assert (y2 == 255).sum() == 1
        swapped.add(int((y2 == 2).sum()) == 3)
    assert swapped == {True, False}


def test_identity_lut_leaves_colours_alone() -> None:
    x = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8, device=DEVICE)
    assert torch.equal(recolour(x, identity_lut()), x)
    flip = (255 - torch.arange(256, device=DEVICE)).to(torch.uint8).repeat(3, 1)
    assert torch.equal(recolour(x, flip), 255 - x)


def test_fit_resumes_from_a_partial_checkpoint(tmp_path: Path) -> None:
    x, y = (
        torch.zeros(1, 3, 4, 4, device=DEVICE),
        torch.zeros(1, 4, 4, dtype=torch.long, device=DEVICE),
    )
    model, crit = torch.nn.Conv2d(3, 3, 1).to(DEVICE), make_criterion()
    fit(model, lambda: (x, y), 2, crit, tmp_path / "partial.pt", every=1)
    assert len(fit(model, lambda: (x, y), 2, crit, tmp_path / "partial.pt")[1]) == 2
    assert len(fit(model, lambda: (x, y), 1, crit, every=1)[1]) == 1
