"""The Siamese change UNet, the building UNet, their losses and the training loop."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import torchvision
from torch import nn

from src.config import DEVICE, IGNORE, LR
from src.util import log

# a batch of model inputs followed by the target
Batch = tuple[torch.Tensor, ...]
Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
M = TypeVar("M", bound=nn.Module)


class ConvBNReLU(nn.Sequential):
    """Convolution, batch norm, ReLU."""

    def __init__(self, cin: int, cout: int, k: int = 3) -> None:
        """A k x k convolution from cin to cout channels with its norm and activation."""
        conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        super().__init__(conv, nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecoderBlock(nn.Module):
    """Upsample, concatenate the skip, two convolutions."""

    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        """Input, skip and output channel counts."""
        super().__init__()
        self.conv = nn.Sequential(ConvBNReLU(cin + cskip, cout), ConvBNReLU(cout, cout))

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        """Upsample x by two and merge it with the skip connection."""
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        out: torch.Tensor = self.conv(x)
        return out


class Encoder(nn.Module):
    """ResNet34 trunk returning the feature maps at strides 2 to 32."""

    out_channels = (64, 64, 128, 256, 512)

    def __init__(self, *, pretrained: bool = True) -> None:
        """The trunk, with ImageNet weights if pretrained."""
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """One feature map per scale."""
        feats = [self.stem(x)]
        x = self.pool(feats[0])
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats


def decoder(dec: Sequence[int]) -> nn.ModuleList:
    """UNet decoder blocks over the encoder scales, the last one without a skip."""
    enc = Encoder.out_channels
    ins = [enc[-1], *dec[:-1]]
    skips = [*enc[:-1][::-1], 0]
    return nn.ModuleList([DecoderBlock(i, s, o) for i, s, o in zip(ins, skips, dec, strict=True)])


def decode(blocks: nn.ModuleList, feats: list[torch.Tensor]) -> torch.Tensor:
    """Run the decoder from the coarsest feature map up, with the finer ones as skips."""
    x = feats[-1]
    for block, skip in zip(blocks, [*feats[:-1][::-1], None], strict=True):
        x = block(x, skip)
    return x


class SiameseUNet(nn.Module):
    """Shared encoder, fusion of both dates and their difference per scale, and a UNet decoder."""

    def __init__(
        self,
        n_classes: int = 3,
        dec: Sequence[int] = (256, 128, 64, 32, 16),
        *,
        pretrained: bool = True,
    ) -> None:
        """Class count, decoder widths, and ImageNet weights for the encoder if pretrained."""
        super().__init__()
        self.encoder = Encoder(pretrained=pretrained)
        self.fuse = nn.ModuleList([ConvBNReLU(3 * c, c, k=1) for c in Encoder.out_channels])
        self.decoder = decoder(dec)
        self.head = nn.Conv2d(dec[-1], n_classes, 3, padding=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Class logits per pixel, with both dates going through the encoder in one pass."""
        n = x1.shape[0]
        feats = self.encoder(torch.cat([x1, x2], 0))
        fused = [
            fz(torch.cat([f[:n], f[n:], (f[:n] - f[n:]).abs()], 1))
            for fz, f in zip(self.fuse, feats, strict=True)
        ]
        out: torch.Tensor = self.head(decode(self.decoder, fused))
        return out


class BuildingUNet(nn.Module):
    """One image through the encoder and a UNet decoder, one building logit per pixel."""

    def __init__(
        self, dec: Sequence[int] = (256, 128, 64, 32, 16), *, pretrained: bool = True
    ) -> None:
        """Decoder widths, and ImageNet weights for the encoder if pretrained."""
        super().__init__()
        self.encoder = Encoder(pretrained=pretrained)
        self.decoder = decoder(dec)
        self.head = nn.Conv2d(dec[-1], 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Building logits, N x H x W."""
        out: torch.Tensor = self.head(decode(self.decoder, self.encoder(x)))
        return out[:, 0]


def dice_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Soft Dice over the two change classes, masked pixels left out."""
    keep = (y != IGNORE).float()[:, None]
    p = logits.float().softmax(1)[:, 1:] * keep
    t = F.one_hot(y.clamp(max=2), 3)[..., 1:].permute(0, 3, 1, 2).float() * keep
    inter, total = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    return (1 - (2 * inter + 1) / (total + 1)).mean()


def make_criterion(weights: tuple[float, float, float] = (1.0, 10.0, 10.0)) -> Loss:
    """Weighted cross entropy plus Dice."""
    ce = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=DEVICE), ignore_index=IGNORE)
    return lambda logits, y: ce(logits, y) + dice_loss(logits, y)


def building_loss(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Binary cross entropy plus Dice for the building mask, ambiguous pixels left out."""
    keep, t = (y != IGNORE).float(), (y == 1).float()
    bce = (
        F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none") * keep
    ).sum() / keep.sum().clamp(min=1)
    p = logit.float().sigmoid() * keep
    return bce + 1 - (2 * (p * t).sum() + 1) / ((p + t).sum() + 1)


def new_model(init: Path | None = None) -> SiameseUNet:
    """A change model in evaluation mode, from ImageNet weights or from a checkpoint."""
    model = SiameseUNet(pretrained=init is None).to(DEVICE)
    if init:
        model.load_state_dict(torch.load(init, map_location=DEVICE))
    return model.eval()


def train_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    crit: Loss,
    batch: Batch,
) -> torch.Tensor:
    """One mixed precision optimiser step on a batch of inputs and target."""
    *inputs, y = batch
    opt.zero_grad(set_to_none=True)
    with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
        loss = crit(model(*inputs), y)
    torch.autograd.backward(scaler.scale(loss))
    scaler.step(opt)
    scaler.update()
    return loss.detach()


def save_progress(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    step: int,
    losses: list[float],
) -> None:
    """Save the training state so that an interrupted run can resume."""
    state = {"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}
    torch.save({"model": model.state_dict(), **state, "step": step, "losses": losses}, path)


def load_progress(
    path: Path | None,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
) -> tuple[int, list[float]]:
    """Restore training from a partial checkpoint and return the step reached and the losses."""
    if not path or not path.exists():
        return 0, []
    st = torch.load(path, map_location=DEVICE)
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    scaler.load_state_dict(st["scaler"])
    log(f"resuming at step {st['step']}")
    return int(st["step"]), list(st["losses"])


def fit(
    model: M,
    batch_fn: Callable[[], Batch],
    steps: int,
    crit: Loss,
    partial: Path | None = None,
    every: int = 1000,
    lr: float = LR,
) -> tuple[M, list[float]]:
    """Train with AdamW and a one cycle schedule, logging and checkpointing at intervals."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    start, losses = load_progress(partial, model, opt, sched, scaler)
    model.train()
    for step in range(start + 1, steps + 1):
        losses.append(train_step(model, opt, scaler, crit, batch_fn()).item())
        sched.step()
        if step % every == 0:
            log(f"step {step}/{steps} loss {np.mean(losses[-every:]):.3f}")
            if partial:
                save_progress(partial, model, opt, sched, scaler, step, losses)
    return model.eval(), losses
