"""RSFF PASTIS-R author network with an explicit dual-orbit input adapter."""

from __future__ import annotations

import torch
from torch import nn

from .rsff_memory import MemoryEfficientMynet


def pool_calendar_slots(images, dates, valid, *, start, end, slot_count):
    """Pool all valid acquisitions into equal-width slots without mixing orbits."""
    batch, _, channels, height, width = images.shape
    rows, frames = valid.nonzero(as_tuple=True)
    observed_dates = dates[rows, frames].float()
    if bool((~torch.isfinite(observed_dates) | (observed_dates < start) | (observed_dates > end)).any()):
        raise ValueError("RSFF date lies outside the declared calendar span")
    slot = ((observed_dates - start) * slot_count / (end - start)).floor().long().clamp_max(slot_count - 1)
    ids = rows * slot_count + slot
    counts = torch.bincount(ids, minlength=batch * slot_count)
    grids = images.new_zeros((batch * slot_count, channels, height, width))
    grids.index_add_(0, ids, images[rows, frames])
    grids = grids / counts.clamp_min(1).view(-1, 1, 1, 1)
    active = counts.view(batch, slot_count) > 0
    return grids.view(batch, slot_count, channels, height, width), active


def append_availability(inputs, active):
    flag = active[:, :, None, None, None].to(inputs.dtype)
    flag = flag.expand(-1, -1, 1, inputs.shape[-2], inputs.shape[-1])
    return torch.cat((inputs, flag), dim=2)


class RSFFAdapted(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.slot_count = model_config.get("rsff_slots", 36)
        self.image_size = model_config.get("rsff_input_size", 128)
        self.start, self.end = model_config.get("time_window", (0, 460))
        if not isinstance(self.slot_count, int) or isinstance(self.slot_count, bool) or self.slot_count < 2:
            raise ValueError("RSFF needs at least two integer calendar slots")
        if self.image_size not in (64, 128) or not self.start < self.end:
            raise ValueError("RSFF requires the 64 or 128 square grid and an increasing calendar span")
        self.network = MemoryEfficientMynet(
            img_dim=11 * self.slot_count,
            sar_dim=8 * self.slot_count,
            dim=64,
            decode_dim=64,
            decoders="Unet",
            input_size=self.image_size,
            time_step=self.slot_count,
            topk=[0.75, 0.5],
            variant="C+T/S",
            stages=4,
            backbones="resnet",
            mode="0",
            num_class=19,
            aux_head=False,
            upmode="learned-3x3-zeropad",
        )

    def forward(self, batch):
        optical, ascending, descending = (
            pool_calendar_slots(batch[key], batch[f"dates_{key}"], batch[f"mask_{key}"],
                                start=self.start, end=self.end, slot_count=self.slot_count)
            for key in ("s2", "s1a", "s1d")
        )
        if optical[0].shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"RSFF requires {self.image_size} by {self.image_size} inputs")
        if not bool((optical[1].any(dim=1) & (ascending[1] | descending[1]).any(dim=1)).all()):
            raise ValueError("The clean RSFF comparison requires optical and at least one radar track for every patch")
        radar = torch.cat((append_availability(*ascending), append_availability(*descending)), dim=2)
        optical_input = append_availability(*optical).flatten(1, 2)
        return {"logits": self.network(optical_input, radar.flatten(1, 2))}


def build_model(config):
    return RSFFAdapted(config["model"])
