"""Author UTAE-SegMask with a masked, two-sensor calendar input adapter."""

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vendor.utae_segmask.models.utae_segmask import UTAE_SegMask
from vendor.utae_segmask.mask2former.mask2former_loss import MaskFormerLoss

MODALITIES = ("s2", "s1")


def calendar_input(batch, slots, window):
    """Pool all actual acquisitions by sensor in 36 disjoint calendar bins.

    A bin's position is its mean acquisition day. The two availability
    planes distinguish an absent sensor from a legitimate zero-valued input.
    """
    values, present, day_totals, counts = [], [], [], []
    for name in MODALITIES:
        image = batch[name].float()
        days = batch[f"dates_{name}"].float()
        valid = batch[f"mask_{name}"]
        index = ((days - window[0]) * (slots / (window[1] - window[0]))).floor().long().clamp(0, slots - 1)
        membership = (F.one_hot(index, slots).transpose(1, 2) & valid[:, None, :]).float()
        count = membership.sum(-1)
        weights = membership / count.clamp_min(1)[..., None]
        pooled = torch.bmm(weights, image.flatten(2)).reshape(image.shape[0], slots, *image.shape[2:])
        values.append(pooled)
        present.append((count > 0)[..., None, None, None].expand(-1, -1, 1, *image.shape[-2:]))
        day_totals.append((membership * days[:, None]).sum(-1))
        counts.append(count)
    total = sum(counts)
    return torch.cat(values + present, dim=2), sum(day_totals) / total.clamp_min(1), total == 0


class MultisensorSegMask(nn.Module):
    def __init__(self, channels, classes, window, slots=36, chunk_size=8):
        super().__init__()
        self.window = window
        self.slots = slots
        self.chunk_size = chunk_size
        self.model = UTAE_SegMask(input_dim=sum(channels.values()) + 2, out_conv=[32, classes])
        self.criterion = MaskFormerLoss(num_classes=classes, num_dec_layers=4, task_type="sem_seg",
                                        mask_weight=5.0, dice_weight=5.0, cls_weight=2.0,
                                        num_points=2048, oversample_ratio=3.0, importance_sample_ratio=0.75,
                                        ignore_index=-100)

    def _features(self, images, positions, padding):
        b, t = padding.shape
        indices = (~padding).flatten().nonzero(as_tuple=True)[0]
        x = images.flatten(0, 1).index_select(0, indices)
        levels = []
        for layer in (self.model.in_conv, *self.model.down_blocks):
            if self.training:
                x = torch.cat([checkpoint(layer, piece, use_reentrant=False) for piece in x.split(self.chunk_size)])
            else:
                x = torch.cat([layer(piece) for piece in x.split(self.chunk_size)])
            padded = x.new_zeros(b * t, *x.shape[1:]).index_copy(0, indices, x)
            levels.append(padded.reshape(b, t, *x.shape[1:]))
        out, attention = self.model.temporal_encoder(levels[-1], batch_positions=positions, pad_mask=padding)
        for layer, level in zip(self.model.up_blocks, reversed(levels[:-1])):
            skip = self.model.temporal_aggregator(level, pad_mask=padding, attn_mask=attention)
            out = layer(out, skip)
        return out

    def forward(self, batch):
        with torch.autocast(batch["s2"].device.type, enabled=False):
            images, positions, padding = calendar_input(batch, self.slots, self.window)
        if bool(padding.all(dim=1).any()):
            raise ValueError("Clean UTAE-SegMask requires at least one observed date per chip")
        features = self._features(images, positions, padding)
        output = self.model.mask_decoder(features)
        with torch.autocast(features.device.type, enabled=False):
            logits = output["pred_logits"].float().softmax(-1)[..., :-1]
            masks = output["pred_masks"].float().sigmoid()
            scores = torch.einsum("bqc,bqhw->bchw", logits, masks).clamp_min(1e-20).log()
        result = {"logits": scores}
        if self.training:
            labels = batch["label"].masked_fill(batch["label"] == 255, -100)
            aux = self.model.out_conv(features)
            with torch.autocast(features.device.type, enabled=False):
                queries = {key: output[key].float() for key in ("pred_logits", "pred_masks")}
                queries["aux_outputs"] = [{key: value.float() for key, value in row.items()} for row in output["aux_outputs"]]
                keep = (labels != -100).flatten(1).any(1)
                if keep.any():
                    for key in ("pred_logits", "pred_masks"):
                        queries[key] = queries[key][keep]
                    queries["aux_outputs"] = [{k: v[keep] for k, v in row.items()} for row in queries["aux_outputs"]]
                    result["training_loss"] = sum(self.criterion(queries, labels[keep]).values()) + F.cross_entropy(aux.float(), labels, ignore_index=-100)
                else:
                    result["training_loss"] = scores.sum() * 0
        return result


