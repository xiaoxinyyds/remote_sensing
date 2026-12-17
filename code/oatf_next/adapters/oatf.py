"""V2.1 on one optical stream and one SAR stream, with no fabricated orbit."""
from __future__ import annotations
import torch
from torch import nn
from core.adaptive_temporal import AdaptiveTemporalAggregator
from core.fusion_segmenter import SpatialSequenceEncoder, pool_valid_frames
from core.residual_fusion import OpticalSARResidual
from core.spatial import UpConvBlock
from core.temporal import LTAE2d


class SingleRadarV21(nn.Module):
    def __init__(self, channels, classes, window, chunk=32, checkpoint=True):
        super().__init__()
        widths, decoder = [64, 64, 64, 128], [32, 32, 64, 128]
        cfg = dict(frame_chunk_size=chunk, checkpoint_spatial=checkpoint,
                   padding_mode="reflect", encoder_widths=widths)
        self.chunk = chunk
        self.encoders = nn.ModuleDict({k: SpatialSequenceEncoder(channels[k], cfg)
                                       for k in ("s2", "s1")})
        self.local = nn.ModuleDict({k: AdaptiveTemporalAggregator(
            128, 24, 32, *window, radius=20., sigma=10.) for k in self.encoders})
        self.anchor_fusion = OpticalSARResidual(128)
        self.temporal_encoder = LTAE2d(128, 16, 4, 256, 0.2, 0.1)
        self.skip_fusions = nn.ModuleList(OpticalSARResidual(c) for c in widths[:-1])
        self.up_blocks = nn.ModuleList(UpConvBlock(decoder[i], decoder[i-1], widths[i-1],
                                        padding_mode="reflect") for i in range(3, 0, -1))
        self.segmentation_head = nn.Conv2d(32, classes, 1)

    def forward(self, batch):
        enc = {k: op(batch[k], batch["mask_"+k]) for k, op in self.encoders.items()}
        loc = {k: self.local[k](enc[k]["bottom"], batch["dates_"+k], batch["mask_"+k])
               for k in enc}
        opt, sar = loc["s2"], loc["s1"]
        valid = opt["present"] | sar["present"]
        if not valid.any(1).all():
            raise ValueError("Every tile needs at least one valid observation")
        aligned = self.anchor_fusion(
            opt["features"].flatten(0, 1), sar["features"].flatten(0, 1),
            opt["support"].flatten(), sar["support"].flatten(),
            opt["present"].flatten(), sar["present"].flatten())
        pos = self.local["s2"].anchor_days[None].expand(valid.size(0), -1)
        x, attention = self.temporal_encoder(aligned.reshape_as(opt["features"]), pos, valid,
                                             return_pre_dropout_attention=True)
        # Each modality has an independent normalization over its real observations.
        weights = {}
        with torch.autocast(x.device.type, enabled=False):
            for k in loc:
                w = torch.einsum("nbkxy,bkt->nbtxy", attention.float(), loc[k]["weights"].float())
                weights[k] = w / w.sum(dim=2, keepdim=True).clamp_min(1e-6)
        quality = (opt["support"].mean(1), sar["support"].mean(1),
                   opt["present"].any(1), sar["present"].any(1))
        for i, up in enumerate(self.up_blocks):
            level = len(self.up_blocks) - 1 - i
            skips = [pool_valid_frames(enc[k]["features"][level], weights[k], enc[k]["flat_indices"],
                                       batch=enc[k]["batch"], time=enc[k]["time"], chunk_size=self.chunk)
                     for k in ("s2", "s1")]
            x = up(x, self.skip_fusions[level](*skips, *quality))
        return {"logits": self.segmentation_head(x)}
