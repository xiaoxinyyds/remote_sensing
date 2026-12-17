"""Memory-bounded schedule for the vendored RSFF Mynet (mode 0, U-Net).

Independent spatial encoders see one complete time series per call. BatchNorm
and the temporal attention dropout still see the original minibatch exactly
once. The parameter names, input resolution and number of time slots stay fixed.
"""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from vendor.rsff.networks.mynet_multi_time2_64 import Mynet


class MemoryEfficientMynet(Mynet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.decoders != "Unet" or self.aux_head or self.stages != 4:
            raise ValueError("The bounded RSFF schedule requires the four-stage non-auxiliary U-Net")
        spatial = (self.multi_conv1, self.multi_conv2, self.backbones1, self.backbones2, self.carms)
        if any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
               for block in spatial for m in block.modules()):
            raise ValueError("Spatial checkpointing requires per-example normalization")

    def _run(self, fn, *args):
        if self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _stem(self, optical, radar):
        return self.carms[0](self.multi_conv1(optical), self.multi_conv2(radar))

    def _stage(self, optical, radar, stage):
        left = self.backbones1[stage](optical)
        right = self.backbones2[stage](radar)
        return self.carms[stage + 1](left, right)

    def _encode(self, optical, radar):
        left, right = self._run(self._stem, optical, radar)
        outputs = []
        for stage in range(self.stages):
            left, right = self._run(self._stage, left, right, stage)
            outputs.append((left, right))
        return outputs

    def forward(self, optical, radar):
        batch = optical.shape[0]
        if radar.shape[0] != batch:
            raise ValueError("RSFF received different batch sizes")
        left_mask, right_mask = (
            x.unflatten(1, (self.time_step, -1)).eq(0).flatten(2).all(2)
            for x in (optical, radar)
        )
        # Tensor shape inside each spatial module is [T, C, H, W].
        maps = [self._encode(a, b) for a, b in zip(optical.split(1), radar.split(1))]
        deepest = [torch.stack([chip[-1][stream] for chip in maps]) for stream in (0, 1)]
        deep1, att1 = self.temporal_encoder1(deepest[0], batch_positions=None, pad_mask=left_mask)
        deep2, att2 = self.temporal_encoder2(deepest[1], batch_positions=None, pad_mask=right_mask)
        skips = []
        for stage in range(self.stages - 1):
            features = []
            for stream, (aggregate, attention, mask) in enumerate((
                (self.temporal_aggregator1, att1, left_mask),
                (self.temporal_aggregator2, att2, right_mask),
            )):
                # Each head still uses the full temporal extent. Chunking avoids
                # allocating a full batch of interpolated attention maps.
                reduced = [self._run(aggregate, chip[stage][stream].unsqueeze(0),
                                     mask[i:i+1], attention[:, i:i+1].contiguous())
                           for i, chip in enumerate(maps)]
                features.append(torch.cat(reduced, dim=0))
            skips.append(self.scfms[stage](*features))
        skips.append(self.scfms[-1](deep1, deep2))
        return self.out_conv(self.decoder(skips)[-1])
