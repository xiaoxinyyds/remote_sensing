"""MAESTRO supervised segmentation using the authors' encoder and pixel head."""

from datetime import date, timedelta
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "maestro"
sys.path.insert(0, str(VENDOR))
from maestro.layers.embed import Patchify
from maestro.layers.head import PixelifyHead
from maestro.layers.utils import encode_dates, posemb_sincos_2d
from vit_pytorch.vit import Transformer


MODALITIES = ("s2", "s1a", "s1d")
REFERENCE_DATE = date(2018, 9, 1)
SIZES = {"tiny": (192, 12, 3, 2), "small": (384, 12, 6, 2), "medium": (768, 12, 12, 4)}


def date_fields(value):
    return (value.year, value.timetuple().tm_yday, 0)


class SDPTransformer(Transformer):
    """Run the upstream ViT parameters with PyTorch's memory-efficient attention."""

    def forward(self, x):
        for attention, feed_forward in self.layers:
            batch, tokens, _ = x.shape
            q, k, v = (
                y.reshape(batch, tokens, attention.heads, -1).transpose(1, 2)
                for y in attention.to_qkv(attention.norm(x)).chunk(3, dim=-1)
            )
            update = F.scaled_dot_product_attention(
                q, k, v, dropout_p=attention.dropout.p if self.training else 0.0,
                scale=attention.scale,
            )
            x = x + attention.to_out(update.transpose(1, 2).reshape(batch, tokens, -1))
            x = x + feed_forward(x)
        return self.norm(x)


class MaestroSegmentation(nn.Module):
    def __init__(self, *, size="medium", tile_size=32, patch_size=4, tile_batch=1, date_limits=(16, 4, 4)):
        super().__init__()
        if min(tile_size, patch_size, tile_batch) < 1 or tile_size % patch_size:
            raise ValueError("MAESTRO tile size must be divisible by the patch size")
        if len(date_limits) != 3 or min(date_limits) < 1:
            raise ValueError("MAESTRO needs a positive observation budget for each native stream")
        dim, depth, heads, mlp_ratio = SIZES[size]
        self.tile_size = tile_size
        self.tile_batch = tile_batch
        self.grid = tile_size // patch_size
        self.date_limits = tuple(date_limits)
        self.s2_embed = Patchify(10, dim, patch_size)
        self.sar_embed = Patchify([[0, 1, 2]], dim, patch_size)
        params = {"dim": dim, "heads": heads, "dim_head": 64, "mlp_dim": dim * mlp_ratio}
        self.s2_encoder = SDPTransformer(depth=depth - 3, **params)
        self.sar_encoder = SDPTransformer(depth=depth - 3, **params)
        self.joint_encoder = SDPTransformer(depth=3, **params)
        self.head = PixelifyHead("attentive", dim, out_chans=19, patch_size=patch_size)
        self.register_buffer(
            "spatial", posemb_sincos_2d(self.grid, self.grid, dim, date_dim=8).flatten(0, 1),
            persistent=False,
        )
        self.register_buffer(
            "calendar", torch.tensor([date_fields(REFERENCE_DATE + timedelta(days=i)) for i in range(-366, 1096)]),
            persistent=False,
        )
        self.register_buffer("reference", torch.tensor(date_fields(REFERENCE_DATE)).view(1, 1, 3), persistent=False)

    def _date_encoding(self, days):
        if not ((days >= -366) & (days <= 1095) & (days == days.round())).all():
            raise ValueError("MAESTRO adapter expects valid integral calendar offsets")
        return encode_dates(
            self.calendar[days.long() + 366].unsqueeze(0), self.reference,
            dim=self.spatial.shape[-1], date_dim=8, fac_date_enc=1.0,
            grid_size=self.grid, len_bands=1,
        )

    def _split_tiles(self, images):
        t, c, h, w = images.shape
        side = self.tile_size
        return images.reshape(t, c, h // side, side, w // side, side).permute(2, 4, 0, 1, 3, 5).reshape(-1, t, c, side, side)

    def _predict_tiles(self, s2, s1a, s1d, s2_dates, s1a_dates, s1d_dates):
        optical = self.s2_embed(s2)
        ascending = self.sar_embed(s1a)
        descending = self.sar_embed(s1d)
        spatial = self.spatial.to(optical.dtype)
        optical = optical + spatial + s2_dates.to(optical.dtype)
        ascending = ascending + spatial + s1a_dates.to(ascending.dtype)
        descending = descending + spatial + s1d_dates.to(descending.dtype)
        optical = self.s2_encoder(optical.flatten(1, 2))
        sar = self.sar_encoder(torch.cat([ascending, descending], dim=1).flatten(1, 2))
        features = self.joint_encoder(torch.cat([optical, sar], dim=1))
        features = features.unflatten(1, (-1, self.grid**2))
        return self.head(features, ssl_phase="finetune")[:, 0]

    def forward(self, batch):
        _, _, _, h, w = batch["s2"].shape
        side = self.tile_size
        if h < side or w < side or h % side or w % side:
            raise ValueError("MAESTRO tile size must divide the full input chip dimensions")
        results = []
        for sample_index in range(batch["s2"].shape[0]):
            tile_streams, encoded_dates = [], []
            for name, limit in zip(MODALITIES, self.date_limits):
                offsets = batch[f"dates_{name}"][sample_index]
                valid = batch[f"mask_{name}"][sample_index].nonzero(as_tuple=True)[0]
                if valid.numel() == 0:
                    raise ValueError(f"MAESTRO clean comparison requires observations for {name}")
                valid = valid[offsets[valid].argsort(stable=True)]
                if valid.numel() > limit:
                    valid = valid[torch.linspace(0, valid.numel() - 1, limit, device=valid.device).round().long()]
                tile_streams.append(self._split_tiles(batch[name][sample_index, valid]))
                encoded_dates.append(self._date_encoding(offsets[valid]))
            tiles = []
            for start in range(0, len(tile_streams[0]), self.tile_batch):
                inputs = [stream[start : start + self.tile_batch] for stream in tile_streams] + encoded_dates
                if self.training and torch.is_grad_enabled():
                    tiles.append(checkpoint(self._predict_tiles, *inputs, use_reentrant=False))
                else:
                    tiles.append(self._predict_tiles(*inputs))
            logits = torch.cat(tiles, dim=0).reshape(h // side, w // side, 19, side, side)
            results.append(logits.permute(2, 0, 3, 1, 4).reshape(19, h, w))
        return {"logits": torch.stack(results)}


def build_model(config):
    settings = config.get("model", {})
    return MaestroSegmentation(
        size=settings.get("size", "medium"), tile_size=settings.get("tile_size", 32),
        patch_size=settings.get("patch_size", 4), tile_batch=settings.get("tile_batch", 1),
        date_limits=settings.get("date_limits", (16, 4, 4)),
    )
