"""AnySat PASTIS segmentation preset adapted to the three original streams."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "anysat" / "src"
sys.path.insert(0, str(VENDOR))
from models.networks.encoder.Any import AnyModule
from models.networks.encoder.Transformer import Transformer
from models.networks.encoder.utils.ltae import PatchLTAE
from models.networks.mlp import MLPDenseSemSeg


MODALITIES = ("s2", "s1a", "s1d")
CHANNELS = (10, 3, 3)
SIZES = {"base": (768, 6, 12), "small": (512, 4, 8), "tiny": (256, 2, 4)}


class TemporalProjector(PatchLTAE):
    """Tile only the pixelwise projector's rows to bound activation memory."""

    def __init__(self, *, in_channels, dim, scale, row_chunk):
        super().__init__(
            in_channels=in_channels, n_head=16, d_k=8, mlp=[dim],
            mlp_in=[dim // 8, dim // 2, dim, dim * 2, dim], dropout=0.0,
            T=366, in_norm=in_channels == 10, scale=scale,
        )
        self.row_chunk = row_chunk

    def forward(self, x, dates):
        project = super().forward
        tiles = []
        for tile in x.split(self.row_chunk, dim=-2):
            if self.training and torch.is_grad_enabled():
                result = checkpoint(project, tile, dates, use_reentrant=False)
            else:
                result = project(tile, dates)
            tiles.append(result)
        return torch.cat(tiles, dim=0)


class CheckpointedBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


class AnySatSegmentation(nn.Module):
    def __init__(self, *, size="base", image_size=128, scale=4, row_chunk=16):
        super().__init__()
        if min(image_size, scale, row_chunk) < 1 or image_size % scale or row_chunk % scale:
            raise ValueError("AnySat image size and tile height must be multiples of patch scale")
        dim, depth, heads = SIZES[size]
        projectors = {
            name: TemporalProjector(in_channels=channels, dim=dim, scale=scale, row_chunk=row_chunk)
            for name, channels in zip(MODALITIES, CHANNELS)
        }
        spatial_encoder = Transformer(
            embed_dim=dim, depth=depth, num_heads=heads, input_res=dict.fromkeys(MODALITIES, 10),
            modalities=list(MODALITIES), scale=scale,
        )
        spatial_encoder.predictor_blocks = nn.ModuleList(
            CheckpointedBlock(block) for block in spatial_encoder.predictor_blocks
        )
        self.backbone = AnyModule(
            spatial_encoder=spatial_encoder, projectors=projectors, modalities=list(MODALITIES),
            num_patches=image_size ** 2, height=image_size, width=image_size, scale=scale,
            embed_dim=dim, depth=depth, num_heads=heads, keep_subpatch=True, modality_keep="s2",
            flash_attn=False,
        )
        self.backbone.blocks = nn.ModuleList(CheckpointedBlock(block) for block in self.backbone.blocks)
        self.head = MLPDenseSemSeg(initial_dim=dim, hidden_dim=[], final_dim=19, patch_size=scale)
        self.image_size = image_size

    def forward(self, batch):
        if batch["s2"].shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("Input chip does not match the registered AnySat image size")
        # Exact per-sample unpadding also excludes padding from the author's temporal normalization.
        results = []
        for index in range(batch["s2"].shape[0]):
            inputs = {}
            for name in MODALITIES:
                valid = batch[f"mask_{name}"][index]
                if not valid.any():
                    raise ValueError(f"AnySat clean comparison requires observations for {name}")
                inputs[name] = batch[name][index, valid].unsqueeze(0)
                inputs[f"{name}_dates"] = batch[f"dates_{name}"][index, valid].unsqueeze(0)
            results.append(self.head(self.backbone(inputs)))
        return {"logits": torch.cat(results, dim=0)}


def build_model(config):
    settings = config.get("model", {})
    return AnySatSegmentation(
        size=settings.get("size", "base"), image_size=settings.get("image_size", 128),
        scale=settings.get("scale", 4), row_chunk=settings.get("row_chunk", 16),
    )
