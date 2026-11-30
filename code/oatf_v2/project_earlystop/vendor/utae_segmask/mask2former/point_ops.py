"""PointRend operations needed by the semantic MaskFormer objective."""

import torch
from torch.nn import functional as F


def point_sample(features, coords, **kwargs):
    grid = coords.unsqueeze(2) if coords.ndim == 3 else coords
    sampled = F.grid_sample(features, grid * 2 - 1, **kwargs)
    return sampled.squeeze(3) if coords.ndim == 3 else sampled


def get_uncertain_point_coords_with_randomness(features, uncertainty, num_points, oversample_ratio, importance_sample_ratio):
    batches = features.shape[0]
    candidates = torch.rand(batches, int(num_points * oversample_ratio), 2, device=features.device)
    scores = uncertainty(point_sample(features, candidates, align_corners=False))[:, 0]
    selected = int(num_points * importance_sample_ratio)
    indices = scores.topk(selected, dim=1).indices
    important = candidates.gather(1, indices.unsqueeze(-1).expand(-1, -1, 2))
    random = torch.rand(batches, num_points - selected, 2, device=features.device)
    return torch.cat((important, random), dim=1)
