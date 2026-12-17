"""SICKLE valid-pixel semantic mask losses."""
import torch
from torch.nn import functional as F


def sparse_mask_losses(src_masks, target_masks, valid, num_masks):
    """Exact per-match BCE and Dice, masking unlabelled pixels before reduction."""
    if not (src_masks.shape == target_masks.shape == valid.shape and src_masks.ndim == 3):
        raise ValueError("Expected aligned N x H x W SICKLE masks")
    if valid.dtype != torch.bool:
        raise TypeError("valid must be a boolean tensor")
    logits = src_masks.float().masked_fill(~valid, 0).flatten(1)
    truth = target_masks.float().masked_fill(~valid, 0).flatten(1)
    keep = valid.flatten(1)
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    ce = ((bce * keep).sum(1) / keep.sum(1).clamp_min(1)).sum() / num_masks
    prob = logits.sigmoid() * keep
    dice = 1 - (2 * (prob * truth).sum(1) + 1) / (prob.sum(1) + truth.sum(1) + 1)
    return {"loss_mask": ce, "loss_dice": dice.sum() / num_masks}


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    z = torch.randn(3, 32, 32, requires_grad=True)
    y = torch.rand_like(z) > 0.5
    v = torch.rand_like(z) < 0.05
    v[0].zero_()
    v[0, 16, 16] = True
    y[0, 16, 16] = True
    v[1].zero_()
    a = sparse_mask_losses(z, y, v, 3)
    b = sparse_mask_losses(z.detach().masked_fill(~v, 500), y ^ (~v), v, 3)
    for key in a:
        torch.testing.assert_close(a[key], b[key])
    ce, dice = 0., 0.
    for zz, yy, vv in zip(z, y, v):
        if vv.any():
            p, t = zz[vv].sigmoid(), yy[vv].float()
            ce += F.binary_cross_entropy_with_logits(zz[vv], t)
            dice += 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    torch.testing.assert_close(a["loss_mask"], ce / 3)
    torch.testing.assert_close(a["loss_dice"], dice / 3)
    sum(a.values()).backward()
    assert torch.isfinite(z.grad).all() and (z.grad[~v] == 0).all()
    assert z.grad[0, 16, 16] < 0
    print("PASS valid-only equivalence, invariance, empty mask and gradients")
