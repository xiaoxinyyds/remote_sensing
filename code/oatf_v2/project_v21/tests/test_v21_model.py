import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from oatf.models.adaptive_temporal import AdaptiveTemporalAggregator
from oatf.models.residual_fusion import DualOrbitAggregation, OpticalSARResidual
from oatf.models.temporal import LTAE2d
from oatf.nextstage.losses import masked_dice_loss
from v2_models.ours_v21 import build_model, independent_skip_attention


PROJECT = Path(__file__).resolve().parents[1]


def test_ata_normalizes_windows_and_ignores_masked_inputs():
    generator = torch.Generator().manual_seed(7)
    model = AdaptiveTemporalAggregator(channels=16)
    frames = torch.randn(2, 4, 16, 2, 2, generator=generator, requires_grad=True)
    dates = torch.tensor([[0., 11., 460., 4000.], [10., 20., 30., 40.]])
    observed = torch.tensor([[True, True, True, False], [False, False, False, False]])
    output = model(frames, dates, observed)
    assert output["weights"].shape == (2, 24, 4)
    assert output["features"].shape == (2, 24, 16, 2, 2)
    torch.testing.assert_close(output["weights"].sum(dim=-1), output["present"].float())
    assert torch.equal(output["weights"].gt(0).any(dim=1), observed)
    assert torch.count_nonzero(output["features"][~output["present"]]) == 0
    assert torch.count_nonzero(output["support"][~output["present"]]) == 0

    distance = (dates[0, :2] - model.anchor_days[0]).abs()
    torch.testing.assert_close(output["weights"][0, 0, :2], (-distance / 10).softmax(0))
    expected_support = (-distance.min() / 10).exp() * (-torch.expm1(torch.tensor(-2.)))
    torch.testing.assert_close(output["support"][0, 0], expected_support)

    masked_frames = frames.detach().clone()
    masked_dates = dates.clone()
    masked_frames[~observed] = float("nan")
    masked_dates[~observed] = float("inf")
    changed = model(masked_frames, masked_dates, observed)
    for name in ("features", "weights", "support"):
        torch.testing.assert_close(output[name], changed[name])

    output["features"][0, 0].square().sum().backward()
    assert torch.isfinite(model.query.grad).all()
    assert torch.count_nonzero(model.query.grad) > 0
    assert torch.count_nonzero(frames.grad[~observed]) == 0


def test_ata_rejects_uncovered_acquisition():
    model = AdaptiveTemporalAggregator(channels=16)
    with pytest.raises(ValueError, match="anchor windows"):
        model(torch.ones(1, 1, 16, 2, 2), torch.tensor([[600.]]), torch.ones(1, 1, dtype=torch.bool))


def test_dual_sar_pools_only_present_orbits():
    model = DualOrbitAggregation(16)
    a_present = torch.tensor([[True, False, True, False]])
    d_present = torch.tensor([[False, True, True, False]])
    a = {"present": a_present, "features": torch.ones(1, 4, 16, 2, 2),
         "support": torch.full((1, 4), .4), "count": a_present.long(),
         "nearest": torch.full((1, 4), 2.)}
    d = {"present": d_present, "features": torch.full((1, 4, 16, 2, 2), 3.),
         "support": torch.full((1, 4), .2), "count": d_present.long(),
         "nearest": torch.full((1, 4), 2.)}
    features, beta, support, present = model(a, d)
    torch.testing.assert_close(beta, torch.tensor([[[1., 0.], [0., 1.], [.5, .5], [0., 0.]]]))
    torch.testing.assert_close(features[0, :, 0, 0, 0], torch.tensor([1., 3., 2., 0.]))
    torch.testing.assert_close(support, torch.tensor([[.4, .2, .3, 0.]]))
    assert torch.equal(present, a_present | d_present)


def test_residual_routes_optical_radar_and_empty_rows():
    model = OpticalSARResidual(16)
    fo = torch.rand(4, 16, 4, 4, requires_grad=True)
    fr = torch.rand_like(fo, requires_grad=True)
    qo = torch.tensor([.9, .8, 0., 0.])
    qr = torch.tensor([.7, 0., .6, 0.])
    output = model(fo, fr, qo, qr, qo > 0, qr > 0)
    torch.testing.assert_close(output[1], fo[1], atol=0, rtol=0)
    torch.testing.assert_close(output[2], fr[2], atol=0, rtol=0)
    assert not torch.equal(output[0], fo[0])
    assert torch.count_nonzero(output[3]) == 0
    output.square().mean().backward()
    assert torch.isfinite(fo.grad).all() and torch.count_nonzero(fo.grad[0]) > 0
    assert torch.isfinite(fr.grad).all() and torch.count_nonzero(fr.grad[0]) > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def test_skip_attention_normalizes_optical_and_joint_sar_separately():
    attention = torch.tensor([[[[[.2, 0.]], [[.3, 0.]], [[.5, 0.]]]]])
    optical = torch.tensor([[[1., 0.], [0., 1.], [0., 0.]]])
    ascending = torch.tensor([[[0., 0.], [1., 0.], [0., 1.]]])
    descending = torch.tensor([[[1., 0.], [0., 0.], [0., 1.]]])
    beta = torch.tensor([[[0., 1.], [1., 0.], [.25, .75]]])
    local = {"s2": {"weights": optical}, "s1a": {"weights": ascending}, "s1d": {"weights": descending}}
    result = independent_skip_attention(attention, local, beta)
    torch.testing.assert_close(result["s2"][0, 0, :, 0, 0], torch.tensor([.4, .6]))
    torch.testing.assert_close(result["s1a"][0, 0, :, 0, 0], torch.tensor([.3, .125]))
    torch.testing.assert_close(result["s1d"][0, 0, :, 0, 0], torch.tensor([.2, .375]))
    expected = torch.tensor([[[[1., 0.]]]])
    torch.testing.assert_close(result["s2"].sum(dim=2), expected)
    torch.testing.assert_close(result["s1a"].sum(dim=2) + result["s1d"].sum(dim=2), expected)


def test_ltae_can_return_pre_dropout_attention_for_skip_pooling():
    model = LTAE2d(in_channels=16, n_head=4, d_k=2, d_model=16,
                   dropout=0., attention_dropout=1.)
    model.train()
    anchors = torch.randn(1, 3, 16, 2, 2)
    positions = torch.tensor([[0., 25., 50.]])
    valid = torch.tensor([[True, False, True]])
    legacy_features, legacy_attention = model(anchors, positions, valid)
    features, undropped = model(anchors, positions, valid, return_pre_dropout_attention=True)
    torch.testing.assert_close(features, legacy_features)
    assert torch.count_nonzero(legacy_attention) == 0
    assert torch.count_nonzero(undropped[:, :, 1]) == 0
    torch.testing.assert_close(undropped.sum(dim=2), torch.ones(4, 1, 2, 2))


def make_original_resolution_batch():
    batch = {}
    generator = torch.Generator().manual_seed(17)
    masks = {
        "s2": [[True, True], [True, False], [False, False], [False, False]],
        "s1a": [[True, False], [False, False], [True, False], [False, False]],
        "s1d": [[True, False], [False, False], [False, False], [False, False]],
    }
    for name, channels in (("s2", 10), ("s1a", 3), ("s1d", 3)):
        mask = torch.tensor(masks[name], dtype=torch.bool)
        images = torch.randn(4, 2, channels, 128, 128, generator=generator)
        dates = torch.tensor([[0., 11.], [60., 70.], [140., 150.], [220., 230.]])
        images[~mask] = float("nan")
        dates[~mask] = float("inf")
        batch[name] = images
        batch[f"dates_{name}"] = dates
        batch[f"mask_{name}"] = mask
    batch["modality_present"] = torch.stack([batch[f"mask_{name}"].any(dim=1) for name in masks], dim=1)
    batch["label"] = torch.randint(0, 19, (4, 128, 128), generator=generator)
    batch["label"][:, :8] = -100
    return batch


def test_full_original_resolution_model_updates_and_filters_empty_rows():
    config = json.loads((PROJECT / "configs/ours_v21.json").read_text(encoding="utf-8"))
    model = build_model(config).train()
    batch = make_original_resolution_batch()

    observed_masks = []

    def record_ltae_mask(_module, args, kwargs):
        observed_masks.append((args[2] if len(args) >= 3 else kwargs["valid"]).detach().clone())

    with model.temporal_encoder.register_forward_pre_hook(record_ltae_mask, with_kwargs=True):
        result = model(batch, return_aux=True)
    assert result["logits"].shape == (4, 19, 128, 128)
    assert torch.isfinite(result["logits"]).all()
    aux = result["aux"]
    assert aux["anchor_days"].shape == (24,)
    assert aux["anchor_mask"].shape == (4, 24)
    assert torch.equal(aux["anchor_mask"].any(dim=1), torch.tensor([True, True, True, False]))
    assert len(observed_masks) == 1
    assert torch.equal(observed_masks[0], aux["anchor_mask"][:3])

    labels = batch["label"]
    ce = F.cross_entropy(result["logits"].float(), labels, ignore_index=-100)
    expected_loss = ce + .5 * masked_dice_loss(result["logits"], labels)
    torch.testing.assert_close(result["training_loss"], expected_loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    before = model.segmentation_head.weight.detach().clone()
    result["training_loss"].backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    assert torch.count_nonzero(model.segmentation_head.weight.grad) > 0
    optimizer.step()
    assert not torch.equal(model.segmentation_head.weight, before)

    batch["modality_present"] = batch["modality_present"].logical_not()
    with pytest.raises(ValueError, match="modality_present disagrees"):
        model(batch)


def test_full_model_without_observations_bypasses_ltae_and_omits_eval_loss():
    config = json.loads((PROJECT / "configs/ours_v21.json").read_text(encoding="utf-8"))
    model = build_model(config).eval()
    batch = make_original_resolution_batch()
    batch = {name: value[-1:, ..., :32, :32] if value.ndim >= 3 else value[-1:]
             for name, value in batch.items()}

    def fail_if_called(_module, _args):
        pytest.fail("An all-empty sample must bypass temporal attention")

    with model.temporal_encoder.register_forward_pre_hook(fail_if_called), torch.no_grad():
        result = model(batch)
    assert result.keys() == {"logits"}
    assert result["logits"].shape == (1, 19, 32, 32)
    assert torch.isfinite(result["logits"]).all()
