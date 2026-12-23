"""Padded action steps (``action_is_pad`` on every dim) are no attention keys: the mask helper and its effect (CPU).

GPU end-to-end checks of both dual_system variants (bitwise invariance, zero gradient, deploy unchanged):
docs/1207_atomic_dataset/03_action_attn_mask.
"""

import torch

from openwam.model.action_backbone.separate_action_dit import CrossAttnActionDiT
from openwam.model.architectures.dual_system.mot_driver import mask_action_keys


def test_mask_action_keys_clears_only_padded_action_columns():
    s_video, k = 5, 4
    joint = torch.ones(s_video + k, s_video + k, dtype=torch.bool)
    joint[:2, s_video:] = False  # e.g. clean latents never see the action
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])
    out = mask_action_keys(joint, valid)
    assert out.shape == (2, 1, s_video + k, s_video + k)
    # Sample 0: action columns 2, 3 cleared for every query; everything else is the joint mask.
    assert not out[0, 0, :, s_video + 2 :].any()
    assert torch.equal(out[0, 0, :, : s_video + 2], joint[:, : s_video + 2])
    # Sample 1: unchanged; an already batched mask (prefix keys first) works the same.
    assert torch.equal(out[1, 0], joint)
    batched = torch.ones(2, 1, s_video + k, 3 + s_video + k, dtype=torch.bool)
    assert not mask_action_keys(batched, valid)[0, 0, :, -2:].any()
    assert mask_action_keys(batched, valid)[0, 0, :, :-2].all()


def test_cross_attn_action_dit_never_reads_padded_steps():
    torch.manual_seed(0)
    dit = CrossAttnActionDiT(
        shift_action=5.0,
        train_timestep={"law": "grid", "weighting": "bell"},
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=128,
        attn_head_dim=16,
        text_dim=32,
        freq_dim=256,
        max_action_len=1024,
        eps=1e-6,
    ).eval()
    actions = torch.randn(2, 6, 7)
    bridges = [torch.randn(2, 10, 128) for _ in range(2)]
    kw = dict(
        context=torch.randn(2, 3, 32),
        context_mask=torch.ones(2, 3, dtype=torch.bool),
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
    )
    valid = torch.tensor([[True, True, True, True, False, False], [True] * 6])
    perturbed = actions.clone()
    perturbed[0, 4:] = 100 * torch.randn(2, 7)
    with torch.no_grad():
        a = dit(actions, bridges, torch.tensor([0.5, 0.8]), action_valid=valid, **kw)
        b = dit(perturbed, bridges, torch.tensor([0.5, 0.8]), action_valid=valid, **kw)
        c = dit(perturbed, bridges, torch.tensor([0.5, 0.8]), action_valid=None, **kw)
    real = valid.unsqueeze(-1).expand_as(a)
    assert torch.equal(a[real], b[real])
    # Without the mask the padded steps leak into the real ones.
    assert not torch.allclose(a[real], c[real])
