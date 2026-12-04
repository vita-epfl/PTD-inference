# SPDX-FileCopyrightText: Copyright (c) 2026 EPFL VITA Lab (PTD adaptations and supporting code). All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks of the Wan2.1 students: recipes, adapter layout, the forward, hop routing, checkpoint loading and the
noise stream."""

import copy

import torch
import torch.distributed.checkpoint as dcp
from diffusers.models import WanTransformer3DModel
from diffusers.models.embeddings import Timesteps

from ptd import checkpoint
from ptd.dist import cast_
from ptd.models.wan import WAN_LORA_TARGETS, WanPTD, _rms_norm_forward, _timestep_sinusoid, wan_input_shape
from ptd.recipes import get_recipe
from ptd.sample import wan_noise
from ptd.sampler import hop_grid, input_shape, sample

HOPS, RANK, BLOCKS = 4, 3, 2


def _tiny_transformer() -> WanTransformer3DModel:
    torch.manual_seed(0)
    return WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16,
                                 out_channels=16, text_dim=32, freq_dim=32, ffn_dim=48, num_layers=BLOCKS,
                                 rope_max_seq_len=32).eval()


def _inputs():
    g = torch.Generator().manual_seed(1)
    return torch.randn(1, 16, 3, 8, 8, generator=g), torch.randn(1, 6, 32, generator=g)


def _adapter_names():
    names = {f"transformer.blocks.{b}.{attn}.{t}.lora_{ab}.{h}.weight" for b in range(BLOCKS) for attn in ("attn1", "attn2")
             for t in ("to_q", "to_k", "to_v", "to_out.0") for ab in "AB" for h in range(HOPS)}
    names |= {f"transformer.blocks.{b}.{t}.lora_{ab}.{h}.weight" for b in range(BLOCKS) for t in ("ffn.net.0.proj", "ffn.net.2")
              for ab in "AB" for h in range(HOPS)}
    return names | {f"transformer.proj_out.main.lora_{ab}.{h}.weight" for ab in "AB" for h in range(HOPS)}


def test_wan_recipes():
    """Both Wan2.1 students: four hops on the four-step knots, re-noised transitions, 81 frames at 480x832."""
    small, large = get_recipe("wan21_1p3b_4step_sde"), get_recipe("wan21_14b_4step_sde")
    for recipe in (small, large):
        assert recipe.model == "wan21" and recipe.hops == 4 and recipe.renoise == 1.0 and recipe.fp32_carry
        assert recipe.grid == get_recipe("h3_4step_sde").grid
        assert input_shape(recipe) == wan_input_shape(81) == [16, 21, 60, 104]
    assert (small.lora_rank, small.base) == (128, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    assert (large.lora_rank, large.base) == (512, "Wan-AI/Wan2.1-T2V-14B-Diffusers")
    assert get_recipe("h3_4step_sde").model == "h3" and get_recipe("h3_4step_sde").base == "MiniMaxAI/MiniMax-H3"


def test_wan_student_layout_matches_the_checkpoints():
    """The adapters are the network's only trainable tensors, under the names of the released checkpoints."""
    net = WanPTD(None, hops=HOPS, rank=RANK, transformer=_tiny_transformer())
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    assert trainable == _adapter_names()
    assert len(trainable) == (10 * BLOCKS + 1) * HOPS * 2 and len(WAN_LORA_TARGETS) == 6
    assert set(net.state_dict()) - {n for n, _ in net.named_parameters()} == set()  # no persistent buffers to load
    a = net.transformer.blocks[0].attn1.to_q.lora_A[0].weight
    assert tuple(a.shape) == (RANK, 24)
    out = net.transformer.proj_out.main
    assert tuple(out.lora_A[0].weight.shape) == (out.out_features, out.in_features)  # an exact dense per-hop delta


def test_wan_timestep_embedding_and_query_key_norm_follow_the_original_formulas():
    """In float32 the float64 sinusoid and the round-then-scale norm agree with the Diffusers modules they replace."""
    timestep = torch.tensor([999.0, 857.0, 0.5], dtype=torch.float64)
    sinusoid = _timestep_sinusoid(32, timestep)
    reference = Timesteps(num_channels=32, flip_sin_to_cos=True, downscale_freq_shift=0)(timestep.float())
    assert sinusoid.dtype == torch.float32 and torch.allclose(sinusoid, reference, atol=1e-5, rtol=0)
    norm = torch.nn.RMSNorm(24, eps=1e-6)
    torch.nn.init.normal_(norm.weight, mean=1.0, std=0.2)
    x = torch.randn(2, 5, 24, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(_rms_norm_forward(norm, x), norm(x), atol=1e-6, rtol=0)
    half = _rms_norm_forward(norm.to(torch.bfloat16), x.to(torch.bfloat16))  # normalised in float32, rounded, then scaled
    assert half.dtype == torch.bfloat16 and torch.allclose(half.float(), norm.float()(x), atol=0.05, rtol=0)


def test_wan_forward_is_the_base_model_until_an_adapter_is_set_and_routes_by_hop():
    """With every weight in float32 the forward is the Diffusers forward of the base model; it returns float32."""
    base = _tiny_transformer()
    net = WanPTD(None, hops=HOPS, rank=RANK, transformer=copy.deepcopy(base))
    x, cond = _inputs()
    t = torch.tensor([0.667], dtype=torch.float64)
    with torch.no_grad():
        reference = base(hidden_states=x, timestep=1000 * t.float(), encoder_hidden_states=cond, return_dict=False)[0]
        zero = [net(x, t, cond, hop=h) for h in range(HOPS)]
        assert all(out.dtype == torch.float32 and torch.allclose(out, reference, atol=1e-4, rtol=0) for out in zero)
        torch.nn.init.normal_(net.transformer.blocks[1].ffn.net[2].lora_B[2].weight, std=0.5)
        routed = [net(x, t, cond, hop=h) for h in range(HOPS)]
    assert reference.shape == x.shape
    assert all(torch.equal(routed[h], zero[h]) for h in (0, 1, 3)) and not torch.allclose(routed[2], zero[2], atol=1e-3)
    for bad in (None, HOPS, -1):
        try:
            net(x, t, cond, hop=bad)
        except ValueError:
            continue
        raise AssertionError(f"hop {bad!r} must be rejected")


def test_wan_checkpoint_loads_into_the_student(tmp_path):
    """A float32 adapter checkpoint (with the training-only curvature heads) loads into the student held in bfloat16."""
    source = WanPTD(None, hops=HOPS, rank=RANK, transformer=_tiny_transformer())
    g = torch.Generator().manual_seed(2)
    state = {}
    for name, p in source.named_parameters():
        if p.requires_grad:
            state[name] = torch.randn(p.shape, generator=g) * 0.05
    state["transformer.proj_out.fan_chead.heads.0.weight"] = torch.randn(8, 24, generator=g)  # not loaded
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt"))

    net = WanPTD(None, hops=HOPS, rank=RANK, transformer=_tiny_transformer())
    cast_(net, torch.bfloat16, net.keep_fp32)
    net.freeze()
    frozen = {n: p.clone() for n, p in net.named_parameters() if not p.requires_grad}
    checkpoint.load_model(net, str(tmp_path / "ckpt"))
    params = dict(net.named_parameters())
    for name in _adapter_names():
        assert params[name].dtype == torch.bfloat16
        assert torch.equal(params[name], state[name].to(torch.bfloat16)), name
    assert all(torch.equal(params[n], v) for n, v in frozen.items())
    for name in ("transformer.blocks.0.attn1.to_q.base.weight", "transformer.condition_embedder.time_embedder.linear_1.weight",
                 "transformer.scale_shift_table", "transformer.blocks.0.norm2.weight"):
        assert params[name].dtype == torch.bfloat16, name
    assert net.transformer.rope.freqs_cos.dtype == torch.float32


class _ToyWan:
    """A single-tensor student on the Wan clock with hop-specific affine bfloat16 heads."""

    N_HOPS = 4

    def __init__(self):
        from ptd.schedule import Clock

        self.clock = Clock(1.0)

    def latents(self, noise, t):
        return self.clock.latents(noise, t)

    def flow_to_x0(self, x, v, t):
        return self.clock.flow_to_x0(x, v, t)

    def sigma(self, t):
        return self.clock.sigma(t)

    def __call__(self, x, t, condition, hop):
        return (0.5 * x - 0.1 * (hop + 1)).to(torch.bfloat16)


def test_wan_transitions_take_new_noise():
    """The initial noise is the first draw of the clip's generator; every transition takes the next draw, not the first."""
    shape = [16, 2, 4, 4]
    noise, gen = wan_noise(shape, 7, "cpu")
    reference = torch.Generator().manual_seed(7)
    draws = [torch.randn(1, *shape, generator=reference) for _ in range(4)]
    assert noise.dtype == torch.float32 and torch.equal(noise, draws[0])

    net = _ToyWan()
    grid = hop_grid(get_recipe("wan21_1p3b_4step_sde"), None)
    latents = sample(net, noise, None, grid, renoise=1.0, generator=gen)
    x = net.latents(noise, grid[0])
    for k in range(3):  # the re-noised transitions, replayed with draws 2 to 4
        t = grid[k].expand(1)
        x0 = net.flow_to_x0(x, net(x.to(torch.bfloat16), t, None, hop=k).float(), t)
        sigma = float(net.sigma(grid[k + 1]))
        x = (1 - sigma) * x0 + sigma * draws[k + 1]
    expected = x + float(grid[4] - grid[3]) * net(x.to(torch.bfloat16), grid[3].expand(1), None, hop=3).float()
    assert latents.dtype == torch.float32 and torch.allclose(latents, expected, atol=1e-5, rtol=0)
    again, gen2 = wan_noise(shape, 7, "cpu")
    assert torch.equal(sample(net, again, None, grid, renoise=1.0, generator=gen2), latents)
    other, gen3 = wan_noise(shape, 8, "cpu")
    assert not torch.equal(sample(net, other, None, grid, renoise=1.0, generator=gen3), latents)
