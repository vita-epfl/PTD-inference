# SPDX-FileCopyrightText: Copyright (c) 2025 The Wan Team and The HuggingFace Team. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 EPFL VITA Lab (PTD adaptations and supporting code). All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Based on the Wan2.1 inference code of Hugging Face Diffusers, with minor PTD-specific adaptations by EPFL VITA Lab.
# See NOTICE for upstream attribution.

"""Wan2.1 text-to-video (Diffusers layout) as a PTD student.

Time: Wan is rectified flow with ``sigma = t`` and predicts ``flow = eps - x0 = dx/dt``; the transformer reads
``1000 t``.  Latents are ``[B, 16, F, H, W]`` (8x spatial, 4x temporal; 81 frames at 480x832 -> ``[16, 21, 60, 104]``).

Student: one LoRA expert per hop on every transformer block's self- and cross-attention projections (``to_q``, ``to_k``,
``to_v``, ``to_out.0``) and feed-forward layers (``ffn.net.0.proj``, ``ffn.net.2``); the output projection becomes
``PTDOutputProj`` (per-hop LoRA for the mean velocity).  The student is sampled without guidance: one forward per hop.

Precision: the students were trained and evaluated with the precision layout of the original Wan2.1 code, and
``WanPTD`` computes the same way.  All weights, the adapters included, are held in bfloat16.  Attention and feed-forward
branches run in bfloat16; the residual stream between them, the norms, the modulation, the timestep embedding (from a
float64 sinusoid) and the output projection compute in float32, and the mean velocity is returned in float32.
(Diffusers' own forward rounds the residual stream to bfloat16 after every branch, which moves the first hop of these
students by several percent.)

Conditioning is the UMT5 text embedding of the prompt (``WanTextEncoder``); ``WanVAE`` decodes the latents.
"""

from __future__ import annotations

import html
import re
import types
from typing import List, Optional, Sequence

import torch
from torch import nn
from diffusers.models import WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

from ptd.modules import HopLoRALinear, HopRef, PTDOutputProj
from ptd.schedule import Clock

WAN_FPS = 16
WAN_TEXT_LEN = 512
WAN_LATENT_CHANNELS = 16

# Linear layers of a transformer block that carry a per-hop LoRA (qualified-name suffixes below ``blocks``).
WAN_LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "ffn.net.0.proj", "ffn.net.2")


def wan_input_shape(frames: int, height: int = 480, width: int = 832) -> List[int]:
    """Latent shape ``[16, F, H, W]`` of a clip with ``frames`` frames (``4 n + 1``) at ``height x width``."""
    if (frames - 1) % 4 or height % 16 or width % 16:
        raise ValueError(f"Wan2.1 clips have 4 n + 1 frames and sides divisible by 16, got {frames} frames at {height}x{width}")
    return [WAN_LATENT_CHANNELS, (frames - 1) // 4 + 1, height // 8, width // 8]


def _fp32_region(device_type: str):
    """The original Wan code computes the timestep embedding and the output projection under
    ``autocast(dtype=float32)``: the operators run in at least float32 whatever dtype the weights are held in.  PyTorch
    offers float32 autocast on CUDA only; elsewhere the region computes in the weights' dtype."""
    if device_type == "cuda":
        return torch.autocast("cuda", dtype=torch.float32)
    return torch.autocast(device_type, enabled=False)


def _timestep_sinusoid(dim: int, timestep: torch.Tensor) -> torch.Tensor:
    """The ``[cos, sin]`` timestep embedding of the original Wan code: computed in float64, returned in float32."""
    half = dim // 2
    position = timestep.to(torch.float64)
    freqs = torch.pow(10000, -torch.arange(half, device=position.device, dtype=torch.float64) / half)
    angle = torch.outer(position, freqs)
    return torch.cat([torch.cos(angle), torch.sin(angle)], dim=1).float()


def _rms_norm_forward(self: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """The query / key norm as the original ``WanRMSNorm`` rounds it: normalised in float32, rounded to the input
    dtype, then scaled by the weight."""
    dims = tuple(range(-len(self.normalized_shape), 0))
    eps = torch.finfo(x.dtype).eps if self.eps is None else self.eps
    wide = x.float()
    normed = (wide * torch.rsqrt(wide.pow(2).mean(dim=dims, keepdim=True) + eps)).type_as(x)
    return normed if self.weight is None else normed * self.weight


def _block_forward(self, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb):
    """``WanTransformerBlock.forward`` with a float32 residual stream: the norms and the modulation compute in float32,
    the attention and feed-forward branches in the text embedding's dtype (bfloat16), and their outputs are added in
    float32."""
    core = encoder_hidden_states.dtype
    shift, scale, gate, c_shift, c_scale, c_gate = (self.scale_shift_table + timestep_proj.float()).chunk(6, dim=1)
    # self-attention
    normed = self.norm1(hidden_states).float()
    normed = (normed * (1 + scale) + shift).to(core)
    hidden_states = hidden_states.float() + self.attn1(hidden_states=normed, rotary_emb=rotary_emb) * gate
    # cross-attention
    normed = self.norm2(hidden_states.float()).to(core)
    hidden_states = hidden_states + self.attn2(hidden_states=normed, encoder_hidden_states=encoder_hidden_states)
    # feed-forward
    normed = (self.norm3(hidden_states.float()) * (1 + c_scale) + c_shift).to(core)
    return hidden_states.float() + self.ffn(normed).float() * c_gate


def _transformer_forward(self, hidden_states, timestep, encoder_hidden_states):
    """``WanTransformer3DModel.forward`` for text-to-video with one timestep per sample, in the precision layout of
    the original Wan code (module docstring).  Returns the float32 flow."""
    batch_size, _, num_frames, height, width = hidden_states.shape
    p_t, p_h, p_w = self.config.patch_size
    ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w
    embedder = self.condition_embedder
    device_type = hidden_states.device.type

    rotary_emb = self.rope(hidden_states)
    hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2).contiguous()
    with _fp32_region(device_type):
        temb = embedder.time_embedder(_timestep_sinusoid(embedder.timesteps_proj.num_channels, timestep))
        timestep_proj = embedder.time_proj(embedder.act_fn(temb))
    timestep_proj = timestep_proj.unflatten(1, (6, -1))
    encoder_hidden_states = embedder.text_embedder(encoder_hidden_states)

    for block in self.blocks:
        hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

    shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    hidden_states = self.norm_out(hidden_states.float()) * (1 + scale) + shift
    with _fp32_region(device_type):
        hidden_states = self.proj_out(hidden_states.float())
    hidden_states = hidden_states.reshape(batch_size, ppf, pph, ppw, p_t, p_h, p_w, hidden_states.shape[-1] // (p_t * p_h * p_w))
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def _wrap_linears(root: nn.Module, targets: Sequence[str], wrap) -> int:
    """Replace every ``nn.Linear`` under *root* whose qualified name ends with one of *targets*."""
    n = 0
    for name, mod in list(root.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(name == t or name.endswith("." + t) for t in targets):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        if attr.isdigit():
            parent[int(attr)] = wrap(mod)
        else:
            setattr(parent, attr, wrap(mod))
        n += 1
    return n


def _in_meta_context() -> bool:
    return torch.empty(0).device.type == "meta"


class WanPTD(nn.Module):
    """Wan2.1 transformer + PTD adapters (``hops`` hop experts of rank ``rank``).

    ``transformer``: a ready ``WanTransformer3DModel`` to wrap instead of loading ``model_path`` (tests)."""

    ADAPTERS = ("lora_",)

    def __init__(self, model_path: Optional[str], hops: int, rank: int, transformer: Optional[WanTransformer3DModel] = None):
        super().__init__()
        if transformer is not None:
            self.transformer = transformer
        elif _in_meta_context():  # non-zero ranks: structure only, weights arrive from rank 0 after sharding
            config = WanTransformer3DModel.load_config(model_path, subfolder="transformer")
            self.transformer = WanTransformer3DModel.from_config(config)
        else:
            self.transformer = WanTransformer3DModel.from_pretrained(model_path, subfolder="transformer")
        tr = self.transformer
        tr.forward = types.MethodType(_transformer_forward, tr)
        self.clock = Clock(1.0)

        self.N_HOPS = int(hops)
        self.rank = int(rank)
        self._hop_ref = HopRef(self.N_HOPS)

        def wrap(lin: nn.Linear) -> HopLoRALinear:
            return HopLoRALinear(lin, [self.rank] * self.N_HOPS, self._hop_ref)

        n_wrapped = _wrap_linears(tr.blocks, WAN_LORA_TARGETS, wrap)
        if n_wrapped != 10 * len(tr.blocks):
            raise RuntimeError(f"expected {10 * len(tr.blocks)} block targets, wrapped {n_wrapped}")
        tr.proj_out = PTDOutputProj(tr.proj_out, self._hop_ref)
        for block in tr.blocks:
            block.forward = types.MethodType(_block_forward, block)
        for module in tr.blocks.modules():
            if isinstance(module, nn.RMSNorm):
                module.forward = types.MethodType(_rms_norm_forward, module)
        self.freeze()

    # ------------------------------------------------------------------------------------------------- parameters
    def freeze(self) -> None:
        """Flag the adapters as the network's only trainable parameters: ``ptd.checkpoint.load_model`` loads exactly
        those from a PTD checkpoint; everything else is the frozen release."""
        for n, p in self.transformer.named_parameters():
            p.requires_grad_(any(k in n for k in self.ADAPTERS))

    @staticmethod
    def keep_fp32(name: str) -> bool:
        """Whether a tensor of this module (qualified name) stays float32 when the network is cast to bfloat16: the
        rotary tables only."""
        return name.startswith("transformer.rope.")

    def shard(self, mesh, mp_policy, fp32_mp_policy) -> None:
        """FSDP2: one group per transformer block and one root group.  The weights are computed in the dtype they are
        held in (bfloat16), so the groups do not cast them."""
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        as_stored = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=None, cast_forward_inputs=False)
        tr = self.transformer
        for block in tr.blocks:
            fully_shard(block, mesh=mesh, mp_policy=as_stored)
        fully_shard(tr, mesh=mesh, mp_policy=as_stored, reshard_after_forward=False)
        self.freeze()  # sharding replaces the parameters

    def reset_buffers(self) -> None:
        """Recompute the non-persistent rotary tables after meta-device materialisation."""
        config = self.transformer.config
        rope = self.transformer.rope
        new = WanRotaryPosEmbed(attention_head_dim=config.attention_head_dim, patch_size=config.patch_size,
                                max_seq_len=config.rope_max_seq_len, theta=getattr(config, "rope_theta", 10000.0))
        new = new.to(rope.freqs_cos.device)
        with torch.no_grad():
            rope.freqs_cos.copy_(new.freqs_cos)
            rope.freqs_sin.copy_(new.freqs_sin)

    # --------------------------------------------------------------------------------------------------- forward
    def forward(self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor, hop: Optional[int] = None) -> torch.Tensor:
        """The mean velocity of hop ``hop`` (``flow = dx/dt``, float32) at time ``t`` (``[B]``, ``0`` clean).  The state
        and the text embedding enter in the base's dtype (``x_t``'s)."""
        if hop is None or not 0 <= int(hop) < self.N_HOPS:
            raise ValueError(f"the student forward needs hop in [0, {self.N_HOPS - 1}], got {hop!r}")
        self._hop_ref.h = int(hop)
        timestep = 1000 * self.clock.sigma(t)
        return self.transformer(x_t, timestep, condition.to(x_t.dtype))

    def flow_to_x0(self, x: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.clock.flow_to_x0(x, v, t)

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.clock.sigma(t)

    def latents(self, noise: torch.Tensor, t_init: torch.Tensor) -> torch.Tensor:
        return self.clock.latents(noise, t_init)


# --------------------------------------------------------------------------------------------- text encoder and VAE
def prompt_clean(text: str) -> str:
    import ftfy

    text = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
    return re.sub(r"\s+", " ", text).strip()


class WanTextEncoder:
    """UMT5-XXL (bfloat16, eager attention) as the students' training ran it: 512 tokens, embeddings past the prompt
    zeroed."""

    def __init__(self, model_path: str, device=None):
        from transformers import T5TokenizerFast, UMT5EncoderModel

        # eager attention: other attention kernels round differently in bfloat16 and move the embedding by a few percent
        self.model = UMT5EncoderModel.from_pretrained(model_path, subfolder="text_encoder", dtype=torch.bfloat16,
                                                      attn_implementation="eager")
        self.model.eval().requires_grad_(False).to(device)
        self.tokenizer = T5TokenizerFast.from_pretrained(model_path, subfolder="tokenizer")

    @torch.no_grad()
    def encode(self, prompts: List[str]) -> torch.Tensor:
        """``[B, 512, 4096]`` float32."""
        prompts = [prompt_clean(p) for p in prompts]
        inputs = self.tokenizer(prompts, padding="max_length", max_length=WAN_TEXT_LEN, truncation=True,
                                add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        ids, mask = inputs.input_ids, inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()
        device = self.model.device
        emb = self.model(ids.to(device), mask.to(device)).last_hidden_state.to(dtype=torch.float32, device=device)
        emb = [u[:v] for u, v in zip(emb, seq_lens)]
        return torch.stack([torch.cat([u, u.new_zeros(WAN_TEXT_LEN - u.size(0), u.size(1))]) for u in emb], dim=0)


class WanVAE:
    """The Wan2.1 video VAE, decoding to pixels in [-1, 1].  It runs in float32, as in the original Wan code and in the
    students' evaluation."""

    def __init__(self, model_path: str, device=None, dtype: torch.dtype = torch.float32):
        from diffusers.models import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        self.vae.eval().requires_grad_(False)
        self.vae.to(device=device, dtype=dtype)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """``[B, 3, T, H, W]`` in [-1, 1] from latents ``[B, 16, F, H, W]``."""
        cfg = self.vae.config
        latents = latents.to(device=self.vae.device, dtype=self.vae.dtype)
        mean = torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        inv_std = 1.0 / torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        return self.vae.decode(latents / inv_std + mean, return_dict=False)[0].clip_(-1.0, 1.0)
