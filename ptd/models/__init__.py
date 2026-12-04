# SPDX-FileCopyrightText: Copyright (c) 2026 EPFL VITA Lab (PTD adaptations and supporting code). All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 (``h3``) and Wan2.1 (``wan``) as PTD students.

A network takes ``(x_t, t, condition, hop)`` with ``t = 0`` clean and returns the hop's mean velocity on the shared
clock.  ``build_student`` constructs it on rank 0 (meta elsewhere), shards it with FSDP2 and broadcasts the weights.
"""

from __future__ import annotations

import torch

from ptd.dist import build_on_rank0, shard
from ptd.recipes import Recipe


def default_model(recipe: Recipe) -> str:
    return recipe.base


def build_student(recipe: Recipe, model: str, transformer_subfolder: str = "transformer"):
    if recipe.model == "wan21":
        from ptd.models.wan import WanPTD

        net = build_on_rank0(lambda: WanPTD(model, hops=recipe.hops, rank=recipe.lora_rank))
        # the base and the adapters are held in bfloat16, as in the students' training and evaluation
        shard(net, storage_dtype=torch.bfloat16)
        net.eval()
        return net
    if recipe.model != "h3":
        raise ValueError(f"unknown model family {recipe.model!r}")
    from ptd.models.h3 import MiniMaxH3PTD, resolve_model_root

    root = resolve_model_root(model)
    net = build_on_rank0(lambda: MiniMaxH3PTD(root, hops=recipe.hops, ranks=[recipe.lora_rank] * recipe.hops,
                                              refiner_lora=True, transformer_subfolder=transformer_subfolder))
    shard(net, storage_dtype=torch.float32)
    net.eval()
    return net
