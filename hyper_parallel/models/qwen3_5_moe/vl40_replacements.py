# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""VL40 model-owned replacements: preserved-parameter gated GQA and offset RMSNorm.

The replacements keep every source parameter identity, name and initialization
so the optimizer layout and initial parameter hash are unchanged.  The gated
GQA keeps the original Q/K/V projections and dynamically packs their weights
into HP's grouped Q/K/V/gate order for one GEMM per layer.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from hyper_parallel.components.checkpoint import InterleaveGateQKV
from hyper_parallel.components.modules.attention.gated_grouped_query_attention.gated_grouped_query_attention import (
    GatedGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.ops import grouped_query_attention
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.models.replacement import ModuleReplacementRequest, module_replacement
from hyper_parallel.core import vl40


def _pack_gated_qkv(q_weight: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor,
                    num_key_value_heads: int, num_key_value_groups: int,
                    head_dim: int, v_head_dim: int) -> torch.Tensor:
    """Differentiably pack separate Q/gate, K and V weights into grouped rows."""
    q_gate = q_weight.reshape(
        num_key_value_heads, num_key_value_groups, 2, head_dim, q_weight.shape[-1],
    )
    query, gate = q_gate.unbind(2)
    query = query.reshape(num_key_value_heads, num_key_value_groups * head_dim, q_weight.shape[-1])
    gate = gate.reshape(num_key_value_heads, num_key_value_groups * head_dim, q_weight.shape[-1])
    key = k_weight.reshape(num_key_value_heads, head_dim, k_weight.shape[-1])
    value = v_weight.reshape(num_key_value_heads, v_head_dim, v_weight.shape[-1])
    return torch.cat((query, key, value, gate), dim=1).flatten(0, 1)


class PreservedGatedGroupedQueryAttention(GatedGroupedQueryAttentionModule):
    """CP1 HP gated GQA that keeps the original HF Q/K/V parameter children."""

    def __init__(self, *, module: nn.Module) -> None:
        """Retain the source attention children and copy its algorithm options."""
        nn.Module.__init__(self)
        config = module.config
        self.config = config
        self.layer_idx = getattr(module, "layer_idx", None)
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        if self.num_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.qk_head_dim = int(getattr(module, "head_dim", getattr(config, "head_dim", 0)))
        self.v_head_dim = self.qk_head_dim
        if (self.num_key_value_heads, self.num_key_value_groups, self.qk_head_dim) != (2, 8, 256):
            raise ValueError("Unexpected Qwen3.5 gated GQA geometry")
        self.qkv_split_sizes = (
            self.num_key_value_groups * self.qk_head_dim,
            self.qk_head_dim,
            self.v_head_dim,
        )
        self.qkv_group_width = sum(self.qkv_split_sizes)
        self.gated_qkv_group_width = self.qkv_group_width + self.num_key_value_groups * self.qk_head_dim
        self.fuse_qkv = True
        self._config_initialization = False
        self._source_is_fused = False
        self._source_projection_names = ("q_proj", "k_proj", "v_proj")
        self.attention_interface = grouped_query_attention
        self.scaling = getattr(module, "scaling", self.qk_head_dim ** -0.5)
        dropout = getattr(module, "attention_dropout", 0.0)
        self.attention_dropout = dropout.p if isinstance(dropout, nn.Dropout) else float(dropout)
        self.is_causal = getattr(module, "is_causal", True)
        self.sliding_window = getattr(config, "sliding_window", None)
        self.rotary_interleaved = getattr(
            module, "rotary_interleaved",
            getattr(config, "rope_interleave", getattr(config, "rope_interleaved", False)),
        )
        options = vl40.active_options()
        if any(getattr(module, name).bias is not None for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
            raise ValueError("Expected bias-free gated GQA projections")
        for name, child in module.named_children():
            if options is not None and options.offset_norm and name in ("q_norm", "k_norm"):
                child = OffsetRMSNormModule(module=child)
                child._hp_reset_after_materialization = True  # pylint: disable=protected-access
                vl40.stat("offset_norm", "replaced")
            setattr(self, name, child)
        vl40.stat("insight_gqa", "attached")
        self.train(module.training)

    def split_projection(self, hidden_states: torch.Tensor) -> tuple:
        """Project all four branches with one GEMM over dynamically packed weights."""
        weights = [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight]
        local = [weight.to_local() if isinstance(weight, DTensor) else weight for weight in weights]
        packed = _pack_gated_qkv(
            local[0], local[1], local[2], self.num_key_value_heads, self.num_key_value_groups,
            self.qk_head_dim, self.v_head_dim,
        )
        shape = hidden_states.shape[:-1]
        projected = functional.linear(hidden_states, packed).view(
            *shape, self.num_key_value_heads, self.gated_qkv_group_width,
        )
        query, key, value, gate = projected.split(
            (*self.qkv_split_sizes, self.num_key_value_groups * self.qk_head_dim), dim=-1,
        )
        return (
            query.reshape(*shape, self.num_heads, self.qk_head_dim),
            key,
            value,
            gate.reshape(*shape, -1),
        )

    def make_transforms(self) -> list:
        """No checkpoint transform is needed; every source parameter is retained."""
        return []


@module_replacement
def vl40_gated_gqa_factory(*, module: nn.Module, module_fqn: str, context: Any) -> nn.Module:
    """Replacement factory for the 10 Qwen3.5 full-attention layers."""
    del module_fqn, context
    return PreservedGatedGroupedQueryAttention(module=module)


@module_replacement
def vl40_offset_norm_factory(*, module: nn.Module, module_fqn: str, context: Any) -> nn.Module:
    """Replacement factory for the 101 language-model zero-centered RMSNorms."""
    del module_fqn, context
    vl40.stat("offset_norm", "replaced")
    return OffsetRMSNormModule(module=module)


def vl40_module_requests(options: Any) -> tuple[ModuleReplacementRequest, ...]:
    """Build the opt-in module replacement requests for GQA and offset norms."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # pylint: disable=C0415
        Qwen3_5MoeAttention,
        Qwen3_5MoeRMSNorm,
    )
    requests: list[ModuleReplacementRequest] = []
    if options.insight_gqa:
        requests.append(ModuleReplacementRequest(
            match=("model.language_model.layers.*.self_attn",),
            target=vl40_gated_gqa_factory,
            origin="vl40",
            module_type=Qwen3_5MoeAttention,
            exact_type=True,
            declaration_id="vl40:insight_gqa",
        ))
    if options.offset_norm:
        patterns = [
            "model.language_model.layers.*.input_layernorm",
            "model.language_model.layers.*.post_attention_layernorm",
            "model.language_model.norm",
        ]
        if not options.insight_gqa:
            patterns.extend((
                "model.language_model.layers.*.self_attn.q_norm",
                "model.language_model.layers.*.self_attn.k_norm",
            ))
        requests.append(ModuleReplacementRequest(
            match=tuple(patterns),
            target=vl40_offset_norm_factory,
            origin="vl40",
            module_type=Qwen3_5MoeRMSNorm,
            exact_type=True,
            declaration_id="vl40:offset_norm",
        ))
    return tuple(requests)


def probe_gated_gqa() -> dict[str, Any]:
    """Verify row conversion, output and inverse gradient permutation."""
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    layout = InterleaveGateQKV(2, 8, 256, 256)
    names = ["q", "k", "v"]
    source = (torch.arange(9216 * 32, device=device).float() * .02).sin().bfloat16().view(-1, 32)
    leaves = [weight.clone().requires_grad_() for weight in source.split((8192, 512, 512))]
    native = layout.convert(dict(zip(names, leaves)), names, ["packed"])["packed"]
    packed = _pack_gated_qkv(leaves[0], leaves[1], leaves[2], 2, 8, 256, 256)
    torch.testing.assert_close(packed, native, atol=0, rtol=0)
    x = (torch.arange(32 * 32, device=device).float() * .03).cos().view(32, 32).bfloat16().requires_grad_()
    y = functional.linear(x, packed)
    q, k, v = [functional.linear(x, weight) for weight in leaves]
    ref = _pack_gated_qkv(q.T.contiguous(), k.T.contiguous(), v.T.contiguous(), 2, 8, 256, 256).T.contiguous()
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    upstream = native.T.contiguous()
    dx, *grads = torch.autograd.grad(y, [x, *leaves], upstream)
    target = layout.reverse_op.convert({"packed": upstream.T.contiguous() @ x.detach()}, ["packed"], names)
    for key, grad in zip(names, grads, strict=True):
        torch.testing.assert_close(grad, target[key], atol=0, rtol=0)
    torch.testing.assert_close(dx, upstream @ native, atol=0, rtol=0)
    return {"passed": True, "conversion": True, "projection": True, "backward": True}


def probe_offset_norm() -> dict[str, Any]:
    """Use actual hidden and query/key widths, nonuniform gradients and gain."""
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    results = []
    for shape in ((1, 128, 2048), (1, 128, 16, 256), (1, 128, 2, 256)):
        values = torch.arange(torch.Size(shape).numel(), device=device).float().reshape(shape)
        x = (values * 0.021).cos().bfloat16().requires_grad_()
        grad = (values * 0.057).sin().bfloat16()
        scale = (torch.arange(shape[-1], device=device).float().sin() * 0.025).bfloat16().requires_grad_()
        eps = 1e-6
        ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        ref = (ref * (1 + scale.float())).bfloat16()
        actual = OffsetRMSNormModule.forward(SimpleNamespace(weight=scale, eps=eps), x)
        baseline = [ref, *torch.autograd.grad(ref, (x, scale), grad)]
        fused = [actual, *torch.autograd.grad(actual, (x, scale), grad)]
        errors = []
        for left, right in zip(baseline, fused, strict=True):
            torch.testing.assert_close(left.float(), right.float(), atol=0.002, rtol=0.01)
            errors.append(float((left.float() - right.float()).abs().max()))
        results.append({"shape": shape, "max_abs": errors})
    return {"passed": True, "samples": results}
