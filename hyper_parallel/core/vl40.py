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
"""Native VL40 optimization switches, counters and shared helpers.

The historical VL40 experiments lived in an external plugin.  This module is
the in-repository home for the same behaviour: option activation, hit/fallback
counters, probe checks, gradient-span helpers, dense AdamW planning and the
row-selective input embedding helpers.  All entry points are inert unless the
matching :class:`Vl40OptConfig` switch is enabled.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any, Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as functional

_ACTIVE_OPTIONS: Any = None
_STATS: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
_CHECKS: dict[str, Any] = {}
_DTENSOR_CLS: Any = None


def activate(options: Any) -> None:
    """Publish the process-wide VL40 switch object for the current training run."""
    global _ACTIVE_OPTIONS
    _ACTIVE_OPTIONS = options


def deactivate() -> None:
    """Clear the process-wide VL40 switch object."""
    global _ACTIVE_OPTIONS
    _ACTIVE_OPTIONS = None


def active_options() -> Any:
    """Return the active ``Vl40OptConfig`` or ``None`` when disabled."""
    return _ACTIVE_OPTIONS


def stat(feature: str, key: str, value: int = 1) -> None:
    """Increment one runtime hit/fallback counter for a feature."""
    _STATS[feature][key] += int(value)


def feature_counter(feature: str) -> dict[str, int]:
    """Return the shared counter mapping for one feature."""
    return _STATS[feature]


def record_check(feature: str, payload: Any) -> None:
    """Store one local probe result for later evidence export."""
    _CHECKS[feature] = payload


def snapshot() -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Return a copy of the local counters and probe checks."""
    return ({name: dict(values) for name, values in _STATS.items()}, dict(_CHECKS))


def reset() -> None:
    """Reset local counters and probe checks (used by tests)."""
    _STATS.clear()
    _CHECKS.clear()


def feature_stats(feature: str) -> dict[str, int]:
    """Return a copy of one feature's counters."""
    return dict(_STATS[feature])


def restore_feature_stats(feature: str, values: dict[str, int]) -> None:
    """Restore one feature's counters in place after an internal probe."""
    counter = _STATS[feature]
    counter.clear()
    counter.update(values)


def local(tensor: Any) -> Any:
    """Return the actual local operand that HP dispatch would pass to a kernel."""
    global _DTENSOR_CLS
    if _DTENSOR_CLS is None:
        from hyper_parallel.core.dtensor.dtensor import DTensor  # pylint: disable=C0415
        _DTENSOR_CLS = DTensor
    return tensor._local_tensor if isinstance(tensor, _DTENSOR_CLS) else tensor  # pylint: disable=W0212


def spans(gradients: Iterable[torch.Tensor]):
    """Coalesce only adjacent, non-overlapping, homogeneous dense ranges.

    Yields the original tensor for non-contiguous/empty leaves and flat views
    for consecutive ranges sharing one storage and dtype.  This is the same
    grouping rule as the historical clip/one_scale experiments.
    """
    by_storage = defaultdict(list)
    for grad in gradients:
        if grad.numel() and grad.is_contiguous():
            by_storage[grad.untyped_storage()].append(grad)
        else:
            yield grad
    for views in by_storage.values():
        if len(views) == 1:
            yield views[0]
            continue
        ordered = sorted(views, key=lambda tensor: tensor.storage_offset())
        first = ordered[0]
        start = first.storage_offset()
        stop = start
        for grad in ordered:
            if grad.dtype != first.dtype or grad.storage_offset() != stop:
                yield first.as_strided((stop - start,), (1,), start)
                start = grad.storage_offset()
                stop = start
                first = grad
            stop += grad.numel()
        yield first.as_strided((stop - start,), (1,), start)


class Vl40GradState:
    """Per-trainer cache and divisor state for clip / one_scale."""

    def __init__(self, *, clip: bool = False, one_scale: bool = False,
                 host_fastpath: bool = False) -> None:
        """Create a state for one trainer process."""
        self.clip = bool(clip)
        self.one_scale = bool(one_scale)
        self.host_fastpath = bool(host_fastpath)
        self.cache: dict[str, Any] = {}
        self.sig_cache: dict[str, Any] = {}
        self.pending_divisor: Any = None

    @property
    def enabled(self) -> bool:
        """Whether either clipping optimization is active."""
        return self.clip or self.one_scale


def cached_grad_groups(state: Vl40GradState, params: list[Any], parameter_layouts: Any, module: Any):
    """Return grad groups, reusing static grouping metadata while layouts match."""
    build = module._build_grad_groups  # pylint: disable=W0212
    if parameter_layouts is not None:
        return build(params, parameter_layouts)
    inputs = [module._get_grad_obj(param) for param in params]  # pylint: disable=W0212
    if any(grad is None or not module._is_dtensor(grad) for grad in inputs):  # pylint: disable=W0212
        return build(params)
    tag = tuple((id(param), id(grad._layout)) for param, grad in zip(params, inputs, strict=True))
    if tag != state.cache.get("key"):
        values = build(params)
        if any(module._get_param_mesh_info(param)[2] for param in params):  # pylint: disable=W0212
            return values
        _, all_grads, norms, keys, meshes, device, is_dtensor = values
        if len(all_grads) == len(params) and all(a is b for a, b in zip(all_grads, norms, strict=True)):
            state.cache.update(
                key=tag, keys=keys, meshes=meshes, device=device, dt=is_dtensor,
                layouts=tuple(grad._layout for grad in inputs),
            )
            stat("clip", "refresh")
        return values
    local_grads = [grad._local_tensor for grad in inputs]  # pylint: disable=W0212
    mapping = defaultdict(list)
    for key, grad in zip(state.cache["keys"], local_grads, strict=True):
        mapping[key].append(grad)
    stat("clip", "cache")
    return module._GradGroups(  # pylint: disable=W0212
        mapping, local_grads, local_grads, state.cache["keys"], state.cache["meshes"],
        state.cache["device"], state.cache["dt"],
    )


def clip_with_spans(all_grads: list[torch.Tensor], scale_fn: Any, max_norm: float,
                    total_norm: torch.Tensor, foreach: Any) -> None:
    """Run the native clip writeback over merged contiguous spans."""
    compact = list(spans(all_grads))
    scale_fn(compact, max_norm, total_norm, foreach)
    stat("clip", "calls", len(compact))
    stat("clip", "leaves", len(all_grads))


def clip_probe() -> dict[str, Any]:
    """Check span merging against the original clip writeback for holes and empty shards."""
    from hyper_parallel.core.utils import clip_grad as hp  # pylint: disable=C0415
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    x = (torch.arange(128, device=device).float() * 0.125).sin().bfloat16()
    for norm in (0.8, 3.052):
        values = [x.clone(), x.clone()]
        for index, data in enumerate(values):
            a, b, _, c, d = data.split([32, 16, 32, 24, 24])
            grads = [c, a, d, b, b[:0]]
            total = torch.tensor(norm, device=device)
            if index == 0:
                hp._clip_grads_with_norm_(grads, 1., total, False)  # pylint: disable=W0212
            else:
                compact = list(spans(grads))
                hp._clip_grads_with_norm_(compact, 1., total, False)  # pylint: disable=W0212
        torch.testing.assert_close(values[0], values[1], atol=0, rtol=0)
    return {"passed": True, "clipped_and_unclipped": True, "gap": True, "empty": True}


def normalized_total_norm(state: Vl40GradState, raw_norm: torch.Tensor) -> torch.Tensor:
    """Divide the raw global L2 norm by the positive supervision divisor."""
    if state.pending_divisor is None:
        raise RuntimeError("one_scale requires loss_normalize to provide the divisor first")
    return raw_norm / state.pending_divisor


def one_scale_writeback(all_grads: list[torch.Tensor], max_norm: float,
                        total_norm: torch.Tensor, divisor: Any) -> None:
    """Scale gradients once with the normalized clip coefficient."""
    compact = list(spans(all_grads))
    coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.) / divisor
    factors: dict[tuple, torch.Tensor] = {}
    for grad in compact:
        key = (grad.device, grad.dtype)
        if key not in factors:
            factors[key] = coef.to(device=key[0], dtype=key[1])
        grad.mul_(factors[key])
    stat("one_scale", "calls", len(compact))
    stat("one_scale", "leaves", len(all_grads))
    stat("one_scale", "updates")


def one_scale_probe() -> dict[str, Any]:
    """Check the one-writeback formula against the two-step reference."""
    x = (torch.arange(128).float() * 0.125).sin()
    for dtype in (torch.bfloat16, torch.float32):
        for amplitude in (1., 7.):
            data = (x * amplitude).to(dtype)
            ref = data.clone()
            a, b, _, c, d = data.split([32, 16, 32, 24, 24])
            grads = [c, a, d, b, b[:0]]
            den = torch.tensor(17.)
            raw = torch.cat(grads).float().norm()
            coef = torch.clamp(1. / (raw / den + 1e-6), max=1.) / den
            mult = coef.to(dtype)
            ref[:48].mul_(mult)
            ref[80:].mul_(mult)
            compact = list(spans(grads))
            coef2 = torch.clamp(1. / (raw / den + 1e-6), max=1.) / den
            for grad in compact:
                grad.mul_(coef2.to(dtype=grad.dtype))
            torch.testing.assert_close(data, ref, atol=0, rtol=0)
            if dtype == torch.float32:
                original = x * amplitude / den
                g = torch.cat([original[:48], original[80:]])
                old = g * (1. / (g.norm() + 1e-6)).clamp(max=1.)
                torch.testing.assert_close(torch.cat([data[:48], data[80:]]), old)
    return {"passed": True, "clipped_and_unclipped": True, "gap": True, "empty": True}


# ---------------------------------------------------------------------------
# Dense update (contiguous spans for normalization and AdamW)
# ---------------------------------------------------------------------------

def span(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Return one flat view only when every tensor is adjacent and dense."""
    first = tensors[0]
    start = first.storage_offset()
    offset = start
    storage = first.untyped_storage()
    for tensor in tensors:
        if (tensor.untyped_storage() is not storage or tensor.storage_offset() != offset
                or tensor.dtype != first.dtype or not tensor.is_contiguous()):
            raise RuntimeError("Nonadjacent optimizer span")
        offset += tensor.numel()
    return first.as_strided((offset - start,), (1,), start)


def dense_update_check() -> dict[str, Any]:
    """Check two AdamW updates with per-leaf and span representation."""
    import importlib  # pylint: disable=C0415

    adam = importlib.import_module("hyper_parallel.core.optimizer.adamw")
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    sizes = (32, 128, 512, 8192)
    x = torch.arange(sum(sizes), device=device).float().cos().bfloat16()
    for wd in (0., 0.01):
        results = []
        for chunks in (sizes, (sum(sizes),)):
            params = list(x.clone().split(chunks))
            first = list(x.new_zeros(x.shape).split(chunks))
            second = list(x.new_zeros(x.shape).split(chunks))
            for step in (1, 2):
                grad = list((x.float() + step).bfloat16().split(chunks))
                for g in grad:
                    g.div_(1234 + step)
                adam.adamw(params, grad, first, second, [], step, amsgrad=False, lr=1e-5,
                           beta1=0.9, beta2=0.95, weight_decay=wd, eps=1e-8, maximize=False)
            results.append([span(t) for t in (params, grad, first, second)])
        for before, after in zip(*results, strict=True):
            torch.testing.assert_close(after, before, atol=0, rtol=0)
    return {"passed": True, "steps": 2, "decay": [0., 0.01],
            "checked": ["weight", "grad", "m", "v"]}


def setup_dense_update(trainer: Any) -> None:
    """Co-locate per-bucket leaves with identical optimizer settings."""
    from itertools import groupby  # pylint: disable=C0415
    from hyper_parallel.core.fully_shard.param_group import HSDPParamGroup  # pylint: disable=C0415
    from hyper_parallel.models.external_state import get_model_external_state  # pylint: disable=C0415

    base = getattr(trainer, "base", trainer)
    if get_model_external_state(base.model) is not None or base.graph_pipeline_enabled:
        raise RuntimeError("dense_update requires trainer-owned eager gradients")
    params = list(base.model.parameters())
    optimizer = base.optimizer
    param_groups = optimizer.param_groups
    owners = {id(p): i for i, group in enumerate(param_groups) for p in group["params"]}
    if len(owners) != len(params) or any(id(p) not in owners for p in params):
        raise RuntimeError("Optimizer does not own exact model parameters")
    packed: list[list[torch.Tensor]] = []
    for module in base.model.modules():
        state = getattr(getattr(module, "hsdp_scheduler", None), "hsdp_state", None)
        group = getattr(state, "param_group", None)
        if group is None or not isinstance(group, HSDPParamGroup):
            continue

        def key(param: Any) -> tuple[int, bool]:
            partial = (param.sharded_size != param.padded_sharded_param_size
                       or param._orig_size[0] % 8 != 0)  # pylint: disable=W0212
            return (owners[id(param.sharded_param)], partial)

        if group.all_gather_buckets or group.reduce_scatter_buckets:
            raise RuntimeError("dense_update requires unmaterialized buffers")
        if any(p.get_source_replicate_process_group() is not None or p.apply_grad_on_fp32_main_grad
               or p.offload_to_cpu or p.sharded_param.dtype != torch.bfloat16 for p in group.hsdp_params):
            continue
        group.enable_zero_copy = True
        group.hsdp_params = sorted(group.hsdp_params, key=key)
        for (_, partial), batch in groupby(group.hsdp_params, key=key):
            members = [p.sharded_param for p in batch]
            if not partial and len(members) > 1:
                packed.append(members)
    included = {id(p) for line in packed for p in line}
    unpacked = [p for p in params if id(p) not in included]
    if not packed:
        raise RuntimeError("No dense spans")
    plan = SimpleNamespace(packed=packed, included=included, unpacked=unpacked, plans={})
    base._vl40_dense_plan = plan  # pylint: disable=W0212
    stat("dense_update", "spans", len(packed))
    stat("dense_update", "leaves", len(included))
    stat("dense_update", "unpacked", len(unpacked))
    leaves = getattr(optimizer, "chained_optimizers", [optimizer])
    attached = 0
    for leaf in leaves:
        if type(leaf).__name__ == "AdamW" and hasattr(leaf, "step"):
            leaf.vl40_dense_plan = plan
            attached += 1
    if not attached:
        raise RuntimeError("No AdamW leaf optimizer accepted the dense update plan")
    record_check("dense_update", dense_update_check())


def dense_normalize(plan: Any, denominator: Any) -> bool:
    """Divide packed spans and unpacked leaves by the supervision divisor."""
    grads = []
    for line in plan.packed:
        line_grads = []
        for param in line:
            grad = param.grad
            if grad is None:
                stat("dense_update", "fallback")
                return False
            line_grads.append(local(grad))
        grads.append(line_grads)
    for line_grads in grads:
        span(line_grads).div_(denominator)
    for param in plan.unpacked:
        grad = param.grad
        if grad is not None:
            local(grad).div_(denominator)
    stat("dense_update", "normalize")
    return True


def dense_adamw_step(plan: Any, adamw_fn: Any, weights: list[Any], grads: list[Any],
                     first: list[Any], second: list[Any], maximum: bool, step: int,
                     kwargs: dict[str, Any]) -> None:
    """Run native fused AdamW over packed spans while preserving leaf state."""
    if maximum or kwargs.get("amsgrad"):
        raise RuntimeError("Expected AdamW")
    key = tuple(map(id, weights))
    if key not in plan.plans:
        indices = {ident: i for i, ident in enumerate(key)}
        compact = []
        for line in plan.packed:
            if id(line[0]) not in indices:
                continue
            ids = [indices[id(p)] for p in line]
            weight_span = span([local(weights[i]) for i in ids])
            moments = []
            for buffers in (first, second):
                views = [local(buffers[i]) for i in ids]
                flat = torch.cat([view.view(-1) for view in views])
                for view, block in zip(views, torch.split(flat, [view.numel() for view in views])):
                    view.set_(block.view_as(view))
                moments.append(flat)
            compact.append((ids, weight_span, *moments))
        singles = [i for i, p in enumerate(weights) if id(p) not in plan.included]
        if len(singles) + sum(len(item[0]) for item in compact) != len(weights):
            raise RuntimeError("Incomplete AdamW plan")
        plan.plans[key] = compact, singles
    compact, singles = plan.plans[key]
    ws, gs, ms, vs = [[local(seq[i]) for i in singles] for seq in (weights, grads, first, second)]
    for ids, weight_span, m, v in compact:
        grad_span = span([local(grads[i]) for i in ids])
        if weight_span.numel() != grad_span.numel():
            raise RuntimeError("Gradient span mismatch")
        ws.append(weight_span)
        gs.append(grad_span)
        ms.append(m)
        vs.append(v)
    adamw_fn(ws, gs, ms, vs, [], step, **kwargs)
    stat("dense_update", "calls", len(compact))
    stat("dense_update", "buckets", len(ws))
    stat("dense_update", "fallback", len(singles))


# ---------------------------------------------------------------------------
# Active-row input embedding
# ---------------------------------------------------------------------------

@torch.no_grad()
def active_rows_layout(ids: torch.Tensor, stride: int, group: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Build identical padded owner row sets with no repeated scatter destinations."""
    if ids.numel() > 4096 or group.size() != 8:
        raise ValueError("Unexpected batch or shard count")
    padded = functional.pad(ids.reshape(-1).int(), (0, 4096 - ids.numel()))
    all_ids = padded.new_empty(8 * 4096)
    dist.all_gather_into_tensor(all_ids, padded, group=group)
    used = sorted(set(all_ids.tolist()))
    if used[0] < 0 or used[-1] >= 8 * stride:
        raise ValueError("Invalid embedding index")
    blocks = [[] for _ in range(8)]
    for index in used:
        blocks[index // stride].append(index % stride)
    width = max(map(len, blocks))
    for block in blocks:
        free = sorted(set(range(width)) - set(block))
        block.extend(free[:width - len(block)])
    local_rows = torch.tensor(blocks, device=ids.device, dtype=torch.int64)
    absolute = local_rows + torch.arange(8, device=ids.device, dtype=torch.int64)[:, None] * stride
    return local_rows[group.rank()], absolute.flatten()


@torch.no_grad()
def active_rows_materialize(shard: torch.Tensor, output: torch.Tensor,
                            layout_ids: tuple[torch.Tensor, torch.Tensor], group: Any) -> None:
    """Gather rows requested anywhere in the batch using the original ownership."""
    local_rows, absolute = layout_ids
    send = shard.index_select(0, local_rows)
    received = send.new_empty((absolute.numel(), shard.shape[1]))
    dist.all_gather_into_tensor(received, send, group=group)
    with torch.autograd._unsafe_preserve_version_counter(output):
        output.index_copy_(0, absolute, received)


class ActiveRowsReduce:
    """Reduce the identical row set in FP32, then restore the full zero-filled shard."""

    def __init__(self, gradient: torch.Tensor, layout_ids: tuple[torch.Tensor, torch.Tensor],
                 scale: Any, op: Any, group: Any) -> None:
        """Launch the asynchronous reduce-scatter of selected rows."""
        self.local_rows, indices = layout_ids
        self.send = gradient.index_select(0, indices).float()
        if scale is not None:
            self.send.mul_(scale)
        self.reduced = self.send.new_empty((self.local_rows.numel(), gradient.size(1)))
        self.output = self.send.new_zeros((gradient.size(0) // 8, gradient.size(1)))
        self.work = dist.reduce_scatter_tensor(
            self.reduced, self.send, op=op, group=group, async_op=True,
        )

    def wait(self) -> None:
        """Finish the copy before HP exposes the gradient to clipping and AdamW."""
        self.work.wait()
        self.output.index_copy_(0, self.local_rows, self.reduced)


def active_rows_probe(group: Any) -> dict[str, Any]:
    """Compare exact lookup and full local gradient with duplicated requests and padding."""
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    rank = group.rank()
    shard = (torch.arange(128 * 256, device=device).view(128, 256).float() * 0.033 + rank).sin().bfloat16()
    ids = torch.tensor([0, 13, 13, 7 + 128 * rank, 255, 771, 0, 13, 1023], device=device)
    index = active_rows_layout(ids, 128, group)
    full = shard.new_empty((1024, 256))
    dist.all_gather_into_tensor(full, shard, group=group)
    selected = torch.zeros_like(full)
    active_rows_materialize(shard, selected, index, group)
    before, after = [functional.embedding(ids, w.requires_grad_(), padding_idx=0) for w in (full, selected)]
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    dy = shard[:ids.numel()]
    grad_a = torch.autograd.grad(before, full, dy)[0]
    grad_b = torch.autograd.grad(after, selected, dy)[0]
    out = torch.empty_like(shard, dtype=torch.float32)
    dist.reduce_scatter_tensor(out, grad_a.float().mul_(0.125), group=group)
    compact = ActiveRowsReduce(grad_b, index, 0.125, dist.ReduceOp.SUM, group)
    compact.wait()
    torch.testing.assert_close(compact.output, out, rtol=1e-5, atol=1e-6)
    return {"passed": True, "rows": index[1].numel(), "repeated_ids": True, "padding": True}


def setup_active_rows(trainer: Any) -> None:
    """Enable row-selective communication for an isolated untied input embedding."""
    base = getattr(trainer, "base", trainer)
    model = base.model
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    module = getattr(language_model, "embed_tokens", None)
    if not isinstance(module, torch.nn.Embedding):
        candidates = [
            sub for sub in model.modules()
            if isinstance(sub, torch.nn.Embedding)
            and getattr(getattr(sub, "hsdp_scheduler", None), "hsdp_state", None) is not None
        ]
        if len(candidates) != 1:
            raise ValueError("Requires an isolated untied input embedding")
        module = candidates[0]
    state = module.hsdp_scheduler.hsdp_state
    lm_head = getattr(model, "lm_head", None)
    if (not isinstance(module, torch.nn.Embedding) or len(state.hsdp_params) != 1
            or (lm_head is not None and module.weight is lm_head.weight)
            or getattr(model.config, "tie_word_embeddings", False)
            or module.max_norm is not None or module.sparse or module.scale_grad_by_freq):
        raise ValueError("Requires an isolated untied input embedding")
    target = state.hsdp_params[0]
    group = target.mesh_info.shard_process_group
    if (target.uses_fsdp_extension or tuple(target.sharded_size) != (31040, 2048)
            or target.hsdp_placement.dim or target.offload_to_cpu or target.shard_world_size != 8
            or target.sharded_param.dtype != torch.bfloat16 or target.replicate_world_size != 1):
        raise ValueError("Unexpected embedding shard")
    record_check("active_rows", active_rows_probe(group))
    target._vl40_active_rows = True  # pylint: disable=W0212

    def populate(layer: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        if layer.weight is not target.unsharded_param:
            raise RuntimeError("Expected a single lookup per update on the materialized leaf")
        target.populate_active_rows(inputs[0])

    module.register_forward_pre_hook(populate)
    stat("active_rows", "attached")


def slots_probe(module: Any) -> dict[str, Any]:
    """Exercise balanced and single-owner 8-way routes on both slot transports."""
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    rank = dist.get_rank()
    size = 128 * (1 + rank % 2)
    values = torch.arange(size * 2048, device=device).view(size, 2048)
    values = ((values % 317).float() / 317 + rank).bfloat16().requires_grad_()
    ep = module.ep_context
    samples = []
    for divisor in (256, 32):
        ids = (torch.arange(size * 8, device=device).view(size, 8) * 17 + rank) % divisor
        weights = torch.full(ids.shape, 0.125, device=device, dtype=torch.bfloat16, requires_grad=True)
        runs = []
        for dispatch_fn, combine_fn in (
            (ep._dispatch_standard, ep._combine_standard),  # pylint: disable=W0212
            (ep._dispatch_vl40, ep._combine_vl40),  # pylint: disable=W0212
        ):
            x, ordered, hist, w, slots = module.permute(values, ids, weights)
            if getattr(dispatch_fn, "__func__", None) is type(ep)._dispatch_vl40:  # pylint: disable=W0212
                h, counts, _, send, recv, inverse = dispatch_fn(x, ordered)
            else:
                h, counts, _, send, recv, inverse = dispatch_fn(x, ordered, w)
            result = combine_fn(h * 0.25, send, recv, inverse)
            final = module.unpermute(result, slots, weights, values.shape)
            gradients = torch.autograd.grad(final.sum(), (values, weights))
            runs.append((ordered.long(), hist.long(), slots.long(), h, counts.long(), inverse.long(),
                         final, *gradients))
        for reference, output in zip(*runs, strict=True):
            torch.testing.assert_close(output, reference, rtol=0, atol=0)
        samples.append([divisor, h.size(0)])
    return {"passed": True, "cases": samples, "gradients": ["input", "probabilities"]}


def local_scale_probe() -> dict[str, Any]:
    """Compare direct BF16 scaling by 1/8 with the FP32 reference for finite normals."""
    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
    positive = torch.arange(0x7f80, dtype=torch.int32).short().view(torch.bfloat16)
    values = torch.cat((positive, -positive)).to(device)
    actual = values.mul(0.125)
    expected = values.float().mul_(0.125).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    return {"passed": True, "values": values.numel(), "scale": 0.125}
