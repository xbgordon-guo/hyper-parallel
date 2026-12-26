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
"""Opt-in VL40 training optimizations ported from the historical experiments.

Every switch defaults to ``False`` so ordinary training paths are unchanged.
The flags select native implementations in the target repository; no external
plugin or monkey patch is required.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Vl40OptConfig:
    """Feature switches for the Qwen3.5 MoE VL40 optimization stack."""

    buckets: bool = False
    slots: bool = False
    local_scale: bool = False
    fast_hooks: bool = False
    flat_gather: bool = False
    dense_update: bool = False
    active_rows: bool = False
    clip: bool = False
    one_scale: bool = False
    insight_gqa: bool = False
    offset_norm: bool = False
    layer_buckets: bool = False
    host_fastpath: bool = False

    def __post_init__(self) -> None:
        """Validate switch combinations at the configuration boundary."""
        for name in (
            "buckets", "slots", "local_scale", "fast_hooks", "flat_gather",
            "dense_update", "active_rows", "clip", "one_scale",
            "insight_gqa", "offset_norm", "layer_buckets", "host_fastpath",
        ):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise TypeError(f"vl40_opt.{name} must be a bool")
        if self.clip and self.one_scale:
            raise ValueError("vl40_opt.clip and vl40_opt.one_scale are mutually exclusive")
        if self.layer_buckets and not self.buckets:
            raise ValueError("vl40_opt.layer_buckets requires vl40_opt.buckets")

    def enabled(self) -> bool:
        """Return whether any VL40 optimization switch is active."""
        return any((
            self.buckets, self.slots, self.local_scale, self.fast_hooks,
            self.flat_gather, self.dense_update, self.active_rows, self.clip,
            self.one_scale, self.insight_gqa, self.offset_norm, self.layer_buckets,
            self.host_fastpath,
        ))

    def as_dict(self) -> dict[str, bool]:
        """Return a plain switch mapping for manifests and diagnostics."""
        return {
            "buckets": self.buckets,
            "slots": self.slots,
            "local_scale": self.local_scale,
            "fast_hooks": self.fast_hooks,
            "flat_gather": self.flat_gather,
            "dense_update": self.dense_update,
            "active_rows": self.active_rows,
            "clip": self.clip,
            "one_scale": self.one_scale,
            "insight_gqa": self.insight_gqa,
            "offset_norm": self.offset_norm,
            "layer_buckets": self.layer_buckets,
            "host_fastpath": self.host_fastpath,
        }
