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
"""Unit tests for the opt-in VL40 optimization switches."""
import unittest
from types import SimpleNamespace

import torch

from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.core import vl40
from hyper_parallel.core.fully_shard.hsdp_param import ParameterHookMigrator
from hyper_parallel.models.qwen3_5_moe.vl40_replacements import (
    PreservedGatedGroupedQueryAttention,
    _pack_gated_qkv,
    vl40_module_requests,
)
from hyper_parallel.trainer.config.vl40 import Vl40OptConfig
from hyper_parallel.core.utils import clip_grad_norm_
from hyper_parallel.trainer.base import BaseTrainer


class Vl40ConfigTest(unittest.TestCase):
    """Configuration defaults and validation."""

    def test_defaults_off(self):
        config = Vl40OptConfig()
        self.assertFalse(config.enabled())
        self.assertTrue(all(not value for value in config.as_dict().values()))

    def test_clip_and_one_scale_are_exclusive(self):
        with self.assertRaises(ValueError):
            Vl40OptConfig(clip=True, one_scale=True)

    def test_flag_type_checked(self):
        with self.assertRaises(TypeError):
            Vl40OptConfig(buckets=1)

    def test_layer_buckets_requires_buckets(self):
        with self.assertRaises(ValueError):
            Vl40OptConfig(layer_buckets=True)
        config = Vl40OptConfig(buckets=True, layer_buckets=True)
        self.assertTrue(config.layer_buckets)


class Vl40SpansTest(unittest.TestCase):
    """Adjacency, gaps, empty shards and mixed dtypes."""

    def test_merges_adjacent_ranges(self):
        x = torch.arange(128).bfloat16()
        a, b, _, c, d = x.split([32, 16, 32, 24, 24])
        compact = list(vl40.spans([c, a, d, b, b[:0]]))
        self.assertEqual(sum(t.numel() == 0 for t in compact), 1)
        merged = [t for t in compact if t.numel()]
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].numel(), 48)
        self.assertEqual(merged[1].numel(), 48)
        self.assertTrue(torch.equal(merged[0], x[:48]))
        self.assertTrue(torch.equal(merged[1], x[80:]))

    def test_non_contiguous_and_gap_fall_back(self):
        x = torch.arange(64, dtype=torch.float32)
        left = x[:16]
        right = x[32:48]
        transposed = x[:16].view(4, 4).t()
        compact = list(vl40.spans([left, right, transposed]))
        self.assertEqual(len(compact), 3)
        self.assertIs(compact[0], transposed)
        self.assertTrue(torch.equal(compact[1], left))
        self.assertTrue(torch.equal(compact[2], right))


class Vl40ProbeTest(unittest.TestCase):
    """Pure arithmetic and hook-migration probes."""

    def test_clip_probe(self):
        self.assertTrue(vl40.clip_probe()["passed"])

    def test_one_scale_probe(self):
        self.assertTrue(vl40.one_scale_probe()["passed"])

    def test_local_scale_probe(self):
        self.assertTrue(vl40.local_scale_probe()["passed"])

    def test_fast_hooks_fallback_migrates_once(self):
        migrator = ParameterHookMigrator()
        param = torch.ones(2, requires_grad=True)
        seen = []
        handle = param.register_hook(lambda grad: seen.append(True) or grad)
        migrator._save_backward_hooks(param)  # pylint: disable=W0212
        migrator._save_backward_hooks(param)  # pylint: disable=W0212
        self.assertEqual(len(migrator._orig_param_hooks), 1)
        target = torch.ones(1, requires_grad=True)
        migrator._migrate_backward_hooks(target)  # pylint: disable=W0212
        target.sum().backward()
        handle.remove()
        self.assertEqual(seen, [True])

    def test_dense_update_check(self):
        self.assertTrue(vl40.dense_update_check()["passed"])

    def test_one_scale_max_grad_norm_zero_two_steps(self):
        model = torch.nn.Linear(1, 1, bias=False)
        state = vl40.Vl40GradState(one_scale=True)
        fake = SimpleNamespace(
            config=SimpleNamespace(training=SimpleNamespace(max_grad_norm=0.0),
                                   vl40_opt=Vl40OptConfig(one_scale=True)),
            _vl40_clip_state=state, loss_names=("foundation_loss",),
            graph_pipeline_enabled=False, model=model,
        )
        for _ in range(2):
            model.weight.grad = torch.full_like(model.weight, 12.0)
            loss_dict = {"foundation_loss": 12.0}
            loss = BaseTrainer.loss_normalize(fake, 12.0, loss_dict, denominator=4.0)
            self.assertAlmostEqual(loss, 3.0)
            self.assertAlmostEqual(loss_dict["foundation_loss"], 3.0)
            torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 3.0))
            self.assertIsNone(state.pending_divisor)

    def test_one_scale_clip_enabled_consumes_divisor(self):
        model = torch.nn.Linear(1, 1, bias=False)
        state = vl40.Vl40GradState(one_scale=True)
        fake = SimpleNamespace(
            config=SimpleNamespace(training=SimpleNamespace(max_grad_norm=1.0),
                                   vl40_opt=Vl40OptConfig(one_scale=True)),
            _vl40_clip_state=state, loss_names=("foundation_loss",),
            graph_pipeline_enabled=False, model=model,
        )
        model.weight.grad = torch.full_like(model.weight, 12.0)
        loss_dict = {"foundation_loss": 12.0}
        loss = BaseTrainer.loss_normalize(fake, 12.0, loss_dict, denominator=4.0)
        self.assertAlmostEqual(loss, 3.0)
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 12.0))
        self.assertAlmostEqual(float(state.pending_divisor), 4.0)
        norm = clip_grad_norm_(model, 1.0, vl40_state=state)
        self.assertIsNone(state.pending_divisor)
        self.assertAlmostEqual(float(norm), 3.0, places=5)
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 1.0))

    def test_dense_normalize_spans_and_fallback(self):
        data = torch.arange(8, dtype=torch.bfloat16)
        p1 = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        p2 = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        p1.grad = data[:4]
        p2.grad = data[4:]
        plan = SimpleNamespace(packed=[[p1, p2]], included={id(p1), id(p2)}, unpacked=[])
        expected = (data / 2).clone()
        self.assertTrue(vl40.dense_normalize(plan, 2.0))
        torch.testing.assert_close(p1.grad, expected[:4])
        torch.testing.assert_close(p2.grad, expected[4:])
        p2.grad = None
        self.assertFalse(vl40.dense_normalize(plan, 2.0))

    def test_replacement_requests_select_expected_targets(self):
        options = Vl40OptConfig(insight_gqa=True, offset_norm=True)
        requests = vl40_module_requests(options)
        self.assertEqual(len(requests), 2)
        self.assertIn("model.language_model.layers.*.self_attn", requests[0].match)
        self.assertNotIn("model.language_model.layers.*.self_attn.q_norm", requests[1].match)
        self.assertEqual(len(vl40_module_requests(Vl40OptConfig(offset_norm=True))[0].match), 5)


class Vl40ReplacementTest(unittest.TestCase):
    """Parameter-preserving GQA and offset RMSNorm semantics."""

    def test_pack_gated_qkv_matches_reference_order(self):
        q = torch.randn(8192, 16)
        k = torch.randn(512, 16)
        v = torch.randn(512, 16)
        packed = _pack_gated_qkv(q, k, v, 2, 8, 256, 256)
        self.assertEqual(tuple(packed.shape), (9216, 16))
        q_gate = q.reshape(2, 8, 2, 256, 16)
        expected = torch.cat(
            (q_gate[:, :, 0].reshape(2, 2048, 16), k.reshape(2, 256, 16),
             v.reshape(2, 256, 16), q_gate[:, :, 1].reshape(2, 2048, 16)), dim=1,
        ).flatten(0, 1)
        torch.testing.assert_close(packed, expected, atol=0, rtol=0)

    def test_gated_gqa_forward_matches_hf(self):
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention
        config = SimpleNamespace(
            hidden_size=64, num_attention_heads=16, num_key_value_heads=2,
            head_dim=256, attention_bias=False, attention_dropout=0.0,
            rms_norm_eps=1e-6, _attn_implementation="sdpa", rope_interleaved=False,
        )
        torch.manual_seed(0)
        reference = Qwen3_5MoeAttention(config, 0).float()
        source = Qwen3_5MoeAttention(config, 0).float()
        source.load_state_dict(reference.state_dict())
        live = PreservedGatedGroupedQueryAttention(module=source).float()
        live.train()
        hidden = torch.randn(1, 4, 64, requires_grad=True)
        cos = torch.ones(1, 4, 64)
        sin = torch.zeros(1, 4, 64)
        mask = torch.triu(torch.full((1, 1, 4, 4), float("-inf")), diagonal=1)
        out_live, _ = live(hidden, (cos, sin), mask)
        out_ref, _ = reference(hidden, (cos, sin), mask)
        torch.testing.assert_close(out_live, out_ref, atol=1e-5, rtol=1e-5)

    def test_offset_norm_matches_hf(self):
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm
        torch.manual_seed(1)
        ref = Qwen3_5MoeRMSNorm(64, eps=1e-6)
        torch.nn.init.normal_(ref.weight, std=0.02)
        live = OffsetRMSNormModule(module=ref)
        x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
        torch.testing.assert_close(ref(x), live(x), atol=0, rtol=0)
        self.assertIs(live.weight, ref.weight)


if __name__ == "__main__":
    unittest.main()
