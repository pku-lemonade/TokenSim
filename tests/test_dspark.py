"""DSpark draft work, persistent tensors and grouped KV follow the measured image."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from TokenSim.block.hybrid.dspark_memory import persistent_allocations
from TokenSim.block.hybrid.kv_layout import hybrid_kv_layout
from TokenSim.block.hybrid.manager import HybridKVBlockManager
from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.dspark import DSparkConfig
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.weight_memory import packed_weight_memory
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency.operator_table import OperatorTableLatencyBackend
from TokenSim.workload.request import Request
from tests.support.kv import layout as _test_layout

ROOT = Path(__file__).resolve().parents[1]


def model():
    return ModelSpec.from_mapping(
        yaml.safe_load(
            (ROOT / "data/models/deepseek-v4-pro-0813-dspark.yaml").read_text()
        )
    )


class DSparkTest(unittest.TestCase):
    def test_three_layer_draft_has_shared_vocab_tensors_and_replicated_markov_heads(
        self,
    ):
        value = model()
        tensors = {t["name"]: t for t in packed_weight_memory(value)["tensors"]}
        self.assertEqual(
            tensors["dspark.main_proj"]["shape"],
            [value.hidden_size, 3 * value.hidden_size],
        )
        self.assertEqual(tensors["dspark.markov_w1"]["shape"], [value.vocab_size, 512])
        self.assertEqual(tensors["dspark.markov_w2"]["shape"], [value.vocab_size, 512])
        self.assertEqual(tensors["dspark.confidence.weight"]["dtype"], "fp32")
        self.assertNotIn("dspark.confidence.bias", tensors)
        self.assertFalse(
            any(
                name.endswith(".e_proj") or name.endswith(".h_proj") for name in tensors
            )
        )
        self.assertEqual(sum(name == "embedding" for name in tensors), 1)
        self.assertEqual(sum(name == "lm_head" for name in tensors), 1)
        layout = hybrid_kv_layout(value, speculative_tokens=5)
        draft_pages = [
            layer for group in layout.groups for layer in group.layers if layer.draft
        ]
        self.assertEqual(len(draft_pages), 3)
        self.assertTrue(
            all(layer.window_tokens == value.sliding_window for layer in draft_pages)
        )
        without = packed_weight_memory(value, include_mtp=False)
        self.assertFalse(
            any(t["name"].startswith(("dspark.", "mtp.")) for t in without["tensors"])
        )

    def test_one_block_forward_runs_three_layers_and_five_markov_steps(self):
        value = model()
        hardware = HardwareContext.load(ROOT / "data")
        backend = OperatorTableLatencyBackend(
            device=hardware.device("gb200"),
            model=value,
            fallback="analytical_only",
            expected_decode_query_len=6,
            max_num_seqs=8,
        )
        request = Request(1, 64, 64, 256)
        request.generation_idx = 1
        request.num_computed_tokens = 64
        request.scheduled_tokens = 3
        request.scheduled_query_tokens = 6
        draft = backend.native_mtp
        with patch.object(draft, "_moe", wraps=draft._moe) as moe:
            costs = draft.estimate([request])
        self.assertEqual(moe.call_count, 3)
        self.assertEqual(draft.counts["block_forwards"], 1)
        self.assertEqual(draft.counts["markov_steps"], 5)
        self.assertEqual(draft.counts["context_kv_layer_rows"], 18)
        self.assertEqual(draft.counts["backbone_layer_rows"], 30)
        self.assertEqual(draft.counts["query_rows"], 10)
        self.assertTrue(all(cost >= 0 for cost in costs.values()))
        with patch(
            "TokenSim.latency.dspark.roofline_latency_us", return_value=1
        ) as estimator:
            draft._attention([request])
        self.assertEqual(estimator.call_args.args[1], 5 * (67 + 5) * value.head_dim)

    def test_probabilistic_cache_survives_synthetic_rejection_and_geometry_validates(
        self,
    ):
        value = model()
        buffers = persistent_allocations(value, 8192, 8, 5)
        self.assertEqual(buffers["dspark_draft_logits"], 8 * 5 * value.vocab_size * 2)
        self.assertEqual(persistent_allocations(value, 8192, 8, 0), {})
        greedy = replace(
            value,
            dspark=replace(
                value.dspark, draft_sample_method="greedy", confidence_head=False
            ),
        )
        greedy_buffers = persistent_allocations(greedy, 8192, 8, 5)
        self.assertEqual(greedy_buffers["dspark_draft_logits"], 0)
        self.assertEqual(greedy_buffers["dspark_confidence_probabilities"], 0)
        with self.assertRaises(ConfigurationError):
            replace(value, dspark=DSparkConfig(num_layers=2))
        with self.assertRaises(ConfigurationError):
            DSparkConfig(target_layer_ids=(1, 1))
        legacy = ModelSpec.from_mapping(
            yaml.safe_load((ROOT / "data/models/deepseek-v4-pro.yaml").read_text())
        )
        self.assertNotIn("dspark", legacy.to_dict())

    def test_greedy_draft_prices_argmax_without_probabilistic_sampling(self):
        value = model()
        greedy = replace(
            value, dspark=replace(value.dspark, draft_sample_method="greedy")
        )
        hardware = HardwareContext.load(ROOT / "data")
        backend = OperatorTableLatencyBackend(
            device=hardware.device("gb200"),
            model=greedy,
            fallback="analytical_only",
            expected_decode_query_len=6,
            max_num_seqs=8,
        )
        request = Request(1, 64, 64, 256)
        request.generation_idx = 1
        request.num_computed_tokens = 64
        request.scheduled_tokens = 3
        request.scheduled_query_tokens = 6
        with patch.object(
            backend, "elementwise", wraps=backend.elementwise
        ) as elementwise:
            backend.native_mtp.estimate([request])
        argmax_calls = [
            call.args for call in elementwise.call_args_list if call.args[0] == "argmax"
        ]
        self.assertEqual(argmax_calls, [("argmax", 2, value.vocab_size)] * 5)
        self.assertNotIn("dspark_markov_sampling", backend.stats.table_match_counts)
        self.assertIn("greedy selection", backend.native_mtp.describe()["sampling"])

    def test_storage_budgets_yield_integral_capacity_conserving_slots(self):
        value = model()
        hardware = HardwareContext.load(ROOT / "data")
        candidate = SimpleNamespace(
            dspark=SimpleNamespace(
                target_layer_ids=(0,),
                draft_sample_method="probabilistic",
                confidence_head=True,
            ),
            hidden_size=2,
            vocab_size=3,
            operator_dtype=lambda _: "int4",
        )
        self.assertEqual(
            persistent_allocations(candidate, 1, 1, 1)["dspark_draft_logits"], 2
        )
        for ratio, reason in (
            (1, "at least one full compressed layer"),
            (3, "must be divisible"),
        ):
            bad = replace(
                value,
                components=replace(
                    value.components,
                    compress_ratios=(ratio,) * value.num_layers
                    + (1,) * value.dspark.num_layers,
                ),
            )
            with self.assertRaisesRegex(ConfigurationError, reason):
                hybrid_kv_layout(bad, block_size=256)
        parallel = ParallelConfig(
            data_parallel_size=8,
            data_parallel_size_local=4,
            enable_expert_parallel=True,
            expert_parallel_scope="global",
            expert_parallel_size=8,
        )
        cache = CacheConfig(
            256,
            hardware.device("gb200"),
            value,
            parallel_config=parallel,
            usable_memory_fraction=0.9,
            max_num_batched_tokens=8240,
            max_num_seqs=8,
            speculative_tokens=5,
            attention_backend="module",
            moe_execution={"backend": "deep_gemm_amxf4_mega_moe"},
        )
        available = cache.memory_budget["available_kv_bytes"]
        slots, stride = cache.num_gpu_blocks, cache.physical_slot_bytes
        self.assertIs(type(slots), int)
        self.assertLessEqual(slots * stride, available)
        self.assertGreater((slots + 1) * stride, available)
        for bad_slots in (3.0, 3.5, True):
            with self.assertRaises(ConfigurationError):
                HybridKVBlockManager(_test_layout(), bad_slots, "fixture")


if __name__ == "__main__":
    unittest.main()
