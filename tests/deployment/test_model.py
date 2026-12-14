"""Logical weights and activation shapes across the catalog."""

from pathlib import Path
from unittest import TestCase

from TokenSim.config.model_catalog import ModelCatalog
from TokenSim.config.weight_memory import packed_weight_memory
from TokenSim.model import Model, operations

ROOT = Path(__file__).resolve().parents[2]


class ModelTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = ModelCatalog.load(ROOT / "data/models")

    def test_file_and_alias_resolve_to_the_same_spec(self):
        spec = Model.load(ROOT / "data/models/llama-3-8b.yaml")
        self.assertEqual(Model.load("Llama-3.1-8B", data_root=ROOT / "data"), spec)
        layers = operations(spec)
        self.assertIs(layers[1], layers[2])
        self.assertEqual(layers[0][0].name, "embedding")
        self.assertEqual(layers[-1][-1].name, "lm_head")
        layer = {op.name: op for op in layers[1]}
        self.assertEqual(layer["activation"].inputs, ("gate_proj", "up_proj"))
        self.assertEqual(layer["attention_kernel"].kv.heads, 8)
        self.assertEqual(layer["o_proj"].width, 4096)

    def test_dependency_order_and_parameter_inventory(self):
        for model in self.catalog:
            with self.subTest(model=model.model_id):
                layers = operations(model)
                self.assertEqual(len(layers), model.num_layers)
                count = 0
                for layer in layers:
                    known = {"input"}
                    for op in layer:
                        self.assertTrue(set(op.inputs) <= known)
                        self.assertNotIn(op.name, known)
                        known.add(op.name)
                        if op.name != "lm_head" or not model.tie_word_embeddings:
                            count += op.weight_elements
                expected = (
                    packed_weight_memory(model, include_mtp=False)["parameter_elements"]
                    if model.components
                    else model.total_params()
                )
                self.assertEqual(count, expected)

    def test_attention_and_moe_variants(self):
        mla = self.catalog.get("deepseek-v3")
        layer = {op.name: op for op in operations(mla)[4]}
        self.assertEqual(layer["attention_kernel"].kv.latent_width, 576)
        self.assertEqual(layer["attention_kernel"].width, 128 * 128)
        self.assertEqual(
            layer["combine"].inputs, ("router", "routed_experts", "shared_experts")
        )
        compressed = operations(self.catalog.get("deepseek-v4-pro"))
        kinds = {op.kv.kind for row in compressed for op in row if op.kv}
        self.assertEqual(kinds, {"csa", "hca"})
        self.assertEqual(
            {op.fusion for op in compressed[0] if op.group == "attention"},
            {"attention"},
        )
        self.assertTrue(
            any("indexer" in w.name for op in compressed[2] for w in op.weights)
        )

    def test_projection_slices_on_tied_and_distinct_kv_heads(self):
        from dataclasses import replace

        model = self.catalog.get("gemma-4-31b-text")
        disabled = replace(
            model, block_layout=replace(model.block_layout, value_norm=False)
        )
        for i, (active, off) in enumerate(zip(operations(model), operations(disabled))):
            projection = next(op for op in active if op.name == "qkv_proj")
            other = next(op for op in off if op.name == "qkv_proj")
            self.assertNotEqual(projection, other)
            geometry = model.attention_geometry(i)
            q = model.num_attention_heads * geometry.head_dim
            kv = geometry.num_key_value_heads * geometry.head_dim
            value_start = q if geometry.k_eq_v else q + kv
            self.assertEqual(
                projection.preprocessing,
                (
                    ("q_norm", 0, q),
                    ("k_norm", q, q + kv),
                    ("value_norm", value_start, value_start + kv),
                    ("rope", 0, q + kv),
                ),
            )
            self.assertNotIn("value_norm", [s[0] for s in other.preprocessing])
