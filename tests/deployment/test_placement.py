"""Resolve deployment rules before requests or simulator resources exist."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tests.protocol.support.config import _cluster
from tests.test_serving_domains import cluster
from TokenSim.config import paths
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.deployment import Deployment
from TokenSim.errors import ConfigurationError
from TokenSim.model import Model

ROOT = Path(__file__).resolve().parents[2]


def deployment(placement, **pools):
    return Deployment.from_mapping(
        {
            "hardware": {"device": "h100_sxm", "count": 8},
            "pools": pools or {"local": {"devices": [0]}, "remote": {"devices": [1]}},
            "placement": placement,
        }
    )


class PlacementTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dense = Model.load(ROOT / "data/models/llama-3-8b.yaml")
        cls.moe = Model.load(ROOT / "data/models/moe-toy.yaml")

    def test_target_install_uses_its_own_bundled_catalog(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict("os.environ", {"TOKENSIM_DATA_ROOT": ""}),
        ):
            root = Path(directory).resolve()
            target = root / "share/tokensim/data"
            (target / "topologies").mkdir(parents=True)
            (target / "topologies/links.yaml").touch()
            with patch.object(
                paths, "__file__", str(root / "TokenSim/config/paths.py")
            ):
                self.assertEqual(paths.default_data_root(), target)
                with patch.dict(
                    "os.environ", {"TOKENSIM_DATA_ROOT": str(root / "custom")}
                ):
                    self.assertEqual(paths.default_data_root(), root / "custom")

    def test_three_pools_and_projection_override(self):
        sample = Deployment.load(ROOT / "data/deployments/paf.yaml")
        plan = sample.resolve(self.dense)
        self.assertEqual(plan.lookup("prefill", 31, "up_proj").devices, (0, 1))
        self.assertEqual(plan.lookup("decode", 1, "o_proj").devices, (2, 3))
        proj = plan.lookup("decode", 31, "gate_proj")
        self.assertEqual(proj.devices, (4, 5, 6, 7))
        self.assertEqual(proj.rule.selector, "decode.ffn")
        self.assertIs(plan.decode[1], plan.decode[30])
        narrowed = deployment(
            {
                "default": "local",
                "rules": [
                    {
                        "phase": "decode",
                        "operation": "o_proj",
                        "layers": [30, 32],
                        "pool": "remote",
                    }
                ],
            }
        ).resolve(self.dense)
        self.assertEqual(narrowed.lookup("decode", 29, "o_proj").pool, "local")
        self.assertEqual(narrowed.lookup("decode", 30, "o_proj").pool, "remote")
        self.assertEqual(narrowed.lookup("prefill", 30, "o_proj").pool, "local")

    def test_prefill_ffn_only(self):
        plan = deployment({"default": "local", "prefill": {"ffn": "remote"}}).resolve(
            self.moe
        )
        self.assertEqual(plan.lookup("prefill", 0, "down_proj").pool, "remote")
        self.assertEqual(plan.lookup("prefill", 1, "router").pool, "remote")
        self.assertEqual(plan.lookup("decode", 1, "router").pool, "local")
        self.assertEqual(plan.lookup("prefill", 0, "ffn_norm").pool, "local")

    def test_incomparable_rules_need_explicit_intersection(self):
        rules = [
            {"operation": "ffn", "pool": "remote"},
            {"phase": "decode", "pool": "local"},
        ]
        for order in (rules, list(reversed(rules))):
            with self.assertRaisesRegex(
                ConfigurationError, "ambiguous placement for decode"
            ):
                deployment({"default": "local", "rules": order}).resolve(self.dense)
        explicit = {"phase": "decode", "operation": "ffn", "pool": "local"}
        plans = [
            deployment({"default": "local", "rules": arr}).resolve(self.dense)
            for arr in (rules + [explicit], [explicit] + rules)
        ]
        self.assertEqual(*plans)
        self.assertEqual(
            plans[0].lookup("decode", 1, "down_proj").rule.selector, "decode.ffn"
        )

    def test_explicit_pipeline_and_shared_device(self):
        plan = deployment(
            {"default": "local", "decode": {"ffn": "remote"}},
            local={"devices": [3, 1, 0, 2], "tp": 2, "pp": 2, "layer_counts": [12, 20]},
            remote={"devices": [1]},
        ).resolve(self.dense)
        self.assertEqual(plan.lookup("decode", 11, "o_proj").devices, (3, 1))
        self.assertEqual(plan.lookup("decode", 12, "o_proj").devices, (0, 2))
        self.assertEqual(plan.lookup("decode", 11, "up_proj").devices, (1,))
        self.assertEqual(plan.lookup("decode", 31, "lm_head").ranks, (2, 3))

    def test_ep_uses_existing_stage_ranks_for_subset(self):
        plan = deployment(
            {
                "default": "local",
                "rules": [{"phase": "decode", "experts": [1, 3], "pool": "remote"}],
            },
            local={"devices": [0]},
            remote={"devices": [1, 2, 3, 4], "pp": 2, "dp": 2, "ep": 2},
        ).resolve(self.moe)
        for layer, expected in ((1, (0, 1, 3, 0)), (2, (0, 2, 4, 0))):
            owners = [
                plan.lookup("decode", layer, "routed_experts", e).devices[0]
                for e in range(4)
            ]
            self.assertEqual(tuple(owners), expected)
            self.assertEqual(
                plan.lookup("prefill", layer, "routed_experts").experts, (0, 1, 2, 3)
            )
        with self.assertRaisesRegex(ConfigurationError, "select an expert"):
            plan.lookup("decode", 1, "routed_experts")

    def test_from_cluster_constructs_the_requested_deployment_type(self):
        class CustomDeployment(Deployment):
            pass

        config = cluster()
        definition = CustomDeployment.from_cluster(config)
        self.assertIsInstance(definition, CustomDeployment)
        self.assertIs(definition.cluster, config)

    def test_domain_expert_tp_is_contiguous_and_ordinary_ep_is_replicated(self):
        for dp, ep, owners in (
            (2, 4, ((0, 1), (2, 3), (4, 5), (6, 7))),
            (1, 2, ((0, 1), (0, 1), (2, 3), (2, 3))),
        ):
            with self.subTest(dp=dp, ep=ep):
                cluster = _cluster(
                    a_tp=1,
                    a_dp=1,
                    f_tp=4,
                    f_dp=dp,
                    f_ep=ep,
                    placement_strategy="dedicated",
                )
                definition = Deployment.from_cluster(cluster)
                pool = definition.pools["f-domain"]
                self.assertEqual(
                    pool.expert_parallel, cluster.af_domains[1].expert_parallel
                )
                self.assertEqual(pool.expert_parallel.expert_tensor_parallel_size, 2)
                placement = definition.resolve(self.moe)
                self.assertEqual(
                    tuple(
                        placement.lookup("decode", 1, "routed_experts", expert).ranks
                        for expert in range(4)
                    ),
                    owners,
                )
        ordinary = deployment(
            {"default": "model"},
            model={"devices": list(range(8)), "tp": 4, "dp": 2, "ep": 4},
        ).resolve(self.moe)
        self.assertEqual(
            ordinary.lookup("decode", 1, "routed_experts", 0).ranks, (0, 4)
        )

    def test_rejects_ambiguous_or_unmatched_work(self):
        bad = [
            ({"operation": "router", "layer": 0}, "matches no work"),
            ({"operation": "magic"}, "unknown operation"),
            ({"layers": [2, 5]}, "layer outside model"),
            ({"experts": [5, 5]}, "nonempty"),
            ({"expert": True}, "integer"),
            ({"expert": 5}, "expert outside model"),
            ({"phase": "sample"}, "unknown placement phase"),
            ({"pool": "unknown"}, "unknown pool"),
            ({"other": "setting"}, "valid selectors"),
        ]
        for item, reason in bad:
            with (
                self.subTest(item=item),
                self.assertRaisesRegex(ConfigurationError, reason),
            ):
                deployment(
                    {"default": "local", "rules": [{"pool": "remote", **item}]}
                ).resolve(self.moe)
        with self.assertRaisesRegex(ConfigurationError, "missing placement"):
            deployment({"decode": "local"}).resolve(self.dense)

    def test_invalid_layouts(self):
        for fields in (
            {"devices": [0], "tp": True},
            {"devices": [0], "tp": 2},
            {"devices": [-1]},
            {"devices": [8]},
            {"devices": [0, 0], "pp": 2},
            {"devices": [0, 1], "ep": 3, "tp": 2},
            {"devices": [0, 1], "pp": 2, "layer_counts": [4, 2]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ConfigurationError):
                deployment({"default": "local"}, local=fields).resolve(self.moe)

    def test_legacy_layout_equivalence(self):
        current = Deployment.load(ROOT / "data/clusters/8_h100/tp8.json")
        compact = Deployment.load(ROOT / "data/deployments/tp8.yaml")

        def ranks(spec):
            return tuple(
                (op.operation.name, op.devices)
                for layer in spec.resolve(self.dense).decode
                for op in layer
            )

        self.assertEqual(ranks(current), ranks(compact))
        legacy = Deployment.load(
            ROOT / "data/clusters/af/decode_half_duplex.json"
        ).resolve(self.moe)
        self.assertEqual(legacy.lookup("prefill", 1, "router").devices, (0,))
        self.assertEqual(legacy.lookup("decode", 1, "router").devices, (1, 2))
        self.assertEqual(legacy.lookup("decode", 1, "shared_experts").devices, (3, 4))
        self.assertEqual(legacy.lookup("decode", 1, "combine").devices, (1, 2))

    def test_independent_pools_keep_layout_and_runtime_overrides(self):
        original = cluster()
        prefill, decode = original.worker_groups
        for layout in (prefill.parallel_config, ParallelConfig(data_parallel_size=2)):
            alt = replace(
                prefill,
                name="P2",
                parallel_config=layout,
                simulation_overrides={"max_num_seqs": 8},
            )
            config = replace(
                original, num_workers=8, worker_groups=[prefill, alt, decode]
            )
            definition = Deployment.from_cluster(config)
            self.assertEqual(definition.pools["P2"].parallel, layout)
            self.assertEqual(
                definition.pools["P2"].simulation_overrides, {"max_num_seqs": 8}
            )
            plan = definition.resolve(self.moe)
            self.assertEqual(
                plan.lookup("prefill", 1, "router").eligible_pools, ("P", "P2")
            )
            self.assertEqual(
                plan.lookup("prefill", 1, "router", pool="P").devices, (0, 1)
            )
            self.assertEqual(
                plan.lookup("prefill", 1, "router", pool="P2").devices, (2, 3)
            )
            self.assertEqual(plan.lookup("decode", 1, "router").devices, (4, 5, 6, 7))
            with self.assertRaisesRegex(ConfigurationError, "no work"):
                plan.layer("decode", 1, pool="P2")

    def test_cannot_split_fused_projection_preprocessing(self):
        plan = deployment({"default": "local", "rope": "remote"})
        with self.assertRaisesRegex(ConfigurationError, "rope .*fused with qkv_proj"):
            plan.resolve(self.dense)

    def test_json_and_yaml_reject_duplicate_rules(self):
        with TemporaryDirectory() as d:
            for name, raw in (
                ("x.json", '{"hardware":1,"hardware":2}'),
                ("x.yaml", "hardware: 1\nhardware: 2"),
            ):
                path = Path(d) / name
                path.write_text(raw)
                with self.assertRaisesRegex(
                    ConfigurationError, "duplicate deployment field"
                ):
                    Deployment.load(path)
            doc = dict(
                hardware={"device": ["h100_sxm", "h200_sxm"], "count": 2},
                pools={"p": {"devices": [0, 1], "tp": 2}},
                placement={"default": "p"},
            )
            path = Path(d) / "x.json"
            path.write_text(json.dumps(doc))
            self.assertEqual(Deployment.load(path), Deployment.from_mapping(doc))
