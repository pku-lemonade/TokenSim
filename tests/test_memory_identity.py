"""Compatibility with persisted version 1 memory profiles."""

import unittest

from TokenSim.config.runtime_memory import RuntimeMemoryProfile
from TokenSim.errors import ConfigurationError


class MemoryIdentityTest(unittest.TestCase):
    def test_profile_digest_preserves_canonical_json(self):
        profile = RuntimeMemoryProfile(
            deployment_identity={
                "device": "单卡",
                "options": {"size": 16, "mapping": [0, 1]},
            },
            kv_bytes_per_rank=[1024],
            provenance=dict(
                source="fixture",
                measurement_id="identity",
                framework="mock",
                framework_version="1",
                graph_strategy="eager",
            ),
        )
        budget = dict(
            hardware_budget_bytes=4096,
            available_kv_bytes=2048,
            deductions={"weights": 1024},
        )
        reordered = {"options": {"mapping": (0, 1), "size": 16}, "device": "单卡"}
        result = profile.apply(budget, reordered, 0, 1)
        self.assertEqual(
            result["runtime_observation"]["profile_sha256"],
            "64102f31ffc5a175549955c6d25873ca6bb81b074de6319be3f31e38bfeb4957",
        )
        with self.assertRaisesRegex(
            ConfigurationError, "invalid runtime memory identity"
        ):
            profile.apply(budget, {"size": float("inf")}, 0, 1)
