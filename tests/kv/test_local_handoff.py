"""A resident prompt page acquires a decode layout only after a successful copy."""

from pathlib import Path
from unittest import TestCase

import simpy

from TokenSim import Deployment, compile_plan
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.config.simulation import SimulationConfig
from TokenSim.hardware import HardwareContext
from TokenSim.scheduler.engine import LLMEngine
from TokenSim.workload.request import Request

# One Llama-3-8B layer moves its K and V heads to a second device.
BYTES_PER_TOKEN = 2 * 8 * 128 * 2


class LocalHandoffTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hardware = HardwareContext.load(
            Path(__file__).resolve().parents[2] / "data"
        )
        cls.model = cls.hardware.model("llama-3-8b")

    def setup_engine(self, pages=8, placement=None):
        deployment = Deployment.from_mapping(
            dict(
                hardware=dict(count=2, device="h100_sxm", topology="hgx_h100_8x_ndr"),
                pools=dict(local=dict(devices=[0]), remote=dict(devices=[1])),
                placement=placement
                or dict(
                    default="local",
                    rules=[
                        dict(
                            phase="decode",
                            layer=1,
                            operation="attention",
                            pool="remote",
                        )
                    ],
                ),
            )
        )
        config = SimulationConfig(
            batching="paged-attn",
            block_size=16,
            kv_cache_memory_bytes=pages * 16 * 32 * BYTES_PER_TOKEN,
            latency_backend_type="analytical",
        )
        plan = compile_plan(
            self.model, deployment, hardware=self.hardware, config=config
        )
        self.env = simpy.Environment()
        self.engine = LLMEngine(
            self.env,
            KVTransferConfig.default(),
            self.model,
            plan.cluster,
            self.hardware,
            config=config,
            plan=plan,
        )
        self.moves = []
        self.cancel = None

        def observe(kind, nbytes, *_):
            if kind == "kv_handoff":
                self.moves.append(nbytes)
                if self.cancel is not None:
                    self.engine.cancel_requests([self.cancel])
                    self.cancel = None

        self.engine.workers[0].parallel_communicator.collective_observer = observe

    def issue(
        self,
        at,
        *,
        output=2,
        prompt=32,
        hashes=(9, 8),
        output_hashes=None,
        cancel=False,
        copies=1,
    ):
        if at:
            self.env.run(until=at)
        requests = [
            Request(
                10 * at + i,
                prompt,
                output,
                16,
                hash_ids=list(hashes),
                output_hash_ids=output_hashes,
            )
            for i in range(copies)
        ]
        for request in requests:
            request.arrive(self.env)
        if cancel:
            self.cancel = requests[0]
        self.engine.add_requests(requests)
        self.env.run()
        self.engine.raise_if_failed()
        self.assertTrue(all(r.is_done or r.cancelled_at is not None for r in requests))
        return requests[0]

    def test_repeated_prefix_transfers_only_missing_valid_tokens(self):
        self.setup_engine()
        self.issue(0)
        repeated = self.issue(1)
        self.assertEqual(repeated.reuse_hit_blocks, 2)
        self.assertEqual(self.moves, [131072])
        self.issue(2, hashes=(9, 7))
        self.issue(3, prompt=17, hashes=(9,))
        self.assertEqual(self.moves, [n * BYTES_PER_TOKEN for n in (32, 16, 1)])

    def test_remote_generated_page_is_missing_in_the_local_prefill_layout(self):
        self.setup_engine()
        self.issue(0, prompt=16, output=17, hashes=(9,), output_hashes=[8])
        resumed = self.issue(1)
        self.assertEqual(resumed.cached_prefill_tokens, 16)
        self.assertEqual(resumed.first_prefill_source.computed_tokens, 16)
        repeated = self.issue(2)
        self.assertEqual(repeated.cached_prefill_tokens, 32)
        self.assertEqual(self.moves, [16 * BYTES_PER_TOKEN] * 2)

    def test_colocated_generated_page_is_a_valid_prompt_hit(self):
        self.setup_engine(placement=dict(default="local"))
        self.issue(0, prompt=16, output=17, hashes=(9,), output_hashes=[8])
        resumed = self.issue(1)
        self.assertEqual(resumed.cached_prefill_tokens, 32)
        self.assertEqual(resumed.first_prefill_source.computed_tokens, 1)

    def test_dedicated_decode_receiver_keeps_its_generated_page(self):
        self.setup_engine(placement=dict(default="local", decode="remote"))
        self.issue(0, prompt=16, output=17, hashes=(9,), output_hashes=[8])
        resumed = self.issue(1)
        self.assertEqual(resumed.cached_prefill_tokens, 16)
        transfers = [
            e for e in self.engine.pd_handoff.events if e["kind"] == "transfer_start"
        ]
        self.assertEqual([e["receiver_reused_pages"] for e in transfers], [0, 2])
        self.assertEqual(
            [e["bytes"] for e in transfers], [16 * 32 * BYTES_PER_TOKEN, 0]
        )

    def test_prompt_only_hit_does_not_claim_a_decode_copy(self):
        self.setup_engine()
        self.issue(0, output=1)
        self.assertFalse(self.moves)
        first_decode = self.issue(1, copies=2)
        self.assertEqual(first_decode.reuse_hit_blocks, 2)
        self.assertEqual(self.moves, [32 * BYTES_PER_TOKEN])

    def test_cancelled_reader_cannot_publish_the_target_layout(self):
        self.setup_engine()
        cancelled = self.issue(0, cancel=True)
        self.assertIsNotNone(cancelled.cancelled_at)
        retry = self.issue(1)
        self.assertEqual(retry.reuse_hit_blocks, 2)
        self.issue(2)
        self.assertEqual(self.moves, [32 * BYTES_PER_TOKEN] * 2)

    def test_recycled_physical_pages_lose_the_previous_decode_layout(self):
        self.setup_engine(pages=3)
        self.issue(0)
        self.issue(1, hashes=(7, 6))
        cold = self.issue(2)
        self.assertEqual(cold.reuse_hit_blocks, 0)
        self.assertEqual(self.moves, [32 * BYTES_PER_TOKEN] * 3)
