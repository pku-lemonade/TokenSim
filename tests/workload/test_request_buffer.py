"""Lazy arrivals and exact ordinary-run reports under completion and cutoff."""

import gc
import json
import math
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import simpy

from tests.support.cli import run_quiet, simulation_args
from TokenSim.errors import ConfigurationError, WorkloadValidationError
from TokenSim.reporting.request_metrics import RequestLatencies
from TokenSim.reporting.stats import get_prefix_reuse_stats
from TokenSim.workload.loaders import load_qwen_jsonl_workload
from TokenSim.workload.request import Request
from TokenSim.workload.request_time import RequestSample
from TokenSim.workload.source import LLMSource, RequestBuffer
from TokenSim.workload.user_request import UserRequest, UserRequestList


class RequestBufferTest(TestCase):
    def test_jsonl_parses_only_nonempty_records_in_the_selected_range(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            row = {"input_length": 16, "output_length": 2, "session_id": "thread"}
            path.write_text(
                "\nignored\n"
                + json.dumps(dict(row, timestamp=3))
                + "\n\n"
                + json.dumps(dict(row, timestamp=1))
                + "\ninvalid tail\n"
            )
            rows = load_qwen_jsonl_workload(path, 2, dataset_skip_count=1)
            self.assertEqual([r.arrival_time for r in rows], [2, 0])
            self.assertIs(rows[0].session, rows[1].session)
            with self.assertRaisesRegex(WorkloadValidationError, "jsonl:6"):
                load_qwen_jsonl_workload(path, 3, dataset_skip_count=1)
            with self.assertRaisesRegex(WorkloadValidationError, "empty"):
                load_qwen_jsonl_workload(path, 2, dataset_skip_count=5)

    def test_unissued_rows_stay_light_and_completed_requests_are_collectible(self):
        env = simpy.Environment()
        seen = []

        def submit(batch):
            (req,) = batch
            seen.append(weakref.ref(req))
            req.input_cache_keys = list(range(100))
            req.step(env, 0, 1)

        rows = [UserRequest(i, 16, 1, arrival_time=i + 1) for i in range(5)]
        buffer = RequestBuffer(rows, 16, None)
        engine = SimpleNamespace(add_requests=submit)
        env.process(LLMSource(env, engine, buffer, 1, "uniform"))
        env.run(until=2)
        gc.collect()
        self.assertEqual(len(seen), 1)
        self.assertIsNone(seen[0]())
        self.assertIsInstance(buffer.rows[0], RequestSample)
        self.assertIs(buffer.rows[1], rows[1])
        self.assertEqual(
            [r.id for r in buffer.for_report() if not r.is_done], [1, 2, 3, 4]
        )
        env.run()
        self.assertEqual(len(seen), 5)
        self.assertTrue(all(r.is_done for r in buffer.for_report()))

    def test_same_arrivals_events_and_exact_samples_as_eager_source(self):
        rows = UserRequestList(
            [
                UserRequest(11, 16, 2, arrival_time=1),
                UserRequest(7, 32, 1, arrival_time=0.5),
                UserRequest(21, 48, 3, arrival_time=0.5),
                UserRequest(12, 16, 2, inter_arrival_time=0.2),
                UserRequest(4, 64, 3),
                UserRequest(3, 32, 1),
            ]
        )

        def execute(distribution, eager):
            env = simpy.Environment()
            arrivals, progress = [], []
            source = (
                rows.to_requests(16, progress.append)
                if eager
                else RequestBuffer(rows, 16, progress.append)
            )

            def serve(req):
                req.reuse_hit_blocks = 1
                req.reuse_miss_blocks = req.prefill_len // 16 - 1
                req.effective_prefill_tokens = req.prefill_len - 16
                req.cached_prefill_tokens = 16
                for _ in range(req.decode_len):
                    yield env.timeout(0.01)
                    req.step(env, 0.01, 1)

            def submit(batch):
                (req,) = batch
                arrivals.append((req.id, env.now))
                env.process(serve(req))

            engine = SimpleNamespace(add_requests=submit, add_requests_burst=submit)
            env.process(LLMSource(env, engine, source, 2, distribution, random_seed=35))
            steps = 0
            while env.peek() != math.inf:
                env.step()
                steps += 1
            requests = source if eager else source.for_report()
            if eager:
                self.assertTrue(all(isinstance(r, Request) for r in requests))
            self.assertEqual([r.id for r in requests], [r.request_id for r in rows])
            stats = RequestLatencies.finished(requests)
            return (
                arrivals,
                progress,
                steps,
                stats.end_to_end,
                stats.first_token,
                stats.tpot,
                get_prefix_reuse_stats(requests),
            )

        for distribution in ("uniform", "poisson", "burst"):
            with self.subTest(distribution=distribution):
                self.assertEqual(
                    execute(distribution, True), execute(distribution, False)
                )

    def test_cutoff_retains_input_order_and_unissued_lengths_for_failure_report(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "input.json"
            dataset.write_text(
                json.dumps(
                    [
                        [80, 3, {"arrival_time": 5}],
                        [16, 2, {"arrival_time": 0}],
                        [32, 1, {"arrival_time": 1}],
                    ]
                )
            )
            engine = run_quiet(
                simulation_args(
                    root,
                    dataset_path=dataset,
                    workload_type="json_pairs",
                    distribution="uniform",
                    sim_time=1.0,
                )
            )
            result = engine.result
            self.assertEqual(result.termination_reason, "sim_time_limit")
            self.assertEqual(result.prefill_lens, [80, 16, 32])
            self.assertEqual(result.decode_lens, [3, 2, 1])
            self.assertEqual(result.notdone, [0, 2])
            self.assertEqual(result.effective_prefill_tokens, 128)
            self.assertEqual(result.output_token_ps, 2)
            diagnostic = json.loads((root / "failure.json").read_text())
            self.assertEqual(diagnostic["unfinished_request_ids"], result.notdone)

    def test_capacity_validation_rejects_a_future_oversized_prompt_before_issue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "input.json"
            dataset.write_text(
                json.dumps([[16, 2], [1_000_000, 1, {"arrival_time": 1_000}]])
            )
            args = simulation_args(
                root,
                dataset_path=dataset,
                workload_type="json_pairs",
                distribution="uniform",
                sim_time=0.1,
            )
            with self.assertRaisesRegex(ConfigurationError, "request 1 prompt"):
                run_quiet(args)
