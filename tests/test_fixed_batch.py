"""Fixed-batch timings, statistics and trace outputs for one deployment."""

import json
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.deepseek_v3_runtime import configuration
from TokenSim.errors import ConfigurationError
from TokenSim.execution.fixed_batch import run_fixed_batch
from TokenSim.execution.resident import simulate_decode
from TokenSim.trace.export import write_chrome_trace
from TokenSim.trace.formats import convert_trace_to_json


class FixedBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = configuration(a_tp=2, f_tp=2, af_batch_size=1)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "decode"

    def run_case(self, **changes):
        args = dict(batch_size=2, context_len=8, steps=3, fallback="analytical_only")
        return run_fixed_batch(self.runtime, output=self.output, **(args | changes))

    def test_summary_and_export_match_decode_events(self):
        metadata = {"case": "fixed-batch"}
        case = self.run_case(profile_metadata=metadata)
        executor, rows, compute, transfer = simulate_decode(
            self.runtime, 2, 8, steps=3, fallback="analytical_only"
        )
        with closing(executor.trace) as trace:
            path = self.output / "reference.json"
            write_chrome_trace(path, trace.events, metadata)
            summary = case["summary"]
            self.assertEqual(
                path.read_bytes(), (self.output / summary["profile"]).read_bytes()
            )
            self.assertEqual(case["iterations"], rows)
            step_us = sum(row["makespan_us"] for row in rows) / 3
            self.assertEqual(summary["avg_step_us"], step_us)
            self.assertAlmostEqual(summary["tokens_per_s"], 2e6 / step_us)
            self.assertEqual(summary["tokens_per_s_per_user"], 1e6 / step_us)
            self.assertEqual(summary["operator_stats"], compute.stats_dict())
            self.assertEqual(summary["transfer"], transfer.describe())

    def test_invalid_settings_fail_before_output(self):
        for case in (
            dict(batch_size=0),
            dict(context_len=-1),
            dict(seed=-1),
            dict(steps=True),
            dict(fallback="bad"),
            dict(trace_format="unknown"),
            dict(trace_config={"output": "conflicting-file.json"}),
            dict(trace_config={"fields": ["bad"]}),
        ):
            with self.subTest(case=case), self.assertRaises(ConfigurationError):
                self.run_case(**case)
        with patch.dict(sys.modules, {"msgpack": None}):
            with self.assertRaisesRegex(ConfigurationError, r"tokensim\[trace\]"):
                self.run_case(trace_format="msgpack")
        self.assertFalse(self.output.exists())

    def test_trace_selection_does_not_change_simulation(self):
        with patch.dict(sys.modules, {"msgpack": None}):
            off, validate = (
                self.run_case(trace_format="msgpack", trace_config={"mode": mode})
                for mode in ("off", "validate")
            )
        self.assertFalse(self.output.exists())
        full = self.run_case()
        for case in off, validate:
            self.assertEqual(case["summary"], {**full["summary"], "profile": None})
            self.assertEqual(case["iterations"], full["iterations"])

    def test_archive_round_trip_preserves_filtered_trace(self):
        selection = dict(iterations=[1], detail="timing")
        full = self.run_case(trace_config=selection)
        binary = self.run_case(trace_config=selection, trace_format="archive")
        path = self.output / binary["summary"]["profile"]
        self.assertEqual(path.suffix, ".sqlite3")
        self.assertEqual(binary["trace_config"]["format"], "archive")
        converted = convert_trace_to_json(path, self.output / "converted.json")
        reference = self.output / full["summary"]["profile"]
        events = json.loads(reference.read_text())
        self.assertTrue(events["traceEvents"])
        self.assertEqual(json.loads(converted.read_text()), events)
