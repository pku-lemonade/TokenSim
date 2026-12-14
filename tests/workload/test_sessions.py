"""Conversation lineage, placement, prefix visibility and replay lifetime."""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import simpy

from TokenSim.block.block_manager import BlockManager
from TokenSim.errors import WorkloadValidationError
from TokenSim.kv_transfer.policies.quota import session_id
from TokenSim.workload.request import Request
from TokenSim.scheduler.routing import DataParallelWorkerPool, RoundRobinWorkerPool
from TokenSim.scheduler.routing.consistent_hash import (
    ConsistentHashRouter,
    FixedWorkerRouter,
)
from TokenSim.workload.agentx_support.parser import iter_trace_graphs
from TokenSim.workload.loaders import load_json_pairs_workload, load_qwen_jsonl_workload
from TokenSim.workload.open_agentx import OpenRootReplay
from TokenSim.workload.session import Session

ROOT = Path(__file__).resolve().parents[2]


def load_rows(*rows):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "requests.json"
        path.write_text(json.dumps([[16, 2, row] for row in rows]))
        return load_json_pairs_workload(path, None)


class SessionTest(unittest.TestCase):
    def test_forward_references_and_shared_session(self):
        data = load_rows(
            {"session": {"id": "tool", "parent_id": "child"}},
            {"session_id": "root", "cache_salt": "A"},
            {
                "session_id": "child",
                "parent_session_id": "root",
                "root_session_id": "root",
            },
            {"session": {"id": "root"}, "cache_salt": "B"},
            {"cache_salt": "A"},
        )
        requests = data.to_requests(16)
        tool, root, child, resumed, independent = requests
        self.assertEqual(tool.session, Session("tool", "child", "root"))
        self.assertEqual(child.session.parent_id, root.session.id)
        self.assertIs(root.session, resumed.session)
        self.assertIs(root.session, data[1].session)
        self.assertIsNone(independent.session)
        self.assertEqual(session_id(root), session_id(tool))
        self.assertEqual(session_id(root), session_id(resumed))
        self.assertNotEqual(session_id(root), session_id(independent))
        with self.assertRaises(FrozenInstanceError):
            root.session.id = "x"

    def test_repeated_turn_inherits_its_parent_and_typed_rows_share_sessions(self):
        from TokenSim.workload.user_request import UserRequest, UserRequestList

        a, b, c = load_rows(
            {"session_id": 0},
            {"session_id": "b", "parent_session_id": 0},
            {"session_id": "b"},
        )
        self.assertIs(b.session, c.session)
        self.assertEqual(b.session.parent_id, a.session.id)
        users = UserRequestList(UserRequest(i, 16, 1, chat_id="same") for i in range(2))
        a, b = users.to_requests(16)
        self.assertIs(a.session, b.session)

    def test_typed_session_rows_validate_the_graph_once(self):
        from TokenSim.workload.user_request import UserRequest, UserRequestList

        rows = UserRequestList(
            UserRequest(i, 16, 1, session=session)
            for i, session in enumerate((Session("a", "b"), Session("b", "a")))
        )
        with self.assertRaisesRegex(WorkloadValidationError, "cycle"):
            rows.to_requests(16)
        rows[1].session = Session("b")
        first = rows.to_requests(16)
        repeated = rows.to_requests(16)
        self.assertIs(first[0].session, repeated[0].session)
        self.assertEqual(session_id(first[0]), session_id(first[1]))

    def test_explicit_session_quota_is_independent_of_chat_and_cache_salt(self):
        rows = load_rows(
            {"session_id": "a", "cache_salt": "one"},
            {"session": {"id": "a"}, "chat_id": "a", "cache_salt": "two"},
            {"chat_id": "legacy", "cache_salt": "one"},
        )
        plain, matching, legacy = rows.to_requests(16)
        direct = Request(5, 16, 1, 16, session=Session("a"), chat_id="a")
        self.assertIs(plain.session, matching.session)
        self.assertEqual(session_id(plain), session_id(matching))
        self.assertEqual(session_id(plain), session_id(direct))
        self.assertEqual(session_id(legacy), "one")
        self.assertNotEqual(session_id(plain), session_id(legacy))

    def test_legacy_continuation_is_neither_a_cycle_nor_a_new_session(self):
        data = load_qwen_jsonl_workload(ROOT / "dataset/qwen_example.jsonl", 3)
        a, b, c = data.to_requests(16)
        self.assertIs(a.session, b.session)
        self.assertEqual(a.session, Session("chat-a"))
        self.assertIsNone(a.session.parent_id)
        self.assertNotEqual(a.session, c.session)
        self.assertEqual(session_id(a), session_id(c))
        self.assertEqual(b.parent_chat_id, "chat-a")

    def test_invalid_lineage(self):
        for rows in (
            [{"session_id": "chat", "parent_session_id": "chat"}],
            [
                {"session": {"id": "a", "parent_id": "b"}},
                {"session_id": "b", "parent_session_id": "a"},
            ],
            [
                {"session_id": "a", "parent_session_id": "b"},
                {"session_id": "a", "parent_session_id": "c"},
            ],
            [{"session_id": "a", "root_session_id": "b"}],
            [{"session_id": "b", "parent_session_id": "absent"}],
            [{"session_id": False}],
            [{"session": {}}],
            [{"session": {"id": "a", "root_id": "a"}, "session_id": "b"}],
        ):
            with self.subTest(rows=rows), self.assertRaises(WorkloadValidationError):
                load_rows(*rows)

    def test_pool_scope_and_external_routing_keys(self):
        workers = [SimpleNamespace(id=i, dp_rank=i) for i in range(2)]
        source = DataParallelWorkerPool(
            workers, RoundRobinWorkerPool, sticky_sessions=True
        )
        target = DataParallelWorkerPool(
            workers, RoundRobinWorkerPool, sticky_sessions=True
        )
        r = Request(1, 16, 2, 16, session=Session("one"))
        other = Request(2, 16, 2, 16, session=Session("two"))
        target.select_decode_worker(other, preserve_dp_rank=False)
        self.assertEqual(source.select_prefill_worker(r).id, 0)
        self.assertEqual(target.select_decode_worker(r, preserve_dp_rank=False).id, 1)
        next_turn = Request(3, 16, 2, 16, session=r.session)
        self.assertEqual(source.select_prefill_worker(next_turn).id, 0)
        self.assertEqual(
            target.select_decode_worker(next_turn, preserve_dp_rank=False).id, 1
        )
        router = FixedWorkerRouter(workers, {"one": 1, "external": 0})
        self.assertEqual(router.select(next_turn).id, 1)
        next_turn.source = SimpleNamespace(conversation_id="external")
        self.assertEqual(router.select(next_turn).id, 0)

    def test_prefix_reuse_requires_matching_namespace_and_live_pages(self):
        manager = BlockManager(
            block_size=16, num_gpu_blocks=2, num_cpu_blocks=2, model="test", watermark=0
        )
        session = Session("persistent")

        def hits(n, salt, hashes):
            req = Request(
                n, 32, 1, 16, session=session, cache_salt=salt, hash_ids=hashes
            )
            manager.allocate(req)
            req.num_computed_tokens = req.prefill_len
            manager.commit_input_cache(req)
            manager.free(req)
            return req.reuse_hit_blocks

        self.assertEqual(hits(1, "a", [1, 2]), 0)
        self.assertEqual(hits(2, "a", [1, 2]), 2)
        self.assertEqual(hits(3, "b", [1, 2]), 0)
        self.assertEqual(hits(4, "a", [1, 2]), 0)

    def test_replayed_siblings_overlap_and_finished_tree_releases_only_its_bindings(
        self,
    ):
        env = simpy.Environment()
        workers = [SimpleNamespace(id=i, dp_rank=i) for i in range(2)]
        router = ConsistentHashRouter(workers)
        pool = DataParallelWorkerPool(
            workers, RoundRobinWorkerPool, sticky_sessions=True
        )
        graph = next(iter_trace_graphs(ROOT / "tests/fixtures/agentx_weka.jsonl"))

        def complete(req):
            yield env.timeout(3 if req.session.parent_id else 0.2)
            req.generation_idx = req.decode_len
            req.completed_at = env.now
            req.completion_event.succeed(req)

        def submit(requests):
            for req in requests:
                router.select(req)
                pool.select_decode_worker(req, preserve_dp_rank=False)
                env.process(complete(req))

        engine = SimpleNamespace(
            router=router,
            decode_workers=pool,
            add_requests=submit,
            cancel_requests=lambda pending: self.fail("unexpected cancellation"),
        )
        with TemporaryDirectory() as directory:
            arrivals = Path(directory) / "arrivals.jsonl"
            arrivals.write_text(
                '{"trace_index":0,"time_s":0}\n{"trace_index":0,"time_s":2}\n'
            )
            replay = OpenRootReplay(
                env,
                engine,
                [graph],
                root_arrivals=arrivals,
                block_size=64,
                concurrency=2,
                profile_duration=11,
                warmup=False,
            )
            process = env.process(replay.run())
            env.run(until=8)
            active = {r.session.id for r in replay.requests if r.source.lane == 1}
            self.assertEqual(set(router.sessions), active)
            self.assertEqual(set(pool.affinity_to_rank), active)
            env.run(until=process)
        from TokenSim.workload.agentx_replay.records import ReplaySample

        self.assertTrue(all(isinstance(r, ReplaySample) for r in replay.requests))
        self.assertFalse(router.sessions)
        self.assertFalse(pool.affinity_to_rank)
        self.assertEqual(router.describe()["affinity_sessions_retained"], 6)
        first, second = [
            [r for r in replay.requests if r.source.lane == lane] for lane in (0, 1)
        ]
        self.assertNotEqual(first[0].session, second[0].session)
        self.assertNotEqual(session_id(first[0]), session_id(second[0]))
        self.assertIs(first[0].session, first[-1].session)
        children = first[1:-1]
        self.assertEqual({r.session.parent_id for r in children}, {first[0].session.id})
        self.assertEqual({session_id(r) for r in first}, {session_id(first[0])})
        self.assertNotEqual(children[0].session, children[1].session)
        self.assertLess(children[1].arrival_at, children[0].completed_at)
        self.assertGreaterEqual(
            first[-1].arrival_at, max(r.completed_at for r in children)
        )
