"""Communication resource, volume and readiness regression contracts."""

from dataclasses import asdict, replace
import unittest

import simpy

from TokenSim.comm.endpoints import EndpointResources
from TokenSim.comm.resources import DomainScheduler
from TokenSim.workload.cohorts.metrics import steady_metrics
from TokenSim.trace.rank_metrics import RankTraceEvent
from TokenSim.comm.traffic import collective_plan, ring_volume
from TokenSim.comm.traffic_types import TrafficPhase, Transmission
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.domains import CommunicationDomainConfig, transmission_service
from TokenSim.trace.occupancy import validate_resource_capacity


class PhysicalInventoryTest(unittest.TestCase):
    def test_four_gpu_nodes_keep_their_real_node_boundaries(self):
        from TokenSim.hardware.placement import build_topology_placement
        from tests.protocol.support.config import _cluster
        from tests.protocol.support.execution import af_test_hardware

        cluster = _cluster(a_tp=1, a_dp=4, f_tp=1, f_dp=4, f_ep=4)
        domains = replace(cluster.af.communication_domains, node_size=4, node_count=2)
        cluster = replace(
            cluster, af=replace(cluster.af, communication_domains=domains)
        )
        placement = build_topology_placement(
            cluster, cluster.workers(), af_test_hardware()
        )
        self.assertEqual([placement.node_id(i) for i in range(8)], [0] * 4 + [1] * 4)
        self.assertEqual(placement.topology.levels[0].size, 4)


class VolumeTest(unittest.TestCase):
    def test_immutable_phase_resource_cache_survives_serialization_and_replacement(
        self,
    ):
        phase = TrafficPhase(
            "point",
            "point_to_point",
            (0, 1),
            1,
            32,
            32,
            ((Transmission(0, 1, 32, 0, 1),),),
        )
        fields, fingerprint = asdict(phase), hash(phase)
        resources = phase.resource_ids
        self.assertIs(phase.resource_ids, resources)
        self.assertEqual(asdict(phase), fields)
        self.assertEqual(hash(phase), fingerprint)
        local = replace(phase, rounds=((Transmission(0, 1, 32, 0, 0),),))
        self.assertNotEqual(local.resource_ids, resources)
        self.assertEqual(
            replace(phase, rounds=((Transmission(0, 1, 0, 0, 1),),)).resource_ids, ()
        )

    def test_numeric_tensor_identity_across_hierarchical_phases(self):
        from tests.protocol.support.observations import execute_hierarchy

        for nodes in (
            {rank: 0 for rank in range(4)},
            {rank: rank // 4 for rank in range(8)},
            {rank: rank % 2 for rank in range(8)},
        ):
            ranks = tuple(nodes)
            for operation in ("all_gather", "all_reduce", "reduce_scatter"):
                inputs = {
                    rank: [rank * 100 + index for index in range(16)] for rank in ranks
                }
                plan = collective_plan(operation, ranks, 32, nodes)
                output = execute_hierarchy(plan, inputs)
                if operation == "all_gather":
                    expected = [value for rank in ranks for value in inputs[rank]]
                    self.assertTrue(all(value == expected for value in output.values()))
                else:
                    expected = [
                        sum(inputs[rank][index] for rank in ranks)
                        for index in range(16)
                    ]
                    if operation == "all_reduce":
                        self.assertTrue(
                            all(value == expected for value in output.values())
                        )
                    else:
                        chunk = 16 // len(ranks)
                        self.assertEqual(
                            output,
                            {
                                rank: expected[index * chunk : (index + 1) * chunk]
                                for index, rank in enumerate(ranks)
                            },
                        )

    def test_per_rank_and_node_totals(self):
        from TokenSim.comm.collectives import ring_traffic_factor

        for count in (1, 2, 4):
            for operation, expected in (
                ("all_gather", (count - 1) * 100),
                ("reduce_scatter", (count - 1) * 100 / count),
                ("all_reduce", 2 * (count - 1) * 100 / count),
            ):
                self.assertEqual(
                    ring_volume(operation, count, 100).send_bytes_per_rank, expected
                )
            self.assertEqual(
                ring_traffic_factor("all_gather", count) * count * 100,
                ring_volume("all_gather", count, 100).send_bytes_per_rank,
            )
        nodes = {rank: 0 for rank in range(4)}
        plan = collective_plan("all_gather", tuple(nodes), 100, nodes)
        self.assertEqual(plan.wire_bytes, 1200)
        self.assertAlmostEqual(plan.service(CommunicationDomainConfig()), 1200 / 300e9)

    def test_invalid_inputs_and_partial_nodes(self):
        for ranks, size, nodes in (
            ((), 16, {}),
            ((0, 0), 16, {0: 0}),
            ((0, 1), 16, {0: 0}),
            ((0, 1, 2), 16, {0: 0, 1: 0, 2: 1}),
        ):
            with self.assertRaises(ConfigurationError):
                collective_plan("all_reduce", ranks, size, nodes)
        for size in (-1, 1.5, True, float("nan")):
            with self.assertRaises(ConfigurationError):
                ring_volume("all_reduce", 2, size)
        with self.assertRaises(ConfigurationError):
            ring_volume("reduce_scatter", 4, 100, "bf16")
        singleton = collective_plan("all_reduce", (0,), 100, {0: 0})
        self.assertEqual(singleton.service(CommunicationDomainConfig()), 0)


class DomainFIFOTest(unittest.TestCase):
    def test_atomic_wait_does_not_hold_source_or_allow_bypass(self):
        env = simpy.Environment()
        scheduler = DomainScheduler(env, ("tx0", "rx1", "rx2", "other"))
        times = {}

        def task(name, keys, duration, delay=0):
            yield env.timeout(delay)
            times[name] = yield from scheduler.run(keys, duration, (name,))

        env.process(task("busy", ("rx1",), 10))
        env.process(task("a", ("tx0", "rx1"), 3, 1))
        env.process(task("b", ("tx0", "rx2"), 2, 2))
        env.process(task("disjoint", ("other",), 2, 2))

        def observe():
            yield env.timeout(3)
            self.assertNotIn("tx0", scheduler.owners)

        env.process(observe())
        env.run()
        self.assertEqual(times["a"], (1, 10, 13))
        self.assertEqual(times["b"], (2, 13, 15))
        self.assertEqual(times["disjoint"], (2, 2, 4))

    def test_cancellation_releases_all_resources(self):
        for waiting in (False, True):
            env = simpy.Environment()
            scheduler = DomainScheduler(env, ("tx", "rx"))
            holder = scheduler.request(("rx",), ("holder",)) if waiting else None
            results = []

            def victim():
                try:
                    yield from scheduler.run(("tx", "rx"), 10, ("victim",))
                except simpy.Interrupt:
                    pass

            process = env.process(victim())

            def cancel():
                yield env.timeout(1)
                process.interrupt()
                yield process
                if holder:
                    scheduler.release(holder)
                results.append((yield from scheduler.run(("tx", "rx"), 1, ("next",))))

            env.process(cancel())
            env.run()
            self.assertEqual(results, [(1, 1, 2)])
            self.assertFalse(scheduler.owners)
            self.assertFalse(scheduler.waiters)

    def test_source_target_minimum_and_local_independence(self):
        config = CommunicationDomainConfig(
            inter_tx_bandwidth_bytes_per_s=50e9, inter_rx_bandwidth_bytes_per_s=25e9
        )
        self.assertEqual(transmission_service(config, 0, 1, 25000), 1e-6)
        self.assertEqual(transmission_service(config, 0, 0, 300000), 1e-6)
        self.assertEqual(
            CommunicationDomainConfig(
                inter_tx_bandwidth_bytes_per_s="400 Gb/s"
            ).inter_tx_bandwidth_bytes_per_s,
            50e9,
        )
        self.assertEqual(
            CommunicationDomainConfig(
                inter_tx_bandwidth_bytes_per_s="50 GB/s"
            ).inter_tx_bandwidth_bytes_per_s,
            50e9,
        )
        for value in (True, -1, float("inf"), "300"):
            with self.assertRaises((ConfigurationError, ValueError)):
                CommunicationDomainConfig(local_bandwidth_bytes_per_s=value)
        with self.assertRaises(ValueError):
            CommunicationDomainConfig(parallel_links=6)


class PlacementTest(unittest.TestCase):
    def test_automatic_and_override_placement_is_reproducible(self):
        from tests.protocol.support.execution import af_test_hardware
        from tests.protocol.support.config import _cluster
        from TokenSim.hardware.placement import build_topology_placement

        cluster = _cluster(a_tp=2, a_dp=1, f_tp=6, f_dp=1)
        for strategy, nodes in (("mixed", 1), ("dedicated", 2)):
            cluster.af.communication_domains = CommunicationDomainConfig(
                node_count=nodes,
                placement_strategy=strategy,
                device_indices={"a-pool:0": 1},
            )
            first = build_topology_placement(
                cluster, cluster.workers(), af_test_hardware()
            )
            second = build_topology_placement(
                cluster, cluster.workers(), af_test_hardware()
            )
            self.assertEqual(first, second)
            self.assertEqual(first.device_index(0), 1)
            self.assertEqual(len(set(first.device_index_by_worker.values())), 8)
            if strategy == "dedicated":
                self.assertTrue(
                    all(first.device_index(rank) // 8 == 1 for rank in range(2, 8))
                )

    def test_policy_conflicts_and_inventory_shortage_fail(self):
        from tests.protocol.support.execution import af_test_hardware
        from tests.protocol.support.config import _cluster
        from TokenSim.hardware.placement import build_topology_placement

        cluster = _cluster(a_tp=2, a_dp=1, f_tp=6, f_dp=1)
        for config in (
            CommunicationDomainConfig(node_count=1, placement_strategy="dedicated"),
            CommunicationDomainConfig(
                node_count=1, placement_strategy="mixed", device_indices={"f-pool:0": 0}
            ),
        ):
            cluster.af.communication_domains = config
            with self.assertRaises(ConfigurationError):
                build_topology_placement(cluster, cluster.workers(), af_test_hardware())


class EndpointBudgetTest(unittest.TestCase):
    def test_hop_latency_keeps_bytes_serialized_and_messages_in_flight(self):
        env = simpy.Environment()
        resources = EndpointResources(
            env, {"net": "c2c"}, ("a", "b", "c"), transfer_occupancy="wire"
        )
        rows, events = {}, []

        def move(index, target):
            keys = tuple(
                resources.format_key(key)
                for key, _ in resources.for_step("net", "a_to_f", ("a", target))
            )
            ready, start, end, injected = yield from resources.run_transfer(
                keys, 11, 10, (index,)
            )
            rows[target] = (ready, start, end, injected)
            events.append(
                RankTraceEvent(
                    0,
                    0,
                    0,
                    "decode",
                    "transfer",
                    keys[0],
                    ready,
                    start,
                    end,
                    start - ready,
                    end - start,
                    1,
                    1,
                    "analytical",
                    resource_ids=keys,
                    node_id=target,
                    details={"resource_occupancy_end_at": injected},
                )
            )

        for index, target in enumerate(("b", "c")):
            env.process(move(index, target))
        env.run(until=3)
        self.assertFalse(resources.scheduler.owners)
        env.run()
        self.assertEqual((rows["b"], rows["c"]), ((0, 0, 11, 1), (0, 1, 12, 2)))
        validate_resource_capacity(events, resources.capacities())
        metric = steady_metrics([], events, start=0, end=12)
        self.assertAlmostEqual(
            metric["resource_utilization"]["link:endpoint:c2c:a:tx"], 2 / 12
        )

    def test_disjoint_transfers_overlap_and_waiting_collective_releases(self):
        env = simpy.Environment()
        resources = EndpointResources(
            env, {"net": "c2c", "alias": "c2c"}, ("a", "b", "c", "d")
        )
        rows = {}

        def run(order, name, network, pair):
            keys = tuple(
                resources.format_key(key)
                for key, _ in resources.for_step(network, "a_to_f", pair)
            )
            rows[name] = yield from resources.scheduler.run(keys, 2, (order, name))

        for order, args in enumerate(
            (
                ("ab", "net", ("a", "b")),
                ("cd", "net", ("c", "d")),
                ("ad", "alias", ("a", "d")),
            )
        ):
            env.process(run(order, *args))
        env.run()
        self.assertEqual(
            (rows["ab"], rows["cd"], rows["ad"]), ((0, 0, 2), (0, 0, 2), (0, 2, 4))
        )
        keys = [
            resources.format_key(key)
            for key, _ in resources.for_step("net", "all_reduce", ("a", "b"))
        ]
        active = resources.scheduler.request(keys[:1], (0,))
        waiting = resources.scheduler.request(keys, (1,))
        env.run()
        self.assertTrue(active.acquired and not waiting.acquired)
        resources.scheduler.release(waiting)
        resources.scheduler.release(active)
        env.run()
        self.assertFalse(resources.scheduler.owners or resources.scheduler.waiters)
