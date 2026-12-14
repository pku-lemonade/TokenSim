"""Simulation engine, worker pools and request dispatch."""

from __future__ import annotations

from TokenSim.kv_transfer.connectors.base import flatten_connectors
from TokenSim.config.simulation import SimulationConfig
import logging
import simpy
from TokenSim.config.config import ClusterConfig, KVTransferConfig, ParallelConfig
from TokenSim.config.workload_config import WorkloadConfig
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.kv_transfer import ConnectorStats
from TokenSim.hardware import HardwareContext
from TokenSim.deployment import Deployment
from TokenSim.deployment.compiler import compile_plan
from TokenSim.llm.llm_request import Request, RequestStatus
from TokenSim.placement import (
    BalancedLoadWorkerPool,
    DataParallelWorkerPool,
    LeastGpuMemoryWorkerPool,
    RoundRobinWorkerPool,
)
from TokenSim.placement.policies import replica_key
from TokenSim.moe import build_expert_placement
from TokenSim.config.model_config import ModelSpec
from .messages import Task, Worker, RequestCompletionDebugPrinter
from .worker import LLMWorker
from .workers import initialize_workers
from TokenSim.af.trace.metrics import summarize_iteration
from .replicas import validate_layouts, validate_request_capacity

logger = logging.getLogger(__name__)


class LLMEngine(Worker):
    def __init__(
        self,
        env: simpy.Environment,
        kv_transfer_config: KVTransferConfig,
        model_spec: ModelSpec,
        cluster_config: ClusterConfig,
        hardware: HardwareContext,
        parallel_config: ParallelConfig | None = None,
        config: SimulationConfig | None = None,
        workload_config: WorkloadConfig | None = None,
        af_compute_provider=None,
        af_transfer_provider=None,
        af_dtype: str | None = None,
        plan=None,
    ):
        config = config or SimulationConfig()
        if config.dp_lockstep and cluster_config.af.enabled:
            raise ConfigurationError(
                "dp_lockstep cannot be combined with AF execution; "
                "AF replicas synchronize through their execution DAG"
            )
        self.config = config
        self.workload_config = workload_config or WorkloadConfig()
        from TokenSim.llm.request_time import TimingRecorder

        self.timing_recorder = TimingRecorder()
        super().__init__(env, -1)

        pool_type_map = {
            "round_robin": RoundRobinWorkerPool,
            "least_gpu_memory": LeastGpuMemoryWorkerPool,
            "balanced_load": BalancedLoadWorkerPool,
        }
        self.hardware = hardware
        self.parallel_config = cluster_config.effective_parallel_config(parallel_config)
        self.debug_printer = RequestCompletionDebugPrinter(config.debug_print)
        self.model_spec = model_spec
        self.moe_config = self.model_spec.moe
        self.expert_placement = build_expert_placement(
            self.moe_config,
            self.parallel_config,
            total_layers=self.model_spec.num_layers,
        )
        self.latency_backend_type = config.latency_backend_type
        self.latency_fallback = config.latency_fallback
        self.max_num_batched_tokens = config.max_num_batched_tokens

        worker_configs = cluster_config.workers(self.parallel_config)
        validate_layouts(
            cluster_config,
            worker_configs,
            model_spec,
            self.parallel_config,
            config,
            kv_transfer_config,
        )
        self.plan = plan or compile_plan(
            model_spec,
            Deployment.from_cluster(cluster_config),
            hardware=hardware,
            config=config,
            parallel=self.parallel_config,
        )
        self.placement = self.plan.topology
        self.cluster_config = cluster_config
        initialize_workers(
            self,
            kv_transfer_config,
            worker_configs,
            af_compute_provider,
            af_transfer_provider,
            af_dtype,
        )

        self.prefill_workers = self._build_worker_pool(
            [
                worker
                for worker in self.request_workers
                if worker.role in ("hybrid", "prefill")
                if self._is_schedulable_worker(worker)
            ],
            pool_type_map[config.prefill_worker_pool_type],
        )
        self.decode_workers = self._build_worker_pool(
            [
                worker
                for worker in self.request_workers
                if worker.role in ("hybrid", "decode")
                if self._is_schedulable_worker(worker)
            ],
            pool_type_map[config.decode_worker_pool_type],
        )

        self.connector_stats = ConnectorStats()
        # First exception raised by a worker step (e.g. MissingOperatorDataError
        # under table_only); the simulation stops and the caller re-raises it.
        self.failure: tuple[int, Exception] | None = None
        self.failure_event = self.env.event()
        self.router = None
        if config.router_policy == "consistent_hash":
            from TokenSim.placement.consistent_hash import ConsistentHashRouter

            self.router = ConsistentHashRouter(
                self.prefill_workers.workers, backend_url=config.router_backend_url
            )
        elif config.router_policy == "fixed_mapping":
            from TokenSim.placement.consistent_hash import FixedWorkerRouter

            self.router = FixedWorkerRouter(
                self.prefill_workers.workers,
                config.router_mapping or {},
                backend_url=config.router_backend_url,
            )
        elif config.router_policy != "none":
            raise ConfigurationError(
                f"unsupported router policy: {config.router_policy}"
            )
        self.dp_coordinator = None
        if config.dp_lockstep:
            from .serving_domains import build_dp_coordinator

            self.dp_coordinator = build_dp_coordinator(self)
        self.trace_session = None
        from TokenSim.kv_transfer.transport.uniform import build_pd_handoff

        self.pd_handoff = build_pd_handoff(self, kv_transfer_config)
        if config.trace.enabled:
            from TokenSim.trace.session import TraceSession

            self.trace_session = TraceSession(self)
        self.cache_controller = None
        if config.cache_policy != "apc":
            from TokenSim.kv_transfer.policies.native import NativeCacheController

            self.cache_controller = NativeCacheController(self)
        from TokenSim.kv_transfer.policies.uniform import attach_uniform_controller

        attach_uniform_controller(self)
        self.action = self.env.process(self.run())

    def record_worker_failure(self, worker_id: int, error: Exception) -> None:
        if self.failure is None:
            self.failure = (worker_id, error)
            if not self.failure_event.triggered:
                self.failure_event.succeed(self.failure)

    def raise_if_failed(self) -> None:
        """Re-raise the worker exception that stopped the simulation, if any."""
        if self.failure is not None:
            worker_id, error = self.failure
            raise SimulationStateError(f"worker {worker_id} failed: {error}") from error

    def start_debug_clock(self, wall_start: float | None = None) -> None:
        self.debug_printer.start(wall_start)

    def record_request_completion(self, event: str, request: Request) -> None:
        self.debug_printer.record(event, request, self.env.now)

    def reset_profile_stats(self) -> None:
        """Reset counters after warmup while retaining caches and routing affinity."""
        from TokenSim.kv_transfer.connectors.metadata import ConnectorStats
        from TokenSim.moe.stats import MoEStats
        from TokenSim.mooncake.metrics import MooncakeStats
        from TokenSim.parallel import ParallelStats

        self.timing_recorder.reset()
        if self.trace_session is not None:
            self.trace_session.set_run_phase("profiling")
        reset_af = getattr(self.af_compute_provider, "reset_profile_stats", None)
        if reset_af is not None:
            reset_af()
        self.connector_stats = ConnectorStats()
        if self.router is not None:
            self.router.reset_stats()
        if self.dp_coordinator is not None:
            self.dp_coordinator.reset_stats()
        seen_mooncake_stats: set[int] = set()
        for worker in self.workers:
            if hasattr(worker, "operation_resolver"):
                from TokenSim.latency.operator_table.stats import OperatorStats

                worker.operation_resolver.stats = OperatorStats()
                worker.missing_report = worker.operation_resolver.stats.missing
        for worker in self.request_workers:
            worker.preempted_cnt = 0
            stats = getattr(worker.scheduler, "stats", None)
            if stats is not None:
                for key in stats:
                    stats[key] = 0
            worker.parallel_communicator.stats = ParallelStats()
            latency_backend = getattr(worker, "latency_backend", None)
            if hasattr(latency_backend, "reset_profile_stats"):
                latency_backend.reset_profile_stats()
            if hasattr(latency_backend, "moe_stats"):
                previous = latency_backend.moe_stats
                latency_backend.moe_stats = MoEStats(
                    expert_placement=previous.expert_placement,
                    effective_moe_config=previous.effective_moe_config,
                )
            for connector in flatten_connectors(worker.connector):
                capture = getattr(connector, "capture_profile_baseline", None)
                if capture is not None:
                    capture()
                old_stats = getattr(connector, "stats", None)
                if old_stats is not None:
                    connector.stats = ConnectorStats(
                        producer_count=old_stats.producer_count,
                        consumer_count=old_stats.consumer_count,
                        both_count=old_stats.both_count,
                    )
                mooncake_stats = getattr(connector, "mooncake_stats", None)
                if mooncake_stats is None or id(mooncake_stats) in seen_mooncake_stats:
                    continue
                seen_mooncake_stats.add(id(mooncake_stats))
                preserved_tiers = list(mooncake_stats.offload_tiers)
                preserved_profiles = list(mooncake_stats.offload_profiles)
                fresh_stats = MooncakeStats(
                    offload_tiers=preserved_tiers,
                    offload_profiles=preserved_profiles,
                    pending_async_jobs=mooncake_stats.pending_async_jobs,
                    storage_metrics=mooncake_stats.storage_metrics.reset(),
                )
                for field_name in fresh_stats.__dataclass_fields__:
                    setattr(
                        mooncake_stats, field_name, getattr(fresh_stats, field_name)
                    )
        for pool_name in ("prefill_workers", "decode_workers"):
            pool = getattr(self, pool_name, None)
            if pool is None:
                continue
            pool.reset_stats()

    def validate_request_capacity(self, requests: list[Request]) -> None:
        validate_request_capacity(self, requests)

    def _build_worker_pool(self, workers, pool_cls):
        if len({replica_key(worker) for worker in workers}) > 1:
            return DataParallelWorkerPool(
                workers,
                pool_cls,
                sticky_sessions=getattr(
                    getattr(self, "config", None), "sticky_sessions", False
                ),
            )
        return pool_cls(workers)

    def _is_schedulable_worker(self, worker: LLMWorker) -> bool:
        if self.af_runtime_plan is not None and worker.af_runtime_bindings:
            return any(
                binding.is_scheduler_leader for binding in worker.af_runtime_bindings
            )
        if worker.parallel_config.world_size == 1:
            return True
        return worker.tp_rank == 0 and worker.pp_rank == 0

    def run(self):
        while True:
            msg = yield self.msg_queue.get()
            match msg.task:
                case Task.ADD:
                    self._send_to_prefill_worker(msg.requests)
                case Task.STOP:
                    self._broadcast_stop()
                    break

    def add_requests(self, requests: list[Request]):
        self.send_task(self, Task.ADD, requests)

    def add_requests_burst(self, requests: list[Request]):
        self._send_to_prefill_worker(requests)

    def _send_to_prefill_worker(self, requests: list[Request] | None) -> None:
        requests = [req for req in requests or [] if not req.cancel_requested]
        if not requests:
            return
        for request in requests:
            if self.router is None:
                worker = self.prefill_workers.select_prefill_worker(request)
            else:
                worker = self.router.select(request)
                self.prefill_workers.record_placement(worker)
            if worker.execution_domain is not None:
                request.dp_domain, request.dp_rank = replica_key(worker)
            self.send_task(worker, Task.ADD, [request])

    def cancel_requests(self, requests: list[Request]) -> list[simpy.Event]:
        events = []
        for req in requests:
            already_requested = req.cancel_requested
            event = req.request_cancel(self.env)
            events.append(event)
            if req.is_done or already_requested:
                continue
            if self.pd_handoff is not None and self.pd_handoff.cancel(req):
                continue
            if not req.cancel_pending_worker_ids:
                req.acknowledge_cancel(self.env)
            for worker_id in sorted(req.cancel_pending_worker_ids):
                self.send_task(self.workers[worker_id], Task.CANCEL, [req])
        return events

    def _broadcast_stop(self) -> None:
        for worker in self.request_workers:
            self.send_task(worker, Task.STOP)

    def dispatch_prefill_to_decode(
        self,
        sender: LLMWorker,
        requests: list[Request],
    ) -> None:
        if not requests:
            return
        if self.pd_handoff is not None:
            self.pd_handoff.dispatch(sender, requests)
            return
        from TokenSim.kv_transfer.transport.legacy import dispatch_legacy_handoff

        dispatch_legacy_handoff(self, sender, requests)

    def attach_trace(self, session):
        if self.af_runtime_plan is not None:
            self.executor.trace_observer = session.af
            self.executor.trace.event_transform = session.af.record

    def record_af_iteration(self, iteration) -> None:
        """Keep aggregates here; complete trace events remain owned by the recorder."""
        if iteration.run_phase == "warmup":
            self.af_warmup_iteration_count += 1
        else:
            self.af_iteration_count += 1
            if self.executor.trace.enabled:
                self.af_iteration_summaries.append(
                    dict(
                        summarize_iteration(self.executor.trace, iteration),
                        run_phase=iteration.run_phase,
                    )
                )
        if self.trace_session is not None:
            self.trace_session.af.finish(iteration)

    def af_runtime_summary(self):
        if self.af_runtime_plan is None:
            return None
        return self.af_runtime_plan.summary(self.af_replica_block_managers)
