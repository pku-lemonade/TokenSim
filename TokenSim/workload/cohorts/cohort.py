"""A workload that keeps requests resident across explicit forward passes."""

from TokenSim.af.execution.executor import Executor
from TokenSim.af.planning.batching import QuerySlice
from TokenSim.af.providers.operator_table import build_operator_table_af_providers
from TokenSim.af.runtime.admission import ResidentKV
from TokenSim.af.runtime.lpx_memory import memory_policies, validate_queries
from TokenSim.af.trace.metrics import AFTraceEvent
from TokenSim.config.validation import integer, boolean
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.llm.llm_request import Request
from TokenSim.trace.recorder import TraceRecorder
from TokenSim.trace.archive import ArchivedTraceRecorder
from .timing import CompletedTiming
from .history import StreamingTraceRecorder
from .prefill import CompletePrefill


class Cohort:
    """Schedule explicit query slices with a fixed resident KV reservation."""

    def __init__(
        self,
        env,
        runtime,
        *,
        trace=True,
        retain_trace=True,
        seed=42,
        providers=None,
        communication=None,
        metric_sink=None,
        recorder=None,
        fallback="analytical_only",
    ):
        if metric_sink is not None and (retain_trace or not trace):
            raise ConfigurationError(
                "streaming metrics require recording with trace retention disabled"
            )
        if metric_sink is not None and not callable(metric_sink):
            raise ConfigurationError("metric sink must be callable")
        self.env, self.runtime = env, runtime

        self._lpx_memory = memory_policies(runtime.hardware, runtime.workers)
        compute, transfer = providers or build_operator_table_af_providers(
            hardware=runtime.hardware,
            model=runtime.model,
            cluster_config=runtime.cluster,
            worker_configs=runtime.workers,
            placement=runtime.placement,
            dtype=runtime.model.activation_dtype,
            fallback=fallback,
        )
        if recorder is not None:
            if metric_sink is not None:
                raise ConfigurationError(
                    "a metric sink requires the streaming recorder"
                )
            self.trace = recorder
        elif metric_sink is not None:
            self.trace = StreamingTraceRecorder(trace, metric_sink)
        elif retain_trace:
            self.trace = ArchivedTraceRecorder(trace)
        else:
            self.trace = TraceRecorder(trace)
        self.retain_trace = retain_trace
        self.executor = Executor(
            env,
            runtime.cluster,
            runtime.workers,
            compute,
            transfer,
            runtime.model.model_id,
            runtime.model.activation_dtype,
            runtime.model.num_layers,
            runtime.model.hidden_size,
            runtime_plan=runtime.plan,
            model=runtime.model,
            moe_config=runtime.model.moe,
            trace_recorder=self.trace,
            random_seed=seed,
        )
        if communication is not None:
            if runtime.cluster.af.communication_resource_scope != "endpoint":
                raise ConfigurationError(
                    "shared serving communication requires endpoint scope"
                )
            if (
                communication.transfer_occupancy
                != runtime.cluster.af.endpoint_transfer_occupancy
            ):
                raise ConfigurationError(
                    "shared endpoint occupancy must match the serving configuration"
                )
            self.executor.resources.endpoint_resources = communication
        self.memory = ResidentKV(runtime.plan)
        self.requests = {}
        self._busy = set()
        self.owners = {owner.dp_rank: owner for owner in runtime.plan.request_owners}

        self.prefill = CompletePrefill(self, seed)
        self.worker_ids = {
            worker.physical_worker_ref.identity: index
            for index, worker in enumerate(runtime.workers)
        }
        self.completed_passes = 0

    def admit(
        self, request_id, dp_rank, *, maximum_context, current_context, session=None
    ) -> Request:
        integer(dp_rank, "serving DP rank")
        integer(maximum_context, "serving maximum context", minimum=1)

        validate_queries(self._lpx_memory, 1, maximum_context)
        if maximum_context > self.runtime.model.max_position_embeddings:
            raise ConfigurationError(
                "serving KV reservation exceeds the model context limit"
            )
        owner = self.owners.get(dp_rank)
        if owner is None:
            raise ConfigurationError(
                "serving request requires a configured scheduler owner"
            )
        integer(current_context, "current context")
        request = Request(
            request_id,
            current_context,
            max(1, maximum_context - current_context),
            self.runtime.plan.block_size,
            session=session,
            dp_rank=dp_rank,
            num_computed_tokens=current_context,
            af_a_owners={owner.domain: owner.instance},
            record_timing=False,
        )
        self.memory.admit(
            request_id,
            owner.domain,
            owner.instance,
            maximum_context=maximum_context,
            current_context=current_context,
        )
        self.requests[request_id] = request
        return request

    def _validate_request(self, request):
        if self.requests.get(request.id) is not request:
            raise ConfigurationError(
                f"request {request.id} is not resident in this cohort"
            )
        if request.id in self._busy:
            raise SimulationStateError(
                f"request {request.id} still has a pending forward"
            )
        return self.memory.leases[request.id]

    def forward(
        self,
        requests,
        *,
        phase="decode",
        query_tokens=1,
        context=None,
        emit_logits=True,
        include_host_submission=True,
    ):
        """Schedule a single owner batch and commit its slices only on success."""
        if phase not in {"prefill", "decode"}:
            raise ConfigurationError("serving phase must be prefill or decode")
        integer(query_tokens, "query tokens", minimum=1)
        boolean(include_host_submission, "include host submission")
        boolean(emit_logits, "emit logits")
        if not requests or len({r.dp_rank for r in requests}) != 1:
            raise ConfigurationError("a micro-batch requires one scheduler owner")
        ids = {r.id for r in requests}
        if len(ids) != len(requests):
            raise ConfigurationError("duplicate requests in a cohort forward")
        owner = self.owners.get(requests[0].dp_rank)
        slices = []
        for req in requests:
            lease = self._validate_request(req)
            if owner is None or (lease.domain, lease.instance) != (
                owner.domain,
                owner.instance,
            ):
                raise ConfigurationError(
                    "serving owner change requires an explicit KV handoff"
                )
            length = (
                context
                if context is not None
                else req.num_computed_tokens + query_tokens
            )
            integer(length, "forward KV context", minimum=query_tokens)
            if length > lease.maximum_context:
                raise ConfigurationError("forward exceeds admitted KV reservation")
            if length - query_tokens != lease.current_context:
                raise ConfigurationError(
                    "forward must continue from the committed KV context"
                )
            slices.append(QuerySlice(req, phase, length, query_tokens, emit_logits))

        tokens = query_tokens * len(slices)
        if phase == "decode":
            tokens = min(tokens, self.runtime.cluster.af.af_block_size)
        validate_queries(self._lpx_memory, tokens, max(s.context_len for s in slices))
        self._busy.update(ids)
        start = self.env.now
        try:
            if phase == "prefill" and self.runtime.plan.compressed_kv_layout is None:
                iteration = yield from self.prefill.run(owner, slices)
            else:
                iteration = yield from self._submit(
                    owner, slices, include_host_submission
                )
            for item in slices:
                req = item.request
                self.memory.commit(req.id, item.context_len)
                req.num_computed_tokens = item.context_len
                if item.is_prefill:
                    req.prefill_chunks += 1
                    req.prefill_len = item.context_len
                    req._append_tokens(item.scheduled_tokens)
                if emit_logits:
                    req.step(
                        self.env,
                        self.env.now - start,
                        len(slices),
                        output_tokens=1 if item.is_prefill else query_tokens,
                    )
            self.completed_passes += 1
            return iteration
        finally:
            self._busy.difference_update(ids)

    def _submit(self, owner, requests, include_host_submission):
        phase = requests[0].phase
        start = self.env.now
        graph_timing = None
        if (
            include_host_submission
            and self.runtime.cluster.af.compute_execution_mode == "cuda_graph"
        ):
            resources = self.executor.resources.host_resources_for(
                (owner.physical_worker,)
            )
            host_requests = [resource.request() for _, resource in resources]
            try:
                yield self.env.all_of(host_requests)
                graph_started = self.env.now
                yield self.env.timeout(self.runtime.cluster.af.graph_submit_us / 1e6)
                graph_timing = (
                    graph_started,
                    self.env.now,
                    tuple(key for key, _ in resources),
                )
            finally:
                for (_, resource), request in zip(resources, host_requests):
                    if request.triggered:
                        resource.release(request)
                    else:
                        request.cancel()
        iteration = self.executor.submit(
            self.worker_ids[owner.physical_worker], requests
        )
        if graph_timing is not None and self.trace.enabled:
            submitted, finished, resource_ids = graph_timing
            self.trace.record(
                AFTraceEvent(
                    iteration_id=iteration.iteration_id,
                    block_id=-1,
                    layer_id=-1,
                    phase=phase,
                    event_type="host_submit",
                    operation="cuda_graph_submit",
                    resource_id=resource_ids[0],
                    resource_ids=resource_ids,
                    ready_at=start,
                    start_at=submitted,
                    end_at=finished,
                    queue_duration=submitted - start,
                    service_duration=finished - submitted,
                    request_count=len(requests),
                    token_count=sum(row.scheduled_tokens for row in requests),
                    source_id="assumption:cuda_graph_submit",
                    match_type="analytical",
                    node_id=f"i{iteration.iteration_id}:cuda_graph_submit",
                    details={"timing_scope": "host_submission"},
                )
            )
        yield from self.executor.run_iteration(iteration)
        self.finish_trace(iteration.iteration_id)
        return iteration

    def finish_trace(self, iteration_id):
        if self.trace.enabled and isinstance(self.trace, StreamingTraceRecorder):
            self.trace.release_iteration(iteration_id)
        elif self.trace.enabled and not self.retain_trace:
            for index in self.trace.iteration_event_indices[iteration_id]:
                self.trace.events[index] = CompletedTiming.from_event(
                    self.trace.events[index]
                )

    def release(self, request):
        self._validate_request(request)
        self.memory.release(request.id)
        request.release_logical_blocks()
        del self.requests[request.id]

    def summary(self):
        compute = self.executor.compute_provider
        return {
            "memory": self.memory.summary(),
            "passes": self.completed_passes,
            "prefill_operator_stats": self.prefill.stats_dict(),
            "resource_capacities": self.executor.resources.resource_capacities(),
            "operator_stats": (
                compute.stats_dict() if hasattr(compute, "stats_dict") else {}
            ),
        }
