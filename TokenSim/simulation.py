"""One SimPy environment and execution lifecycle per simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
import time

import simpy

from TokenSim.config.config import KVTransferConfig, ParallelConfig
from TokenSim.config.simulation import SimulationConfig
from TokenSim.config.validation import number
from TokenSim.deployment import Deployment
from TokenSim.deployment.compiler import compile_plan
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.execution.lifecycle import request_observation_duration, run_simulation
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.model import ModelSpec
from TokenSim.progress import TqdmManager
from TokenSim.reporting import RunReport, export_result, write_failure
from TokenSim.results import LLMResult
from TokenSim.workload.agentx_replay import AgentXReplay
from TokenSim.workload.agentx_support.parser import iter_trace_graphs
from TokenSim.workload.agentx_support.logs import ReplayLogs
from TokenSim.workload.source import get_requests, LLMSource
from TokenSim.workload.spec import Workload


@dataclass(frozen=True, slots=True, kw_only=True)
class Simulation:
    """Reusable inputs for an isolated run. No engine state survives on this object."""

    model: ModelSpec
    deployment: Deployment
    workload: Workload
    config: SimulationConfig = field(
        default_factory=lambda: SimulationConfig(batching="paged-attn")
    )
    results_path: str | Path = Path("results")
    hardware: HardwareContext | None = None
    parallel: ParallelConfig | None = None
    kv_transfer: KVTransferConfig | None = None
    sim_time: float | None = None

    def run(self) -> LLMResult:
        return self.execute().result

    def execute(
        self,
        *,
        preloaded_agentx_traces=None,
        compute_provider=None,
        transfer_provider=None,
        dtype=None,
        verbose="none",
        program_id=0,
        print_summary=False,
    ) -> LLMEngine:
        """Run once and expose the engine to callers that need detailed diagnostics."""
        from TokenSim.af.providers.queries import resolve_af_latency_providers

        if self.sim_time is not None:
            number(self.sim_time, "sim_time", positive=True)
        hardware = self.hardware or HardwareContext.load()
        plan = compile_plan(
            self.model,
            self.deployment,
            hardware=hardware,
            config=self.config,
            parallel=self.parallel,
        )
        cluster = plan.cluster
        if cluster.af.enabled:
            if self.config.runtime_memory_profile is not None:
                raise ConfigurationError(
                    "runtime memory profiles currently require ordinary workers"
                )
            compute_provider, transfer_provider = resolve_af_latency_providers(
                cluster.af, compute_provider, transfer_provider
            )
        workload = self.workload
        engine = LLMEngine(
            env=simpy.Environment(),
            hardware=hardware,
            cluster_config=cluster,
            plan=plan,
            model_spec=self.model,
            workload_config=workload.config,
            parallel_config=self.parallel,
            kv_transfer_config=cluster.effective_kv_transfer(self.kv_transfer),
            config=self.config,
            af_compute_provider=compute_provider,
            af_transfer_provider=transfer_provider,
            af_dtype=dtype,
        )
        run = RunReport(
            results_path=Path(self.results_path),
            qps=(
                float("inf")
                if workload.config.distribution == "burst"
                else workload.config.qps
            ),
            batching=self.config.batching,
            agentx_concurrency=(
                workload.agentx_concurrency
                if workload.workload_type == "agentx_weka"
                else None
            ),
        )
        progress = TqdmManager(verbose=verbose, program_id=program_id)
        return _execute(
            engine,
            workload,
            run,
            progress,
            self.sim_time,
            preloaded_agentx_traces,
            print_summary,
        )


def _execute(
    engine, workload, run, progress, sim_time, preloaded_agentx_traces, print_summary
):
    env = engine.env
    config = engine.config
    workload_config = workload.config
    model = engine.model_spec
    if engine.cache_controller is not None:
        engine.cache_controller.configure_log(run.results_path)
    replay = logs = None
    requests = []
    if workload.workload_type == "agentx_weka":
        if any(
            getattr(workload, name, None) is not None
            for name in ("trace_timestamp_scale", "trace_target_qps")
        ):
            raise ConfigurationError(
                "trace timestamp scaling applies to ordinary request datasets"
            )
        if not workload.dataset_path:
            raise ConfigurationError("agentx_weka requires --dataset_path")
        if (
            workload.dataset_skip_count < 0
            or workload.agentx_trace_count is not None
            and workload.agentx_trace_count <= 0
        ):
            raise ConfigurationError(
                "trace skip must be nonnegative and trace count positive"
            )
        graphs = preloaded_agentx_traces
        if graphs is None:
            stop = (
                None
                if workload.agentx_trace_count is None
                else workload.dataset_skip_count + workload.agentx_trace_count
            )
            graphs = list(
                islice(
                    iter_trace_graphs(workload.dataset_path),
                    workload.dataset_skip_count,
                    stop,
                )
            )
        if not graphs:
            raise ConfigurationError("AgentX selection contains no trace graphs")
        if engine.trace_session is not None:
            engine.trace_session.run_phase = (
                "warmup" if workload.agentx_warmup else "profiling"
            )
        replay_class = AgentXReplay
        replay_options = {}
        if getattr(workload, "agentx_root_arrivals", None):
            from TokenSim.workload.open_agentx import OpenRootReplay

            replay_class = OpenRootReplay
            replay_options["root_arrivals"] = workload.agentx_root_arrivals
        replay = replay_class(
            env,
            engine,
            graphs,
            block_size=config.block_size,
            concurrency=workload.agentx_concurrency,
            profile_duration=workload.agentx_profile_duration,
            workload_seed=(
                workload.random_seed
                if workload.agentx_workload_seed is None
                else workload.agentx_workload_seed
            ),
            warmup=workload.agentx_warmup,
            issue_mode=workload.agentx_issue_mode,
            system_idle_cap=(
                workload.agentx_idle_gap_cap
                if workload.agentx_idle_gap_cap > 0
                else None
            ),
            grace_period=workload.agentx_grace_period,
            cancellation_timeout=workload.agentx_cancellation_timeout,
            warmup_requests_per_lane=workload.agentx_warmup_requests_per_lane,
            warmup_grace_period=workload.agentx_warmup_grace_period,
            tree_idle_cap=(
                workload.agentx_tree_idle_cap
                if workload.agentx_tree_idle_cap > 0
                else None
            ),
            **replay_options,
        )
        progress.set_total(
            sum(g.request_count for g in graphs) * workload.agentx_concurrency
        )
        probe = replay.capacity_request(sim_time=sim_time)
        if probe is not None:
            engine.validate_request_capacity([probe])
            probe.release_logical_blocks()
        logs = ReplayLogs(run.results_path / "replay", engine)
        replay.event_sink = lambda record: logs.write("events", record)
        replay.request_sink = lambda record: logs.write("requests", record)
        source = env.process(replay.run())
        env.process(logs.monitor(env, replay))
    else:
        requests, _, _ = get_requests(
            workload,
            workload_config,
            config.block_size,
            lambda count: progress.update(count),
            num_experts=model.moe.num_experts,
        )
        progress.set_total(len(requests))
        engine.validate_request_capacity(requests)
        source = env.process(
            LLMSource(
                env,
                engine,
                requests,
                run.qps,
                workload_config.distribution,
                random_seed=workload.random_seed,
            )
        )
    wall_start = time.perf_counter()
    engine.start_debug_clock(wall_start)
    error = None
    try:
        run.termination_reason = run_simulation(
            engine, source, replay=replay, sim_time=sim_time
        )
    except Exception as exc:
        error = exc
        run.termination_reason = "failed"
    finally:
        if logs:
            try:
                logs.snapshot(env, replay)
            except Exception as exc:
                if error is None:
                    error = exc
                    run.termination_reason = "failed"
            logs.close()
    wall_time = time.perf_counter() - wall_start
    if replay:
        requests = replay.requests
        run.agentx_metadata = replay.runtime_metadata()
        run.agentx_metadata.update(
            random_seed=workload.random_seed,
            phase=replay.phase,
            partial=run.termination_reason != "completed",
        )
        duration = replay.metric_observation_duration or replay.profile_elapsed
    else:
        duration = request_observation_duration(requests, env.now)
    unfinished = (
        replay.unfinished_request_ids
        if replay
        else [r.id for r in requests if not r.is_done]
    )
    if unfinished and run.termination_reason == "completed":
        error = SimulationStateError("event queue exhausted with unfinished requests")
        run.termination_reason = "event_queue_exhausted"
    run.failure = str(error) if error else None
    if error or run.termination_reason != "completed":
        write_failure(run, env, engine, unfinished, error)
    engine.result = export_result(
        run=run,
        g_time=engine.timing_recorder.timing,
        engine=engine,
        cluster=engine.cluster_config,
        duration=duration,
        request_count=len(requests),
        requests=requests,
        prefill_lens=[r.prefill_len for r in requests],
        decode_lens=[r.decode_len for r in requests],
        notdone=unfinished,
        simulator_wall_time=wall_time,
        print_summary=print_summary,
    )
    if error:
        raise error
    if engine.cache_controller is not None:
        engine.cache_controller.write_summary(run.results_path)
    return engine
