"""Write result JSON, missing operator shapes and failure diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from TokenSim.config.config import ClusterConfig
from TokenSim.operator_data.coverage import MissingShapeReport
from TokenSim.results import LLMResult, MetricData
from TokenSim.workload.request import Request
from TokenSim.workload.request_time import LLMTime, RequestSample

from .console import print_all_stats
from .metrics import RunReport, agentx_metrics, slo_report
from .protocol import get_af_stats
from .request_metrics import RequestLatencies
from .stats import (
    get_cache_capacity_stats,
    get_connector_stats,
    get_l3_services,
    get_latency_stats,
    get_moe_stats,
    get_mooncake_stats,
    get_parallel_stats,
    get_prefix_reuse_stats,
)

if TYPE_CHECKING:
    from TokenSim.scheduler.engine import LLMEngine


def export_result(
    run: RunReport,
    g_time: LLMTime,
    engine: LLMEngine,
    cluster: ClusterConfig,
    request_count: int,
    prefill_lens: list[int],
    decode_lens: list[int],
    requests: list[Request | RequestSample],
    notdone: list[int],
    duration: float,
    simulator_wall_time: float = 0,
    *,
    print_summary: bool = False,
):
    samples = RequestLatencies.finished(requests)
    # AgentX measures completed calls through the grace period. An ordinary run
    # counts every token generated before its cutoff, including partial requests.
    if run.agentx_concurrency is not None:
        requests = samples.completed

    result = LLMResult(
        qps=run.qps if math.isfinite(run.qps) else None,
        arrival_distribution=getattr(
            getattr(engine, "workload_config", None), "distribution", None
        ),
        cluster=cluster,
        request_time=MetricData.from_list(samples.end_to_end),
        prefill_time=MetricData.from_list(samples.first_token),
        decode_time=MetricData.from_list([t for t in samples.tpot if t is not None]),
        request_count=request_count,
        prefill_lens=prefill_lens,
        decode_lens=decode_lens,
        batching=run.batching,
        duration=duration,
        simulator_wall_time=simulator_wall_time,
        simulated_time=duration,
        simulation_elapsed_s=engine.env.now,
        output_qps=len(samples.completed) / duration if duration else 0,
        output_token_ps=(
            sum(r.generation_idx for r in requests) / duration if duration else 0
        ),
        notdone=notdone,
        termination_reason=run.termination_reason,
        failure=run.failure,
        preemption_count=sum(worker.preempted_cnt for worker in engine.workers),
        recomputation_count=sum(req.recomputation_count for req in requests),
        recomputed_tokens=sum(req.recomputed_tokens_total for req in requests),
        recompute_service_time=sum(req.recompute_service_time for req in requests),
        prefill_chunk_count=sum(req.prefill_chunks for req in requests),
        max_num_batched_tokens=getattr(engine, "max_num_batched_tokens", None),
        router_stats=(
            engine.router.describe() if getattr(engine, "router", None) else None
        ),
        dp_step_stats=(
            engine.dp_coordinator.describe()
            if getattr(engine, "dp_coordinator", None)
            else None
        ),
        scheduler_stats=[
            {
                "worker_id": w.id,
                "long_prefill_token_threshold": getattr(
                    getattr(w, "scheduler", None), "long_prefill_token_threshold", None
                ),
                "prefill_schedule_interval": getattr(
                    w, "prefill_schedule_interval", None
                ),
                "counts": dict(getattr(getattr(w, "scheduler", None), "stats", {})),
            }
            for w in engine.workers
        ],
        **get_prefix_reuse_stats(requests),
        **get_connector_stats(engine),
        **get_parallel_stats(engine),
        **get_cache_capacity_stats(engine),
        **get_moe_stats(engine),
        l3_services=get_l3_services(engine),
        **get_mooncake_stats(engine),
        **get_latency_stats(engine),
        **get_af_stats(engine),
        agentx_metrics=agentx_metrics(
            run,
            samples,
            duration,
            num_gpus=len(engine.workers),
        ),
        slo=slo_report(
            getattr(engine, "workload_config", None),
            samples.first_token,
            samples.tpot,
            duration,
        ),
    )

    results_path = Path(run.results_path)
    results_path.mkdir(parents=True, exist_ok=True)

    handoff = getattr(engine, "pd_handoff", None)
    if handoff is not None and (report := handoff.report()) is not None:
        result.pd_transport = report
        (results_path / "pd_transport.json").write_text(
            json.dumps(result.pd_transport, indent=2, allow_nan=False) + "\n"
        )

    if engine.trace_session is not None:
        result.trace = engine.trace_session.export(
            results_path,
            termination=run.termination_reason,
            result_name=run.result_name,
        )
    result_dict = result.to_dict()
    result_file = results_path / run.result_name
    with open(result_file, "w") as f:
        json.dump(result_dict, f, indent=4, allow_nan=False)
    if result.operator_missing_shape_groups:
        # Shapes the tables could not answer, grouped by table and discrete key
        # with the requested axis ranges: the collection checklist for the next
        # profiling run on the target device (compute and communication alike).
        missing_file = results_path / f"missing_shapes_{run.qps}.json"
        with open(missing_file, "w") as f:
            json.dump(_missing_shape_report(engine), f, indent=2)
    if print_summary and samples.completed and duration > 0:
        print_all_stats(g_time, samples, result, result_dict)
    return result


def _missing_shape_report(engine: LLMEngine) -> dict[str, Any]:
    report = MissingShapeReport()
    for worker in getattr(engine, "workers", []):
        worker_report = getattr(worker, "missing_report", None)
        if worker_report is not None:
            report = report.merge(worker_report)
    return report.to_dict()


def write_failure(run, env, engine, unfinished, error):
    path = Path(run.results_path)
    path.mkdir(parents=True, exist_ok=True)
    diagnostic = {
        "termination_reason": run.termination_reason,
        "simulation_time": env.now,
        "failure": str(error) if error else None,
        "unfinished_request_ids": unfinished,
        "unfinished_af_iterations": (
            engine.executor.unfinished_snapshot()
            if getattr(engine, "executor", None) is not None
            else []
        ),
        "workers": [
            {
                "worker_id": w.id,
                "running": [
                    r.id for r in getattr(getattr(w, "scheduler", None), "running", [])
                ],
                "waiting": [
                    r.id for r in getattr(getattr(w, "scheduler", None), "waiting", [])
                ],
            }
            for w in engine.workers
        ],
    }
    (path / "failure.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    if error:
        with (path / "failed.txt").open("a") as stream:
            stream.write(str(error) + "\n")
