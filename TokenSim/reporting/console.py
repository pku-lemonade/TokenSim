"""Human-readable simulation statistics."""

from __future__ import annotations

from typing import Any

from TokenSim.results import LLMResult, MetricData
from TokenSim.workload.request_time import LLMTime

from .request_metrics import RequestLatencies
from .stats import analytical_share_by_table


def print_all_stats(
    g_time: LLMTime,
    samples: RequestLatencies,
    result: LLMResult,
    stats: dict[str, Any],
):
    """Report the same observation window and aggregates used for JSON."""
    print_metrics(
        result.request_time,
        result.prefill_time,
        result.decode_time,
        MetricData.from_list(
            [r.decode_time_max for r in samples.completed if r.generation_idx > 1]
        ),
        MetricData.from_list(g_time.prefill_idle),
        MetricData.from_list(g_time.decode_idle),
    )
    print_latency_stats(samples.first_token, [t for t in samples.tpot if t is not None])
    print_throughput_stats(result)
    print(f"Total preemptions: {result.preemption_count}")
    print_prefix_reuse_stats(stats)
    print_connector_stats(stats)
    print_mooncake_stats(stats)
    print_parallel_stats(stats)
    print_moe_stats(stats)
    print_operator_latency_stats(stats)
    print_slo_stats(result.slo)


def print_metrics(
    request_time: MetricData,
    prefill_time: MetricData,
    decode_time: MetricData,
    decode_max_time: MetricData,
    prefill_idle_time: MetricData,
    decode_idle_time: MetricData,
):
    """Print aggregate timing metrics.

    Args:
        request_time: End-to-end request timing metric.
        prefill_time: Prefill processing timing metric.
        decode_time: Decode processing timing metric.
        decode_max_time: Maximum decode timing metric.
        prefill_idle_time: Prefill worker idle-time metric.
        decode_idle_time: Decode worker idle-time metric.
    """
    print(f"{request_time=}")
    print(f"{prefill_time=}")
    print(f"{decode_time=}")
    print(f"{decode_max_time=}")
    print(f"{prefill_idle_time=}")
    print(f"{decode_idle_time=}")


def print_latency_stats(prefill_latency: list[float], decode_latency: list[float]):
    for phase, values in (("prefill", prefill_latency), ("decode", decode_latency)):
        if values:
            print(f"Average {phase} latency: {sum(values) / len(values)}")
            print(f"Max {phase} latency: {max(values)}")
            print(f"Min {phase} latency: {min(values)}")


def print_throughput_stats(result: LLMResult):
    print(f"total time: {result.duration}")
    print(
        f"Throughput: {result.output_qps} r/s, {result.output_token_ps} output token/s"
    )


def print_prefix_reuse_stats(stats):
    print(
        "Prefix cache: "
        + f"hit_blocks={stats['reuse_hit_blocks']}, "
        + f"miss_blocks={stats['reuse_miss_blocks']}, "
        + f"hit_tokens={stats['reuse_hit_tokens']}, "
        + f"effective_prefill_tokens={stats['effective_prefill_tokens']}, "
        + f"hit_rate={stats['prefix_cache_hit_rate']}"
    )


def print_connector_stats(stats):
    if not stats:
        return
    print(
        "KV connector: "
        + f"transfers={stats['connector_transfer_count']}, "
        + f"blocks={stats['connector_transfer_blocks']}, "
        + f"bytes={stats['connector_transfer_bytes']}, "
        + f"latency={stats['connector_transfer_latency']}, "
        + f"load_wait={stats['connector_load_wait_time']}, "
        + f"save_wait={stats['connector_save_wait_time']}"
    )


def print_mooncake_stats(stats):
    if not (
        stats.get("mooncake_get_count")
        or stats.get("mooncake_put_count")
        or stats.get("mooncake_transferred_bytes")
    ):
        return
    print(
        "Mooncake: "
        + f"gets={stats['mooncake_get_count']}, "
        + f"puts={stats['mooncake_put_count']}, "
        + f"hits={stats['mooncake_store_hit_count']}, "
        + f"misses={stats['mooncake_store_miss_count']}, "
        + f"mem_hits={stats['mooncake_memory_tier_hit_count']}, "
        + f"disk_hits={stats['mooncake_disk_tier_hit_count']}, "
        + f"ssd_read_blocks={stats['mooncake_ssd_read_blocks']}, "
        + f"ssd_write_blocks={stats['mooncake_ssd_write_blocks']}, "
        + f"bytes={stats['mooncake_transferred_bytes']}, "
        + f"latency={stats['mooncake_transfer_latency']}"
    )


def print_parallel_stats(stats):
    config = stats.get("parallel_config", {})
    groups = stats.get("parallel_groups", {})
    print(
        "Parallel: "
        + f"config={config}, "
        + f"ranks={stats.get('parallel_actual_rank_count')}/"
        + f"{stats.get('parallel_expected_rank_count')}, "
        + f"dp_placements={stats.get('parallel_dp_placement_counts')}, "
        + f"tp_group={groups.get('tp_group_fan')}@{groups.get('tp_group_link')}, "
        + f"ep_group={groups.get('ep_group_size')}x{groups.get('ep_group_count')}@{groups.get('ep_group_link')}, "
        + f"sync_events={stats.get('parallel_sync_event_count', 0)}, "
        + f"sync_latency={stats.get('parallel_latency_total', 0)}"
    )


def print_moe_stats(stats):
    config = stats.get("effective_moe_config", {})
    if not config.get("is_moe_model", False):
        print("MoE: disabled")
        return
    all2all = stats.get("parallel_ep_all2all_latency", 0.0)
    print(
        "MoE: "
        + f"experts={config.get('num_experts')}, "
        + f"top_k={config.get('num_experts_per_tok')}, "
        + f"ep_ranks={stats.get('moe_ep_rank_count')}, "
        + f"imbalance={stats.get('moe_expert_load_imbalance_ratio')}, "
        + f"compute_latency={stats.get('moe_compute_latency')}, "
        + f"all2all_latency={all2all}, "
        + f"straggler_latency={stats.get('moe_straggler_latency')}"
    )


def print_operator_latency_stats(stats):
    backends = stats.get("latency_backends", {})
    print(
        "Latency: "
        + f"backends={ {k: v.get('backend') + ':' + str(v.get('operator_backend')) for k, v in backends.items()} }, "
        + f"queries={stats.get('operator_query_count', 0)}, "
        + f"match_types={stats.get('operator_match_type_counts', {})}, "
        + f"missing_shapes={stats.get('operator_missing_shape_count', 0)} "
        + f"in {stats.get('operator_missing_shape_groups', 0)} groups"
    )
    formula_share = {
        table: f"{share:.0%}"
        for table, share in analytical_share_by_table(stats).items()
        if share > 0
    }
    if formula_share:
        warning = " WARNING" if stats.get("operator_missing_shape_count") else ""
        print(f"Latency{warning} analytical share per table: {formula_share}")
    for group in stats.get("operator_missing_shapes", [])[:5]:
        print(
            f"  missing {group['table']} {group['key']} axes={group['axes']} "
            + f"queries={group['query_count']} kinds={group['kinds']}"
        )
    components = stats.get("operator_component_seconds", {})
    if components:
        print(
            "Latency breakdown (s): "
            + ", ".join(f"{name}={value:.4f}" for name, value in components.items())
        )


def print_slo_stats(report: dict[str, Any] | None) -> None:
    if not report:
        return
    for name in ("first_token_latency", "decode_token_latency"):
        if name in report:
            entry = report[name]
            print(
                f"SLO {name}: "
                + ", ".join(
                    f"{key} {entry['observed'][key]} <= {bound}: {entry['met'][key]}"
                    for key, bound in entry["target"].items()
                )
            )
    if "goodput_requests" in report:
        print(
            f"SLO goodput: {report['goodput_requests']} r, "
            f"{report['goodput_requests_per_s']} r/s"
        )
