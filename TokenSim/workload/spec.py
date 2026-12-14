"""Run-independent workload selection shared by Python and the CLI."""

from dataclasses import dataclass, field, fields
from pathlib import Path

from TokenSim.config.workload_config import WorkloadConfig
from TokenSim.errors import WorkloadValidationError


@dataclass(frozen=True, slots=True)
class Workload:
    """A source and its replay options. Each run creates fresh request state."""

    workload_type: str = "synthetic"
    dataset_path: str | Path | None = None
    config: WorkloadConfig = field(default_factory=WorkloadConfig)
    request_count: int = 100
    dataset_skip_count: int = 0
    random_seed: int = 0
    trace_timestamp_scale: float | None = None
    trace_target_qps: float | None = None
    agentx_concurrency: int = 1
    agentx_trace_count: int | None = None
    agentx_profile_duration: float = 3600.0
    agentx_issue_mode: str = "closed_loop"
    agentx_idle_gap_cap: float = 10.0
    agentx_warmup: bool = True
    agentx_workload_seed: int | None = None
    agentx_grace_period: float = 30.0
    agentx_cancellation_timeout: float = 10.0
    agentx_warmup_requests_per_lane: int = 10
    agentx_warmup_grace_period: float = 1800.0
    agentx_tree_idle_cap: float = 300.0
    agentx_root_arrivals: str | Path | None = None

    @classmethod
    def load(cls, path: str | Path, *, format: str, **options):
        if format not in {"json_pairs", "qwen_jsonl", "agentx_weka"}:
            raise WorkloadValidationError(f"unknown workload format {format!r}")
        return cls(format, Path(path).expanduser(), **options)

    @classmethod
    def from_args(cls, args):
        config = (
            WorkloadConfig.from_file(args.workload_config)
            if args.workload_config
            else WorkloadConfig()
        )
        return cls(
            config=config.from_args(args),
            **{
                f.name: getattr(args, f.name)
                for f in fields(cls)
                if f.name != "config" and hasattr(args, f.name)
            },
        )
