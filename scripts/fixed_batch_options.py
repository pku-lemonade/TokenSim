"""Shared fixed-batch decode and trace arguments."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError
from TokenSim.trace.config import EVENT_TYPES, TraceConfig
from TokenSim.trace.formats import TRACE_FORMATS, validate_trace_format
from TokenSim.trace.rank_metrics import RankTraceEvent

EVENT_FIELDS = tuple(field.name for field in fields(RankTraceEvent))


def add_fixed_batch_arguments(parser, *, batches, context):
    parser.add_argument("--batches", type=int, nargs="+", default=batches)
    parser.add_argument("--context", type=int, default=context)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    group = parser.add_argument_group("trace collection and export")
    group.add_argument(
        "--trace-format",
        choices=TRACE_FORMATS,
        default=None,
        help="saved trace representation; binary traces can be converted to JSON later",
    )
    group.add_argument(
        "--trace-config", type=Path, help="JSON trace configuration file"
    )
    group.add_argument(
        "--trace",
        choices=("full", "validate", "off"),
        default=None,
        help="full: retain and export; validate: check then discard; off: skip events",
    )
    group.add_argument(
        "--trace-validation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="check complete event invariants before archival or discard",
    )
    group.add_argument(
        "--trace-detail",
        choices=("full", "timing"),
        default=None,
        help="export all event fields or only identifiers and timing fields",
    )
    group.add_argument(
        "--trace-fields",
        nargs="+",
        choices=EVENT_FIELDS,
        help="export these event argument fields; Chrome timeline fields remain present",
    )
    group.add_argument(
        "--trace-event-types",
        nargs="+",
        choices=EVENT_TYPES,
        help="export only these event types; collection and validation remain complete",
    )
    group.add_argument(
        "--trace-iterations",
        type=int,
        nargs="+",
        help="export only these zero-based iteration IDs",
    )
    group.add_argument(
        "--trace-layers",
        type=int,
        nargs="+",
        help="export only these zero-based layer IDs; -1 selects model boundaries",
    )


def validate_fixed_batch_arguments(args) -> TraceConfig:
    """Validate the complete list before starting any of the requested runs."""
    for batch in args.batches:
        integer(batch, "batch", minimum=1)
    integer(args.context, "context", minimum=1)
    integer(args.steps, "steps", minimum=1)
    integer(args.seed, "seed")
    values = {"mode": "full"}
    path = getattr(args, "trace_config", None)
    if path is not None:
        try:
            supplied = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(
                f"cannot read trace configuration {path}: {exc}"
            ) from exc
        if not isinstance(supplied, dict):
            raise ConfigurationError("trace configuration must be an object")
        values.update(supplied)
        TraceConfig.from_mapping(values)
    names = {"mode": "trace", "validate": "trace_validation"}
    for field in fields(TraceConfig):
        if field.name == "output":
            continue
        value = getattr(args, names.get(field.name, "trace_" + field.name), None)
        if value is not None:
            values[field.name] = value
    options = TraceConfig.from_mapping(values)
    if options.output is not None:
        raise ConfigurationError(
            "fixed-batch traces use --output and a per-batch filename"
        )
    validate_trace_format(options.format, require_dependency=options.mode == "full")
    return options
