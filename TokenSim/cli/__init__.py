"""Public command-line entry point for TokenSim."""

from __future__ import annotations

import sys

from TokenSim.errors import TokenSimError
from TokenSim.reporting import write_failure

from .arguments import DATA_ROOT, LATENCY_BACKEND_KEYWORDS, build_parser
from .configuration import (
    build_parallel_config,
    max_num_batched_tokens,
    simulation_config,
    validate_moe_parallel_config,
)
from .run import ROOT, main


def cli(argv=None):
    args = build_parser().parse_args(argv)
    try:
        main(args)
    except TokenSimError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


__all__ = [
    "DATA_ROOT",
    "LATENCY_BACKEND_KEYWORDS",
    "ROOT",
    "TokenSimError",
    "build_parallel_config",
    "build_parser",
    "cli",
    "main",
    "max_num_batched_tokens",
    "simulation_config",
    "validate_moe_parallel_config",
    "write_failure",
]
