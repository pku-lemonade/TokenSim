"""Import NVIDIA AIConfigurator perf tables (Apache-2.0) into operator tables.

Two directory layouts are accepted:

* the upstream database,
  ``aic-core/src/aiconfigurator_core/systems/data/<system>/<family>/<backend>/<version>/*_perf.parquet``;
* a flat collector run directory, where ``collector/collect.py`` and
  ``network/collect_comm.sh`` leave ``*_perf.parquet`` (or, with ``--keep-csv``,
  the ``*_perf.txt`` CSV staging files) next to each other.

Latencies there are in **milliseconds**; ours are microseconds.

Mapping:

=========================  ==========================  ===============================
AIConfigurator file        our table                   notes
=========================  ==========================  ===============================
gemm_perf                  gemm                        gemm_dtype -> dtype (alias map)
context_attention_perf     context_attention           isl -> input_seq_len
generation_attention_perf  generation_attention        context_len = isl + step
moe_perf                   moe                         topk -> top_k, moe_tp/ep_size
nccl_perf / oneccl_perf    collective                  alltoall -> all_to_all, nodes=1
custom_allreduce_perf      collective (kernel=custom)  all_reduce only
moe_a2a_perf               ep_all2all                  DeepEP dispatch/combine (latency already in us)
wideep_deepep_{ll,normal}  ep_all2all                  SGLang DeepEP (two rows per source row)
wideep_*moe_perf           moe (backfill only)         wide-EP expert kernels
=========================  ==========================  ==============================="""

from __future__ import annotations

from .discovery import (
    _candidates as _candidates,
    _has_table as _has_table,
    _latest_version as _latest_version,
    _map_dtype as _map_dtype,
    _read_parquet as _read_parquet,
    _select as _select,
    _system_gpus_per_node as _system_gpus_per_node,
    _version_key as _version_key,
    _version_label as _version_label,
)
from .system import import_aiconfigurator_system

__all__ = [
    "import_aiconfigurator_system",
]
