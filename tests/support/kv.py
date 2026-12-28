"""Small grouped cache geometry with full and windowed attention."""

from types import SimpleNamespace as NS

import simpy

from tests.support.hardware import make_device, make_hardware, make_model
from TokenSim.block.hybrid.kv_layout import CacheGroup, CacheLayerPage, HybridKVLayout
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.scheduler.core import LLMPagedAttnScheduler
from TokenSim.scheduler.status import WorkerStatus
from TokenSim.workload.request import Request


def layout(eagle=False):
    return HybridKVLayout(
        groups=(
            CacheGroup(0, (CacheLayerPage("full", "full", 16, 8, alignment=1),)),
            CacheGroup(
                1,
                (
                    CacheLayerPage(
                        "window", "window", 4, 16, window_tokens=8, alignment=1
                    ),
                ),
                eagle=eagle,
            ),
        ),
        logical_block_tokens=16,
        physical_slot_bytes=128,
        retention_interval=32,
        speculative_tokens=1 if eagle else 0,
        max_in_flight_tokens=8,
        max_model_len=256,
    )


def full_layout(page, stride):
    return HybridKVLayout((CacheGroup(0, (page,)),), 16, stride, 32, 0, 32, 128)


def client(
    env=None,
    *,
    name="MooncakeStoreConnector",
    node="node0",
    rank=0,
    device="TestGPU",
    geometry=None,
    hardware=None,
    **options,
):
    """Bind a grouped store with a real scheduler. An L3 backend adds private L2."""
    if "backend" in options:
        name = "TieredKVConnector"
    elif name == "MooncakeStoreConnector":
        options = (
            dict(cache_layout="grouped", load_async=True, transfer_overlap=True)
            | options
        )
    config = KVTransferConfig(
        kv_connector=name, kv_role="kv_both", kv_connector_extra_config=options
    )
    cache = NS(
        hybrid_layout=geometry or layout(), num_gpu_blocks=512, model="TestModel"
    )
    c = KVConnectorFactory.create_connector(config, cache)
    worker = NS(
        id=rank,
        env=env or simpy.Environment(),
        status=WorkerStatus.RUNNING,
        engine=NS(dp_coordinator=None, config=NS(random_seed=42)),
        scheduler=LLMPagedAttnScheduler(rank, cache, connector=c),
        connector=c,
        hardware_context=hardware or make_hardware(),
        device=make_device(device),
        model_spec=make_model(),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        tp_rank=0,
        pp_rank=0,
        network=node,
        nettype="ethernet-test",
    )
    worker.engine.workers = [worker]
    c.bind_runtime(worker)
    return c


def publish(connector, blocks=4, *, request_id=0, **metadata):
    """Issue a save without advancing the clock or waiting for visibility."""
    m = connector.manager
    size = m.block_size
    metadata.setdefault("hash_ids", list(range(blocks)))
    r = Request(request_id, blocks * size, 1, size, **metadata)
    m.allocate(r)
    m.ensure_slots(r, r.prefill_len)
    r.num_computed_tokens = r.prefill_len
    m.free(r)
    connector.submit_save()
    return r
