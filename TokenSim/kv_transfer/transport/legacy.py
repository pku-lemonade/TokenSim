"""Blocking P/D timing for deployments without a shared endpoint fabric."""

from dataclasses import replace
from math import ceil

from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.base import flatten_connectors
from TokenSim.kv_transfer.connectors.metadata import KVConnectorMetadata
from TokenSim.kv_transfer.connectors.mooncake import MooncakeConnector
from TokenSim.kv_transfer.connectors.multi import MultiConnector
from TokenSim.kv_transfer.connectors.noop import NoopConnector
from TokenSim.kv_transfer.connectors.p2p import P2PConnector
from TokenSim.workload.request import RequestStatus

from .lifecycle import assign_decode_coordinate, select_decode_target


def validate_legacy_handoff(engine):
    """Require explicit endpoint transport for native grouped KV copies."""
    for source in engine.prefill_workers.workers:
        if source.role != "prefill":
            continue
        for target in engine.decode_workers.workers:
            managers = (
                getattr(worker.scheduler, "block_manager", None)
                for worker in (source, target)
            )
            if any(getattr(manager, "grouped_cache", False) for manager in managers):
                raise ConfigurationError("Grouped P/D requires pd_endpoint_limits")


def _requires_shard_reshaping(source, target):
    return any(
        worker.parallel_config.tensor_parallel_size != 1
        or worker.parallel_config.pipeline_parallel_size != 1
        for worker in (source, target)
    ) and any(worker.execution_domain is not None for worker in (source, target))


def _direct_sender(connector):
    for leaf in flatten_connectors(connector):
        if isinstance(leaf, (MooncakeConnector, P2PConnector)):
            return leaf
    return None


def _receiver_path(connector, transport):
    if isinstance(connector, MultiConnector):
        for index, child in enumerate(connector.children):
            path = _receiver_path(child, transport)
            if path is not None:
                return (index, *path)
        return None
    if isinstance(connector, (type(transport), NoopConnector)):
        return ()
    return None


def _arrive_after_copy(engine, worker, requests, plan):
    from TokenSim.scheduler.engine.messages import Task

    trace = getattr(engine, "trace_session", None)
    if trace is not None and plan.latency:
        trace._record_load(worker, (plan,), plan.latency)
    yield engine.env.timeout(plan.latency)
    if plan.bytes:
        worker.connector.stats.record_transfer(
            blocks=plan.blocks, bytes_=plan.bytes, latency=plan.latency, kind="load"
        )
    ready = []
    manager = getattr(worker.scheduler, "block_manager", None)
    for request in requests:
        if not request.cancel_requested:
            ready.append(request)
        elif manager is not None:
            if manager.block_table.get_num_blocks(request.id):
                manager.release_request_blocks(request)
            else:
                manager.forget_request(request.id)
    if ready:
        for req in ready:
            assign_decode_coordinate(engine, req, worker)
        engine.send_task(worker, Task.ADD, ready)


def _release_and_measure(sender, target, requests):
    manager = getattr(sender.scheduler, "block_manager", None)
    destination = getattr(target.scheduler, "block_manager", None)
    counts = {}
    tokens = 0
    for req in requests:
        if manager is not None:
            manager.commit_finished_cache(req)
            manager.release_request_blocks(req)
        sender.connector.on_request_released(req)
        req.status = RequestStatus.WAITING_FOR_KV
        missing = req.num_computed_tokens
        # Blocking transports can reuse a prefix only after securing the
        # receiver pages. A busy receiver can still accept a full payload.
        if (
            destination is not None
            and req.hash_ids
            and destination.plan_reuse(req).hit_tokens
            and destination.can_allocate(req)
        ):
            missing -= destination.allocate(req)
        tokens += missing
        counts[req.id] = ceil(missing / sender.block_size)
    return counts, ceil(tokens * sender.cache_config.size_per_token)


def dispatch_legacy_handoff(engine, sender, requests):
    from TokenSim.scheduler.engine.messages import Task

    num_per_worker = ceil(len(requests) / len(engine.decode_workers))
    for i in range(0, len(requests), num_per_worker):
        batch = requests[i : i + num_per_worker]
        target = select_decode_target(engine, batch)
        if _requires_shard_reshaping(sender, target):
            raise ConfigurationError(
                "Independent legacy P/D requires TP1/PP1 on both sides"
            )
        block_counts, payload_bytes = _release_and_measure(sender, target, batch)
        source = _direct_sender(sender.connector)
        transport = source or P2PConnector(
            sender.kv_transfer_config, sender.cache_config
        )
        latency = (
            sender.estimate_transfer_latency(target.id, payload_bytes=payload_bytes)
            if isinstance(transport, P2PConnector)
            else None
        )
        plan = transport.build_transfer_plan(
            requests=batch,
            source_worker_id=sender.id,
            target_worker_id=target.id,
            kind="local" if sender is target else "load",
            latency=latency,
            request_block_counts=block_counts,
            payload_bytes=payload_bytes,
        )
        if plan.bytes and source is None:
            sender.connector.stats.record_transfer(
                blocks=plan.blocks, bytes_=plan.bytes, latency=plan.latency, kind="save"
            )
        elif plan.bytes:
            source.bind_connector_metadata(
                KVConnectorMetadata(connector_name=source.name, saves=[plan])
            )
            source.wait_for_save()

        path = _receiver_path(target.connector, transport)
        if target is sender or path is not None:
            if path:
                plan = replace(plan, extra={**plan.extra, "connector_path": path})
            metadata = KVConnectorMetadata(
                connector_name=transport.name,
                loads=[] if sender is target or not plan.bytes else [plan],
            )
            for req in batch:
                assign_decode_coordinate(engine, req, target)
            engine.send_task(target, Task.ADD, batch, metadata)
        else:
            # The receiver's store only handles prefix objects. Deliver the
            # request on the P/D timeline without feeding it a storage lookup.
            for req in batch:
                req.owner_worker_ids.discard(sender.id)
            engine.env.process(_arrive_after_copy(engine, target, batch, plan))
