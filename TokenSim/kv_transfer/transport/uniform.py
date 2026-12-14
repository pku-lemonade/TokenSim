"""Pinned P/D handoff with receiver reservations and shared endpoint transfers."""

from TokenSim.deployment.kv import kv_transfers, payload_bytes
from TokenSim.deployment.tensors import Copy
from TokenSim.errors import ConfigurationError

from .pages import UniformHandoff


class PDHandoff(UniformHandoff):
    def __init__(self, engine, specification):
        if (
            engine.parallel_config.tensor_parallel_size != 1
            or engine.parallel_config.pipeline_parallel_size != 1
        ):
            raise ConfigurationError(
                "Endpoint P/D transport requires TP1 independent ordinary workers"
            )
        if engine.config.batching != "paged-attn":
            raise ConfigurationError("Endpoint P/D transport requires paged-attn")
        workers = engine.request_workers
        if not _mapped(engine) and any(
            not w.rank_bindings
            and (
                w.parallel_config.tensor_parallel_size != 1
                or w.parallel_config.pipeline_parallel_size != 1
            )
            for w in workers
        ):
            raise ConfigurationError(
                "Endpoint P/D transport requires TP1/PP1 ordinary workers"
            )
        if any(w.role not in {"prefill", "decode"} for w in workers):
            raise ConfigurationError(
                "Endpoint P/D transport requires dedicated prefill/decode roles"
            )
        if any(
            w.scheduler.block_manager.grouped_cache or w.connector.async_offload
            for w in workers
        ):
            raise ConfigurationError("Endpoint P/D transport requires uniform GPU KV")
        super().__init__(engine, specification)

    def dispatch(self, sender, requests):
        for req in requests:
            self._begin(req, sender, self._select_decode_target(req))

    def _payloads(self, job):
        target = job["target"]
        source = job["sender"]
        missing = job["missing"]
        if not missing.tokens:
            return ()
        if _mapped(self.engine):
            return kv_transfers(
                self.engine.plan,
                self.engine.model_spec,
                source.dp_rank,
                target.dp_rank,
                missing,
            )
        manager = target.scheduler.block_manager
        if not hasattr(manager, "rank_keys"):
            size = payload_bytes(target.cache_config, missing)
            return [Copy(source.id, target.id, size)]
        workers = {
            w.physical_worker_ref.identity: w.id
            for w in self.engine.workers
            if w.physical_worker_ref is not None
        }
        payloads = []
        for key in manager.rank_keys:
            binding = self.engine.rank_layout.binding(*key)
            if len(missing.by_window) == 1:
                size = missing.tokens * binding.kv_partition.bytes_per_token
            else:
                from TokenSim.deployment.layout.admission import rank_layer_kv_bytes

                plan = self.engine.rank_layout
                size = sum(
                    size * missing.by_window[plan.layer_plan(layer).attention_window]
                    for layer, size in rank_layer_kv_bytes(plan, binding, 1).items()
                )
            payloads.append(
                Copy(source.id, workers[binding.physical_identity], int(size))
            )
        return payloads

    def _transfer(self, job):
        if not (yield from self._reserve(job)):
            return
        payloads = self._payloads(job)
        bytes_ = sum(item.nbytes for item in payloads)
        self._record(
            job,
            "transfer_start",
            bytes=bytes_,
            receiver_reserved_blocks=job["count"],
            receiver_reused_pages=job["reused"],
            transferred_tokens=job["missing"].tokens,
        )
        if payloads:
            yield from self._copy(payloads)
        self._complete(job, bytes_)

    def _enqueue_decode(self, job):
        from TokenSim.scheduler.engine.messages import Task

        self.engine.send_task(job["target"], Task.ADD, [job["request"]])

    def report(self):
        return dict(
            network=self.fabric.report(),
            lifecycle=self.events,
            pending_requests=len(self.jobs),
            pinned_source_pages=sum(len(j["blocks"]) for j in self.jobs.values()),
            receiver_reserved_pages=sum(j["reserved"] for j in self.jobs.values()),
        )


def _mapped(engine):
    plan = getattr(engine, "plan", None)
    return plan is not None and plan.deployment.cluster is None and plan.disaggregated


def build_pd_handoff(engine, kv_config):
    specification = kv_config.kv_connector_extra_config.get("pd_endpoint_limits")
    if specification is not None and kv_config.kv_connector not in {
        "NoopConnector",
        "P2PConnector",
    }:
        raise ConfigurationError(
            "Endpoint P/D transport requires a GPU-only P2P connector"
        )
    if (
        specification is None
        and _mapped(engine)
        and kv_config.kv_connector in {"NoopConnector", "P2PConnector"}
    ):
        # Use physical links unless the user configured a bandwidth-sharing fabric.
        return PDHandoff(engine, None)
    if specification is None:
        if not any(w.role == "prefill" for w in engine.prefill_workers.workers):
            return None
        from .legacy import BlockingHandoff

        return BlockingHandoff(engine)
    if any(w.scheduler.block_manager.grouped_cache for w in engine.request_workers):
        from .grouped import GroupedPDHandoff

        return GroupedPDHandoff(engine, specification)
    return PDHandoff(engine, specification)
