"""Uniform block-store transfer plans."""

from __future__ import annotations

from TokenSim.kv_transfer.connectors.metadata import ConnectorTransferPlan
from TokenSim.mooncake import PoolKey
from TokenSim.workload.request import Request


class BlockTransferPlans:
    """Uniform block-store transfer plans."""

    def _build_load_plan(
        self,
        req: Request,
        selected: tuple[PoolKey, ...],
    ) -> ConnectorTransferPlan:
        store = self.service.store
        tier = next(
            (name for key in selected if (name := store.object_tier(key)) != "memory"),
            "memory",
        )
        return self._plan(req, list(selected), "load", tier)

    def _build_save_plan(
        self, req: Request, keys: list[PoolKey]
    ) -> ConnectorTransferPlan | None:
        computed = min(req.prefill_len, req.num_computed_tokens + req.step_tokens)
        selected = keys[: computed // self.block_size]
        if self._aligned:
            missing = self.service.store.missing_indices(selected)
            selected = [selected[i] for i in missing]
        if not selected:
            return None
        return self._plan(req, selected, "save", "memory")

    def _plan(self, req, keys, kind, tier):
        blocks = len(keys)
        size = blocks * self.block_bytes
        return ConnectorTransferPlan(
            request_ids=[req.id],
            request_block_counts={req.id: blocks},
            source_worker_id=self.config.kv_rank if kind == "save" else None,
            target_worker_id=self.config.kv_rank if kind == "load" else None,
            blocks=blocks,
            bytes=size,
            latency=self.transport_seconds(size),
            kind=kind,
            keys=[key.to_string() for key in keys],
            tier=tier,
            async_transfer=self.options.load_async,
            extra=dict(
                protocol=self.options.protocol,
                connector=self.name,
                pool_keys=keys,
                request=req,
            ),
        )

    def _pool_keys_from_plan(self, plan: ConnectorTransferPlan) -> list[PoolKey]:
        pool_keys = plan.extra.get("pool_keys")
        if pool_keys is not None:
            return list(pool_keys)
        # Fallback for plans built elsewhere; only live requests are indexed.
        key_lookup = {
            key.to_string(): key for keys in self._keys_cache.values() for key in keys
        }
        result = []
        for key_string in plan.keys:
            key = key_lookup.get(key_string)
            if key is not None:
                result.append(key)
        return result

    def _own_plans(
        self, plans: list[ConnectorTransferPlan]
    ) -> list[ConnectorTransferPlan]:
        offload = self.service.store.offload
        return [
            plan
            for plan in plans
            if plan.extra.get("connector") == self.name
            or plan.tier == "memory"
            or (offload is not None and plan.tier == offload.tier)
        ]
