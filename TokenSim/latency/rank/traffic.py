"""Transfer provider setup, traffic plans and flat collective services."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from TokenSim.comm.collective_types import ALGORITHMS
from TokenSim.comm.flat_collectives import flat_collective
from TokenSim.comm.traffic import (
    all_to_all_plan,
    collective_plan,
    point_to_point_plan,
    validate_all_to_all_parameters,
)
from TokenSim.comm.traffic_types import validated_bytes
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import normalize_dtype
from TokenSim.hardware.domains import (
    MODEL_VERSION,
    CommunicationDomainConfig,
    physical_domain_config,
)
from TokenSim.hardware.placement import validate_domain_placement
from TokenSim.latency.calibration.services import TransportServiceProfile
from TokenSim.latency.estimates import (
    HardwareSnapshot,
    cached_plan,
    initialize_cache,
    snapshot,
)
from TokenSim.latency.rank.queries import ServiceEstimate, TransferQuery


class TransferPlanMixin:
    def validate_query(self, query):
        if query.operation in {
            "tp_collective",
            "all_reduce",
            "all_gather",
            "reduce_scatter",
        }:
            if query.collective_algorithm not in ALGORITHMS:
                raise ConfigurationError("unsupported flat collective algorithm")
            if (
                self.cluster_config.af.transfer_topology_mode == "physical"
                and query.collective_algorithm != "ring"
            ):
                raise ConfigurationError("physical collective plans support ring only")
        if query.operation != "all_to_all":
            return
        if type(query.payload_bytes) is not int:
            raise ConfigurationError(
                "all-to-all payload_bytes must be a non-negative integer"
            )
        validated_bytes(query.payload_bytes, query.dtype)
        endpoints = query.physical_endpoints
        if query.group_size is not None and (
            type(query.group_size) is not int or query.group_size < 1
        ):
            raise ConfigurationError("all-to-all group_size must be a positive integer")
        if (
            not endpoints
            or len(set(endpoints)) != len(endpoints)
            or any(item not in self._worker_ids for item in endpoints)
            or query.group_size not in (None, len(endpoints))
            or (
                query.participant_ranks
                and (
                    len(set(query.participant_ranks)) != len(endpoints)
                    or len(query.participant_ranks) != len(endpoints)
                )
            )
        ):
            raise ConfigurationError(
                "all-to-all needs actual unique mapped participants matching group_size"
            )
        validate_all_to_all_parameters(
            query.local_fraction,
            query.remote_fraction,
            query.load_imbalance,
            query.destination_redistribution,
        )
        if self.cluster_config.af.transfer_topology_mode == "flat_link" and (
            query.local_fraction is not None
            or query.remote_fraction is not None
            or query.load_imbalance != 1
            or query.destination_redistribution
        ):
            raise ConfigurationError(
                "flat all-to-all supports uniform defaults only; use physical for locality, imbalance or redistribution"
            )

    def communication_plan(self, query):
        """Cache wire geometry; invocation provenance and readiness stay outside."""
        self.validate_query(query)
        endpoints = tuple(query.physical_endpoints)
        loopback = (
            query.operation
            not in {
                "tp_collective",
                "all_reduce",
                "all_gather",
                "reduce_scatter",
                "all_to_all",
            }
            and len(endpoints) == 2
            and endpoints[0] == endpoints[1]
        )
        if (
            not endpoints
            or (len(set(endpoints)) != len(endpoints) and not loopback)
            or any(item not in self._worker_ids for item in endpoints)
        ):
            raise ConfigurationError(
                "communication participants must be nonempty, distinct and mapped"
            )
        ranks = tuple(self._worker_ids[item] for item in endpoints)
        operation = (
            "all_reduce" if query.operation == "tp_collective" else query.operation
        )
        collective = operation in {
            "all_reduce",
            "all_gather",
            "reduce_scatter",
            "all_to_all",
        }
        if (
            collective
            and query.group_size is not None
            and query.group_size != len(ranks)
        ):
            raise ConfigurationError(
                "collective group_size differs from actual participants"
            )
        if (
            collective
            and query.participant_ranks
            and len(query.participant_ranks) != len(set(query.participant_ranks))
        ):
            raise ConfigurationError("duplicate collective participant ranks")
        if (
            collective
            and query.participant_ranks
            and len(query.participant_ranks) != len(ranks)
        ):
            raise ConfigurationError("collective participant/endpoints mismatch")
        if not collective and len(ranks) != 2:
            raise ConfigurationError(
                "endpoint communication requires exactly two ranks"
            )
        payload = validated_bytes(query.payload_bytes)
        # Byte-oriented metadata need not align to dtype; measured service still does.
        key = (
            MODEL_VERSION,
            operation,
            payload,
            query.dtype,
            endpoints,
        )
        # The provider pins node placement. Builders below consume only this
        # geometry and the statistical/backend options, never routing records,
        # tensor item identities, logical byte annotations or query topology.
        transport_backend = getattr(query, "transport_backend", "unspecified")
        if not isinstance(transport_backend, str) or not transport_backend:
            raise ConfigurationError("transport backend must be a nonempty string")
        key += (
            query.local_fraction,
            query.remote_fraction,
            query.load_imbalance,
            query.destination_redistribution,
            transport_backend,
        )

        def build():
            if operation == "all_to_all":
                plan = all_to_all_plan(
                    ranks,
                    payload,
                    self.node_by_worker,
                    local_fraction=query.local_fraction,
                    remote_fraction=query.remote_fraction,
                    load_imbalance=query.load_imbalance,
                    destination_redistribution=query.destination_redistribution,
                    dtype=query.dtype,
                )
            elif collective:
                plan = collective_plan(
                    operation, ranks, payload, self.node_by_worker, query.dtype
                )
            else:
                plan = point_to_point_plan(
                    ranks[0],
                    ranks[1],
                    payload,
                    self.node_by_worker,
                    wire_dtype=query.dtype,
                )
            return replace(
                plan,
                phases=tuple(
                    replace(phase, transport_backend=transport_backend)
                    for phase in plan.phases
                ),
            )

        return cached_plan(self, key, build)

    def __init__(
        self,
        hardware: Any,
        cluster_config: Any,
        worker_configs: Sequence[Any],
        placement: Any | None = None,
        *,
        dtype: str = "fp16",
        operator_backend: str | None = None,
        backend_by_device: Mapping[str, str | None] | None = None,
        fallback: str = "table_first",
    ) -> None:
        self.hardware = HardwareSnapshot(hardware)
        self.cluster_config = snapshot(cluster_config)
        self.placement = snapshot(placement)
        self.dtype = normalize_dtype(dtype)
        self.operator_backend = operator_backend
        self.backend_by_device = snapshot(dict(backend_by_device or {}))
        self.fallback = fallback
        self._worker_ids: dict[str, int] = {}
        initialize_cache(self, cluster_config.af.service_estimate_cache)
        requested_scopes = {}
        af_endpoints = {}
        for worker_id, worker in enumerate(worker_configs):
            ref = getattr(worker, "physical_worker_ref", None)
            if ref is None:
                continue
            backend = worker.operator_backend or self.backend_by_device.get(
                worker.hardware, self.operator_backend
            )
            self._worker_ids[ref.identity] = worker_id
            requested_scopes[worker_id] = (
                self.hardware.device(worker.hardware).device_id,
                backend,
            )
            if {"af_attention", "af_ffn"}.intersection(worker.capabilities):
                af_endpoints[ref.identity] = (worker.hardware, backend)
        self.operator_data_by_endpoint = snapshot(af_endpoints)
        # Fail before the event loop when an AF network has no link class.
        self.link_classes = {
            link.network: self.link_class(link.network)
            for link in cluster_config.af.links
        }
        if (
            placement is None
            and cluster_config.af.transfer_topology_mode != "flat_link"
        ):
            raise ConfigurationError(
                "AF physical topology requires placement; explicitly select flat_link for legacy link pricing"
            )
        physical = physical_domain_config(cluster_config.af)
        self.domain_config = snapshot(
            cluster_config.af.communication_domains or CommunicationDomainConfig()
        )
        if physical is not None:
            validate_domain_placement(self.placement, worker_configs, physical)
        self.node_by_worker = (
            snapshot(
                {
                    worker_id: (
                        self.placement.node_id(worker_id)
                        if physical is not None
                        else self.placement.device_index(worker_id)
                        // self.domain_config.node_size
                    )
                    for worker_id in self._worker_ids.values()
                }
            )
            if placement is not None
            else {}
        )
        records = []
        resolved_backends = {}
        if fallback != "analytical_only":
            af_scopes = {
                requested_scopes[self._worker_ids[endpoint]]
                for endpoint in af_endpoints
            }
            for scope in sorted(
                af_scopes, key=lambda scope: (scope[0], scope[1] or "")
            ):
                device_id, backend = scope
                package = self.hardware.operator_package(device_id, backend)
                if package is not None:
                    backend = getattr(package.meta, "backend", backend)
                    resolved_backends[scope] = (device_id, backend)
                    for record in package.meta.extra.get(
                        "communication_phase_services", ()
                    ):
                        explicit_scope = record.get("participant_hardware_backends")
                        count = record.get("participants")
                        if type(count) is not int or count < 1:
                            raise ConfigurationError(
                                "phase measurement participants must be a positive integer"
                            )
                        if explicit_scope is None:
                            participant_scope = ((device_id, backend),) * count
                        else:
                            if (
                                not isinstance(explicit_scope, (list, tuple))
                                or len(explicit_scope) != count
                                or any(
                                    not isinstance(item, (list, tuple))
                                    or len(item) != 2
                                    for item in explicit_scope
                                )
                            ):
                                raise ConfigurationError(
                                    "phase measurement hardware/backend scope must match participants"
                                )
                            participant_scope = tuple(
                                (self.hardware.device(item[0]).device_id, item[1])
                                for item in explicit_scope
                            )
                        if any(
                            value is not None
                            and (not isinstance(value, str) or not value)
                            for _, value in participant_scope
                        ):
                            raise ConfigurationError(
                                "phase measurement package backend must be a nonempty string or unspecified"
                            )
                        transport = record.get("transport_backend", "unspecified")
                        if not isinstance(transport, str) or not transport:
                            raise ConfigurationError(
                                "phase measurement transport backend must be a nonempty string"
                            )
                        candidate = {
                            **record,
                            "dataset_version": package.meta.dataset_version,
                            "measurement_device": device_id,
                            "measurement_backend": backend,
                            "participant_hardware_backends": participant_scope,
                            "transport_backend": transport,
                            "applicability_origin": (
                                "explicit"
                                if explicit_scope is not None
                                else "owning_package_homogeneous"
                            ),
                        }
                        # A/F device aliases may expose the same measurement package.
                        if candidate not in records:
                            records.append(candidate)
        self.phase_measurements = snapshot(tuple(records))
        self._scope_by_worker = snapshot(
            {
                worker_id: resolved_backends.get(scope, scope)
                for worker_id, scope in requested_scopes.items()
            }
        )
        self._estimate_namespace += (
            self._fingerprints(self.phase_measurements),
            self._fingerprints(self._scope_by_worker),
        )
        transport_profile = None
        profile = cluster_config.af.transport_service_profile
        if profile is not None:
            if records:
                raise ConfigurationError(
                    "transport profile conflicts with operator-package phase measurements"
                )
            if (
                cluster_config.af.transfer_topology_mode != "physical"
                or physical is None
                or len(set(self.node_by_worker.values())) != 1
            ):
                raise ConfigurationError(
                    "measured direct transport profile requires explicit same-node physical domains"
                )
            transport_profile = TransportServiceProfile(
                profile,
                environment=cluster_config.af.calibration_environment,
                domains=self.domain_config,
                device_indices={
                    identity: self.placement.device_index(worker)
                    for identity, worker in self._worker_ids.items()
                },
            )
            self._estimate_namespace += (
                ("transport_service", transport_profile.fingerprint),
            )
        self.transport_profile = transport_profile
        if cluster_config.af.transfer_topology_mode == "physical":
            for domain in self.cluster_config.af.execution_domains:
                for instance in domain.logical_instances:
                    by_tp = {
                        mapping.tp_rank: mapping for mapping in instance.rank_mapping
                    }
                    for collective in domain.communication_plan:
                        ranks = tuple(
                            self._worker_ids[by_tp[tp].physical_worker.identity]
                            for tp in collective.participants
                        )
                        collective_plan(
                            collective.operation,
                            ranks,
                            collective.payload_bytes or 0,
                            self.node_by_worker,
                            self.dtype,
                        )

    def _collective(self, query: TransferQuery) -> ServiceEstimate:
        payload = query.payload_bytes or 0
        operation = (
            "all_reduce" if query.operation == "tp_collective" else query.operation
        )
        group_size = (
            query.group_size
            if query.group_size is not None
            else len(query.physical_endpoints)
        )
        if (
            not query.physical_endpoints
            or len(set(query.physical_endpoints)) != len(query.physical_endpoints)
            or group_size != len(query.physical_endpoints)
        ):
            raise ConfigurationError(
                "collective needs actual unique participants matching group_size"
            )
        estimate = flat_collective(
            operation,
            group_size,
            payload,
            self.link_class(query.network),
            algorithm=query.collective_algorithm,
            dtype=query.dtype,
        )
        if payload == 0:
            return self._collective_estimate(
                0.0, "collective:empty", "collective", "exact", query, {}
            )
        link = self.link_class(query.network)
        return self._collective_estimate(
            estimate.latency_us,
            f"link:{link.link_id}:{link.source_id}",
            f"links:{link.link_id}",
            "analytical",
            query,
            estimate.detail,
        )

    def _collective_estimate(
        self,
        latency_us: float,
        source_id: str,
        dataset_version: str,
        match_type: str,
        query: TransferQuery,
        extra: Mapping[str, Any],
    ) -> ServiceEstimate:
        return ServiceEstimate(
            service_duration=latency_us / 1e6,
            source_id=source_id,
            payload_bytes=query.payload_bytes,
            dataset_version=dataset_version,
            match_type=match_type,
            details={
                "provider": "collective_model",
                "model_version": MODEL_VERSION,
                "timing_scope": "transport_service",
                "operation": query.operation,
                "direction": query.direction,
                "payload_bytes": query.payload_bytes,
                "logical_participants": query.logical_participants,
                "participant_ranks": query.participant_ranks,
                "physical_endpoints": query.physical_endpoints,
                "resource_identities": query.resource_identities,
                "total_latency_us": latency_us,
                **dict(extra),
            },
        )
