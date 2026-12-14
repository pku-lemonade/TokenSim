"""Calibration and host service contracts for one compiled deployment."""

from TokenSim.errors import ConfigurationError
from TokenSim.latency.calibration.host import HostOverheadProfile, runtime_fingerprint
from TokenSim.latency.calibration.routing import RoutingReplay
from TokenSim.latency.calibration.services import OperationServiceProfile


def configure_services(self, worker_configs):
    cluster_config = self.cluster_config
    runtime_plan = self.runtime_plan
    compute_provider = self.compute_provider
    self.overhead_profile = None
    if cluster_config.af.engine_overhead_profile is not None:
        self.overhead_profile = HostOverheadProfile(
            cluster_config.af.engine_overhead_profile,
            expected_runtime=runtime_fingerprint(
                runtime_plan,
                cluster_config,
                worker_configs,
                getattr(compute_provider, "hardware", None),
            ),
            expected_environment=cluster_config.af.calibration_environment,
            explicit_costs=cluster_config.af.communication_timing._explicit_cost_fields,
        )
        if self.overhead_profile.document["schema_version"] == 4:
            source = self.overhead_profile.document["device_service_source_id"]
            hardware = getattr(compute_provider, "hardware", None)
            if (
                getattr(compute_provider, "fallback", None) != "analytical_only"
                or hardware is None
                or any(
                    hardware.device(w.hardware).analytical_source_id != source
                    for w in worker_configs
                )
            ):
                raise ConfigurationError(
                    "CPU API submission costs require matching device-only calibration; old launch assumptions conflict"
                )
        if (
            any(
                name in self.overhead_profile.document["costs"]
                for name in ("engine_output_process_us", "engine_runner_bookkeeping_us")
            )
            and self.model is None
        ):
            raise ConfigurationError(
                "engine output processing requires the whole-model executor"
            )
    self.operation_profile = None
    if cluster_config.af.operation_service_profile is not None:
        self.operation_profile = OperationServiceProfile(
            cluster_config.af.operation_service_profile,
            expected_runtime=runtime_fingerprint(
                runtime_plan,
                cluster_config,
                worker_configs,
                getattr(compute_provider, "hardware", None),
            ),
            expected_environment=cluster_config.af.calibration_environment,
            explicit_costs=cluster_config.af.communication_timing._explicit_cost_fields,
        )
        if "sampled_token_readback" in self.operation_profile.document["operations"]:
            if self.model is None:
                raise ConfigurationError(
                    "sampled_token_readback requires the whole-model executor"
                )
            if getattr(compute_provider, "fallback", None) != "analytical_only":
                raise ConfigurationError(
                    "sampled_token_readback requires audited analytical_only compute coverage"
                )
        if any(
            name in self.operation_profile.document["operations"]
            for name in ("a_input_prepare", "a_attention_metadata")
        ):
            if getattr(compute_provider, "fallback", None) != "analytical_only":
                raise ConfigurationError(
                    "a_input_prepare requires audited analytical_only compute coverage"
                )
            if (
                self.overhead_profile is not None
                and "a_step_prepare_us" in self.overhead_profile.document["costs"]
            ):
                raise ConfigurationError(
                    "duplicate operation/host profile coverage: a_input_prepare"
                )
        if (
            "f_dp_metadata" in self.operation_profile.document["operations"]
            and self.overhead_profile is not None
            and "f_step_prepare_us" in self.overhead_profile.document["costs"]
        ):
            raise ConfigurationError(
                "duplicate operation/host profile coverage: f_dp_metadata"
            )
    timing = cluster_config.af.communication_timing
    self.routing_replay = None
    if cluster_config.af.routing_replay is not None:
        self.routing_replay = RoutingReplay(
            cluster_config.af.routing_replay,
            expected_runtime=runtime_fingerprint(
                runtime_plan,
                cluster_config,
                worker_configs,
                getattr(compute_provider, "hardware", None),
            ),
            expected_environment=cluster_config.af.calibration_environment,
        )
    if runtime_plan is None and (
        timing.a_step_prepare_us
        or timing.f_step_prepare_us
        or timing.native_control_enabled
    ):
        raise ConfigurationError(
            "fixed step preparation requires a compiled AF runtime plan"
        )
