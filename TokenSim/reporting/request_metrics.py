"""The successful requests and measured latencies used by result and SLO reports."""

from dataclasses import dataclass

from TokenSim.workload.request import Request
from TokenSim.workload.request_time import RequestSample


def request_tpot(request):
    if request.generation_idx <= 1:
        return None
    return request.decode_time_sum / (request.generation_idx - 1)


@dataclass(frozen=True, slots=True)
class RequestLatencies:
    """Aligned columns for the completed requests in the observation window."""

    completed: list[Request | RequestSample]
    end_to_end: list[float]
    first_token: list[float]
    tpot: list[float | None]

    @classmethod
    def finished(cls, requests):
        completed = [r for r in requests if r.is_done and not r.cancel_requested]
        return cls(
            completed,
            [r.total_time for r in completed],
            [r.prefill_latency for r in completed],
            [request_tpot(r) for r in completed],
        )
