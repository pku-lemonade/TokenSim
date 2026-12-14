"""Online request timing aggregates and run-wide timing views."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import cache
from operator import attrgetter


@dataclass(slots=True)
class RequestSample:
    """Ordinary result fields in dataset order, independent of live scheduler state."""

    id: int
    prefill_len: int
    decode_len: int
    generation_idx: int = 0
    completed_at: float | None = None
    cancelled_at: float | None = None
    cancel_requested: bool = False
    is_done: bool = False
    total_time: float = 0.0
    prefill_latency: float = 0.0
    decode_time_sum: float = 0.0
    decode_time_max: float = 0.0
    recomputation_count: int = 0
    recomputed_tokens_total: int = 0
    recompute_service_time: float = 0.0
    prefill_chunks: int = 0
    reuse_hit_blocks: int = 0
    reuse_miss_blocks: int = 0
    cached_prefill_tokens: int = 0
    effective_prefill_tokens: int | None = None
    initial_reuse: tuple[int, int, int, int | None] | None = None

    @classmethod
    def capture(cls, request):
        return cls(*_sample_fields(cls)(request))


@cache
def _sample_fields(cls):
    return attrgetter(*(item.name for item in fields(cls)))


@dataclass(slots=True)
class RequestTime:
    """Per-request timing aggregates accumulated online."""

    id: int
    steps: int
    total_time: float = 0.0
    first_step_time: float = 0.0
    decode_time_sum: float = 0.0
    decode_time_max_value: float = 0.0
    first_step_service_time: float = 0.0
    decode_service_time_sum: float = 0.0
    first_step_batch: float = 0.0
    decode_batch_sum: float = 0.0

    @classmethod
    def capture(cls, request):
        return cls(
            id=request.id,
            steps=request.generation_idx,
            total_time=request.total_time,
            first_step_time=request.prefill_latency,
            decode_time_sum=request.decode_time_sum,
            decode_time_max_value=request.decode_time_max,
            first_step_service_time=request.prefill_service_time,
            decode_service_time_sum=request.decode_service_time_sum,
            first_step_batch=request.prefill_batch_size,
            decode_batch_sum=request.decode_batch_sum,
        )

    @property
    def request_time(self):
        return self.total_time

    @property
    def prompt_time(self):
        return self.first_step_time

    @property
    def prefill_time(self):
        return self.first_step_time

    @property
    def decode_time(self):
        if self.steps <= 1:
            return 0.0
        return self.decode_time_sum / (self.steps - 1)

    @property
    def decode_max_time(self):
        if self.steps <= 1:
            return 0.0
        return self.decode_time_max_value

    @property
    def prompt_batch(self):
        return self.first_step_batch

    @property
    def decode_batch(self):
        if self.steps <= 1:
            return 0.0
        return self.decode_batch_sum / (self.steps - 1)

    @property
    def prompt_util(self):
        return self.first_step_service_time / self.first_step_time

    @property
    def prefill_util(self):
        return self.prompt_util

    @property
    def decode_util(self):
        if self.decode_time_sum <= 0:
            return 0.0
        return self.decode_service_time_sum / self.decode_time_sum

    @property
    def prompt_idle(self):
        return 1 - self.prompt_util

    @property
    def prefill_idle(self):
        return 1 - self.prefill_util

    @property
    def decode_idle(self):
        return 1 - self.decode_util


@dataclass(slots=True)
class LLMTime:
    time: list[RequestTime] = field(default_factory=list)

    @property
    def request_time(self):
        return [t.request_time for t in self.time]

    @property
    def prompt_time(self):
        return [t.prompt_time for t in self.time]

    @property
    def prefill_time(self):
        return [t.prefill_time for t in self.time]

    @property
    def decode_time(self):
        return [t.decode_time for t in self.time]

    @property
    def decode_max_time(self):
        return [t.decode_max_time for t in self.time]

    @property
    def prompt_util(self):
        return [t.prompt_util for t in self.time]

    @property
    def prefill_util(self):
        return [t.prefill_util for t in self.time]

    @property
    def decode_util(self):
        return [t.decode_util for t in self.time]

    @property
    def prompt_idle(self):
        return [t.prompt_idle for t in self.time]

    @property
    def prefill_idle(self):
        return [t.prefill_idle for t in self.time]

    @property
    def decode_idle(self):
        return [t.decode_idle for t in self.time]

    @property
    def prompt_batch(self):
        return [t.prompt_batch for t in self.time]

    @property
    def decode_batch(self):
        return [t.decode_batch for t in self.time]


class TimingRecorder:
    """Completion timing owned by one simulation engine."""

    def __init__(self, timing: LLMTime | None = None):
        self.timing = timing if timing is not None else LLMTime()

    def record_request(self, request_time: RequestTime) -> None:
        self.timing.time.append(request_time)

    def reset(self) -> LLMTime:
        self.timing.time.clear()
        return self.timing
