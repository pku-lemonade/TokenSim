"""Issue requests in timestamp order while keeping reports in dataset order."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import simpy

from TokenSim.workload.request import Request
from TokenSim.workload.request_time import RequestSample
from TokenSim.workload.user_request import UserRequest

if TYPE_CHECKING:
    from TokenSim.scheduler.engine import LLMEngine


class RequestBuffer:
    """Own one slot per input row from validation through result export."""

    def __init__(self, rows, block_size, progress):
        self.rows: list[UserRequest | Request | RequestSample] = list(rows)
        self.block_size = block_size
        self.progress = progress
        self.remaining = len(self.rows)

    def arrive(self, env, position):
        request = self.rows[position].to_request(self.block_size, self.progress)
        request.arrive(env)
        self.rows[position] = request
        self.remaining -= 1
        request.completion_event.callbacks.append(partial(self._completed, position))
        return request

    def _completed(self, position, event):
        # A connector can still own the live request. Drop just the source's
        # reference without modifying the objects held by other consumers.
        self.rows[position] = RequestSample.capture(self.rows[position])

    def for_report(self):
        # Future arrivals at a cutoff contribute lengths and zero counters.
        if not self.remaining:
            return self.rows
        return [
            (
                RequestSample(row.id, row.prefill_len, row.decode_len)
                if isinstance(row, UserRequest)
                else row
            )
            for row in self.rows
        ]


def LLMSource(
    env: simpy.Environment,
    engine: LLMEngine,
    requests: list[Request] | RequestBuffer,
    qps: float,
    distribution: str,
    random_seed: int = 0,
):
    import numpy as np

    rng = np.random.default_rng(random_seed)
    buffer = requests if isinstance(requests, RequestBuffer) else None
    rows = buffer.rows if buffer else requests
    order = range(len(rows))
    if any(row.arrival_timestamp is not None for row in rows):

        def arrival(position):
            timestamp = rows[position].arrival_timestamp
            return timestamp if timestamp is not None else float("inf")

        order = sorted(order, key=arrival)

    for index, position in enumerate(order):
        timestamp = rows[position].arrival_timestamp
        if timestamp is not None and distribution != "burst":
            yield env.timeout(max(0.0, timestamp - env.now))
        if buffer:
            req = buffer.arrive(env, position)
        else:
            req = rows[position]
            req.arrive(env)
        if distribution == "burst":
            engine.add_requests_burst([req])
        else:
            engine.add_requests([req])
            if index == len(rows) - 1:
                break
            delay = req.inter_arrival_time
            del req
            if delay is not None:
                yield env.timeout(delay)
            elif timestamp is None:
                yield env.timeout(
                    (
                        1.0 / qps
                        if distribution == "uniform"
                        else float(rng.exponential(1.0 / qps))
                    )
                )
