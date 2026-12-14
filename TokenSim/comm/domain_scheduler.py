"""Atomic FIFO arbitration for endpoint and communication domain budgets."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import simpy

from TokenSim.errors import ConfigurationError
from TokenSim.execution.events import StepBoundary


@dataclass(eq=False)
class DomainRequest:
    keys: tuple[str, ...]
    priority: tuple
    event: simpy.Event
    acquired: bool = False
    cancelled: bool = False


class DomainScheduler:
    def __init__(self, env, resource_ids):
        self.env = env
        self.resource_ids = frozenset(resource_ids)
        self.owners = {}
        self._waiters = {}
        self._priorities = set()
        self._resource_queues = {}
        self._active_queue_keys = set()
        self._dirty_queue_keys = set()
        self._serial = 0
        self._scheduled = False

    def request(self, keys, identity):
        keys = tuple(sorted(set(keys)))
        if not keys or not set(keys) <= self.resource_ids:
            raise ConfigurationError(f"invalid communication domain request: {keys!r}")
        if any(type(part) not in (int, str) for part in identity):
            raise ConfigurationError(
                "domain request identity must contain stable integer/string components"
            )
        stable_identity = tuple((type(part).__name__, part) for part in identity)
        request = DomainRequest(keys, (self.env.now, stable_identity), self.env.event())
        if request.priority in self._priorities:
            raise ConfigurationError(
                "concurrent domain requests need unique stable logical identities"
            )
        self._waiters[id(request)] = request
        self._priorities.add(request.priority)
        self._serial += 1
        for key in keys:
            self._active_queue_keys.add(key)
            self._dirty_queue_keys.add(key)
            heapq.heappush(
                self._resource_queues.setdefault(key, []),
                (request.priority, self._serial, request),
            )
        self._wake()
        return request

    def _wake(self):
        if not self._scheduled:
            self._scheduled = True
            StepBoundary(self.env).callbacks.append(lambda _: self._arbitrate())

    def _arbitrate(self):
        self._scheduled = False
        changed, self._dirty_queue_keys = self._dirty_queue_keys, set()
        candidates = {
            id(request): request
            for key in changed
            if (request := self._front(key)) is not None
        }
        for request in sorted(candidates.values(), key=lambda item: item.priority):
            if any(
                key in self.owners or self._front(key) is not request
                for key in request.keys
            ):
                continue
            request.acquired = True
            self._waiters.pop(id(request))
            self._priorities.remove(request.priority)
            for key in request.keys:
                self.owners[key] = request
                heapq.heappop(self._resource_queues[key])
                if not self._resource_queues[key]:
                    self._active_queue_keys.discard(key)
            request.event.succeed()

    def _front(self, key):
        queue = self._resource_queues[key]
        while queue and queue[0][2].cancelled:
            heapq.heappop(queue)
        if not queue:
            self._active_queue_keys.discard(key)
        return queue[0][2] if queue else None

    @property
    def waiters(self):
        return sorted(self._waiters.values(), key=lambda item: item.priority)

    def release(self, request):
        if request.acquired:
            for key in request.keys:
                if self.owners.get(key) is request:
                    del self.owners[key]
            request.acquired = False
        else:
            request.cancelled = True
            self._waiters.pop(id(request), None)
            self._priorities.discard(request.priority)
        self._dirty_queue_keys.update(request.keys)
        self._wake()

    def run(self, keys, duration, identity, *, on_start=None):
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ConfigurationError("domain service must be finite and nonnegative")
        ready = self.env.now
        if duration == 0:
            return ready, ready, ready
        request = self.request(keys, identity)
        try:
            yield request.event
            start = self.env.now
            if on_start is not None:
                on_start(ready, start)
            yield self.env.timeout(duration)
            return ready, start, self.env.now
        finally:
            self.release(request)
