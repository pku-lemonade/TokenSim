"""Bounded coalescing of ready operations from independent request owners."""

from __future__ import annotations

import simpy

from TokenSim.errors import ConfigurationError

from .events import StepBoundary, withdraw_timeout


class OperationQueue:
    """A key describes compatible work. Each member keeps its own completion event."""

    def __init__(self, env):
        self.env = env
        self.pending = {}
        self.current = {}
        self.tasks = {}
        self.changed = {}
        self.serial = 0

    def submit(self, key, member, limit, wait_us, serve, *args):
        if member.tokens > limit:
            raise ConfigurationError("operation exceeds the batch token limit")
        self.pending.setdefault(key, []).append(member)
        self._notify(key)
        if key not in self.tasks:
            self.tasks[key] = self.env.process(
                self._drain(key, limit, wait_us, serve, args)
            )
        try:
            result, error = yield member.done
            if error is not None:
                raise error
            return result
        finally:
            member.cancelled = True
            task = self.tasks.get(key)
            if task and task.is_alive and self.env.active_process is not task:
                if member.group is not None and all(m.cancelled for m in member.group):
                    task.interrupt("no remaining batch consumers")
                    yield member.released
                elif key not in self.current and not any(
                    not m.cancelled for m in self.pending.get(key, ())
                ):
                    task.interrupt("empty operation queue")
                    yield task

    def _notify(self, key):
        changed = self.changed.get(key)
        if changed is not None and not changed.triggered:
            changed.succeed()
        self.changed[key] = self.env.event()

    def cancel_pending(self):
        """Detach a cancelled owner before costing, leaving running kernels intact."""
        for key, pending in self.pending.items():
            for m in pending:
                if not m.cancelled and m.batch.cancelled:
                    m.complete()
                    m.cancelled = True
                    self._notify(key)

    def collect(self, key, limit, wait_us):
        first = next(m for m in self.pending[key] if not m.cancelled)
        deadline = first.ready + wait_us * 1e-6
        timer = None
        try:
            while self.env.now < deadline:
                alive = [m for m in self.pending[key] if not m.cancelled]
                if not alive or sum(m.tokens for m in alive) >= limit:
                    break
                if timer is None:
                    timer = self.env.timeout(deadline - self.env.now)
                yield self.env.any_of((self.changed[key], timer))
        finally:
            withdraw_timeout(timer)
        yield StepBoundary(self.env)
        return deadline

    def select(self, key, limit, deadline):
        selected, retained, owners, tokens = [], [], set(), 0
        for member in self.pending[key]:
            if member.cancelled:
                continue
            if (
                member.ready > deadline
                or member.owner in owners
                or tokens + member.tokens > limit
            ):
                retained.append(member)
            else:
                selected.append(member)
                owners.add(member.owner)
                tokens += member.tokens
        self.pending[key] = retained
        return selected

    @staticmethod
    def fail(members, error):
        for member in members:
            if not member.cancelled and not member.done.triggered:
                member.done.succeed((None, error))

    def _drain(self, key, limit, wait_us, serve, args):
        try:
            while any(not m.cancelled for m in self.pending[key]):
                deadline = yield from self.collect(key, limit, wait_us)
                members = self.select(key, limit, deadline)
                if not members:
                    continue
                released = self.env.event()
                self.current[key] = members
                for member in members:
                    member.group, member.released = members, released
                try:
                    yield from serve(members, *args)
                except simpy.Interrupt:
                    if any(not m.cancelled for m in members):
                        raise
                except Exception as error:
                    self.fail(members, error)
                finally:
                    for member in members:
                        member.group = None
                    self.current.pop(key, None)
                    released.succeed()
        except simpy.Interrupt:
            pass
        except Exception as error:
            self.fail(self.pending.get(key, ()), error)
        finally:
            self.tasks.pop(key, None)
            self.changed.pop(key, None)
            # A new submission can race delivery of an earlier cancellation.
            remaining = [
                m
                for m in self.pending.pop(key, ())
                if not m.cancelled and not m.done.triggered
            ]
            if remaining:
                self.pending[key] = remaining
                self.changed[key] = self.env.event()
                self.tasks[key] = self.env.process(
                    self._drain(key, limit, wait_us, serve, args)
                )
