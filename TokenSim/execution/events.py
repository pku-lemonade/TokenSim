"""SimPy ordering shared by schedulers and resource arbitration."""

from heapq import heapify

import simpy


class StepBoundary(simpy.Event):
    """Settle all normal callbacks at this timestamp before scheduling a pass."""

    def __init__(self, env):
        super().__init__(env)
        self._ok, self._value = True, None
        env.schedule(self, priority=simpy.events.NORMAL + 1)


def withdraw_timeout(timer):
    """Withdraw a private wakeup when a batch fills before its deadline.

    SimPy leaves a losing AnyOf timeout scheduled even without a consumer.
    Removing only this owned event preserves every other event's ordering and
    prevents an idle timeout from advancing the run clock past completion.
    """
    if timer is None or timer.processed:
        return
    queue = timer.env._queue
    for i, entry in enumerate(queue):
        if entry[-1] is timer:
            queue.pop(i)
            heapify(queue)
            return


def join(env, jobs):
    """Stop outstanding siblings when one operation fails or the batch is interrupted."""
    yield from wait_all(env, [env.process(job) for job in jobs])


def wait_all(env, processes):
    try:
        yield env.all_of(processes)
    except BaseException:
        for process in processes:
            process.defused = True
            if process.is_alive:
                process.interrupt("batch interrupted")
        for process in processes:
            if not process.triggered:
                try:
                    yield process
                except BaseException:
                    pass
        raise
