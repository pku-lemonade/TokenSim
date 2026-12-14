"""SimPy ordering shared by schedulers and resource arbitration."""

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
    from heapq import heapify

    queue = timer.env._queue
    for i, entry in enumerate(queue):
        if entry[-1] is timer:
            queue.pop(i)
            heapify(queue)
            return
