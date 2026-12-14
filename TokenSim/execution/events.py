"""SimPy ordering shared by schedulers and resource arbitration."""

import simpy


class StepBoundary(simpy.Event):
    """Settle all normal callbacks at this timestamp before scheduling a pass."""

    def __init__(self, env):
        super().__init__(env)
        self._ok, self._value = True, None
        env.schedule(self, priority=simpy.events.NORMAL + 1)
