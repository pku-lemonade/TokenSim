"""Tasks and worker states shared by the engine and KV transports."""

from enum import Enum, auto


class Task(Enum):
    CANCEL = 0
    ADD = auto()
    STEP = auto()
    STOP = auto()


class WorkerStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    STOPPED = auto()
