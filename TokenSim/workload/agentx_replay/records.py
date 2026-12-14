"""Trace request identity and mutable replay tree state."""

from __future__ import annotations

from array import array
import hashlib
import sys
import uuid
from dataclasses import dataclass, field
from TokenSim.errors import WorkloadValidationError
from TokenSim.workload.request import PrefillSourceStats, Request
from TokenSim.workload.request_time import RequestSample
from TokenSim.workload.session import Session
from TokenSim.workload.agentx_support.models import Conversation, TraceGraph, TurnKey


REPLAY_PROTOCOL = "aiperf-49634d1c-native"


def engine_hashes(
    hashes, *, trace_block_size: int, engine_block_size: int, input_tokens: int
) -> list[str | int]:
    if engine_block_size % trace_block_size:
        raise WorkloadValidationError(
            "engine block size must be a multiple of trace hash block size"
        )
    width = engine_block_size // trace_block_size
    complete = min(len(hashes) // width, input_tokens // engine_block_size)
    if width == 1:
        return list(hashes[:complete])
    # Each engine block hashes its trace hashes as big-endian u64 values.
    words = array("Q", hashes[: complete * width])
    if sys.byteorder == "little":
        words.byteswap()
    data = words.tobytes()
    stride = 8 * width
    sha256 = hashlib.sha256
    return [
        sha256(data[i : i + stride]).hexdigest()
        for i in range(0, complete * stride, stride)
    ]


@dataclass(frozen=True, slots=True)
class TraceTurn:
    """Where an AgentX request came from in the trace pool."""

    trace_id: str
    play_id: int
    lane: int
    stream_id: str
    conversation_id: str
    outer_index: int
    inner_index: int | None
    recorded_model: str


@dataclass(slots=True)
class ReplaySample(RequestSample):
    """Fields used by replay reports once the request has left the scheduler."""

    arrival_at: float | None = None
    source: TraceTurn | None = None
    session: Session | None = None
    session_key: tuple | None = None
    first_prefill_source: PrefillSourceStats | None = None
    prefill_admission_count: int = 0
    external_cached_prefill_tokens: int = 0
    reloaded_gpu_tokens: int = 0
    reloaded_cpu_tokens: int = 0
    reloaded_generated_gpu_tokens: int = 0
    reloaded_generated_cpu_tokens: int = 0


@dataclass
class StreamCursor:
    conversation: Conversation
    index: int
    active: bool
    due: float | None
    in_flight: Request | None = None
    terminal: bool = False
    ordinal: int = 0
    session: Session | None = None


@dataclass
class TreePlay:
    graph: TraceGraph
    lane: int
    pass_index: int
    origin_s: float
    streams: dict[str, StreamCursor]
    completed: set[TurnKey]
    opened_branches: set[str]
    scope: str
    in_flight: int = 0
    clock_origin_s: float = 0.0
    idle_started_at: float | None = None
    idle_cap_expired: bool = False
    active_streams: dict[str, StreamCursor] = field(default_factory=dict)
    unfinished_streams: int = 0
    started_at: float = 0.0
    started_from_root: bool = True
    terminal_recorded: bool = False
    bad_outcome: bool = False

    def __post_init__(self):
        self.active_streams = {
            cid: c for cid, c in self.streams.items() if c.active and not c.terminal
        }
        self.unfinished_streams = sum(not c.terminal for c in self.streams.values())

    @property
    def session_key(self):
        return (self.graph.trace_id, self.pass_index, self.lane)

    def session_for(self, conversation_id, seed) -> Session:
        """Bind one conversation per stream, even when a primer starts at a child."""
        pending = {}
        current = conversation_id
        while current is not None:
            if current in pending or current not in self.streams:
                raise WorkloadValidationError(
                    f"invalid replay session ancestry at {current!r}"
                )
            cursor = self.streams[current]
            if cursor.session is not None:
                break
            pending[current] = cursor
            current = cursor.conversation.parent_conversation_id
        for cid, cursor in reversed(pending.items()):
            name = f"agentx:{seed}:{self.graph.trace_id}:{self.pass_index}:{self.lane}:{cid}"
            identity = str(uuid.uuid5(uuid.NAMESPACE_URL, name))
            if cursor.conversation is self.graph.root:
                cursor.session = Session(identity)
            else:
                parent = self.streams.get(cursor.conversation.parent_conversation_id)
                if parent is None or parent.session is None:
                    raise WorkloadValidationError(f"missing parent session for {cid!r}")
                cursor.session = Session(
                    identity, parent.session.id, parent.session.root_id
                )
        return self.streams[conversation_id].session

    def set_terminal(self, cursor: StreamCursor) -> None:
        if not cursor.terminal:
            cursor.terminal = True
            self.unfinished_streams -= 1
        self.active_streams.pop(cursor.conversation.conversation_id, None)

    def finished(self) -> bool:
        return self.in_flight == 0 and self.unfinished_streams == 0
