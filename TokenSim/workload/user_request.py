from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from TokenSim.errors import WorkloadValidationError, ConfigurationError
from TokenSim.config.validation import integer, number
from TokenSim.workload.request import Request, validate_prompt_length
from TokenSim.workload.session import Session, bind_sessions


@dataclass
class UserRequest:
    request_id: int
    prefill_len: int
    decode_len: int
    arrival_time: float | None = None
    inter_arrival_time: float | None = None
    chat_id: str | None = None
    parent_chat_id: str | None = None
    turn: int | None = None
    hash_ids: list[str | int] | None = None
    output_hash_ids: list[str | int] | None = None
    expert_histogram: dict[int, int] | list | None = None
    prefill_expert_histogram: dict[int, int] | list | None = None
    decode_expert_histogram: dict[int, int] | list | None = None
    routing_assignments: list[dict[str, Any]] | None = None
    prefill_routing_assignments: list[dict[str, Any]] | None = None
    decode_routing_assignments: list[dict[str, Any]] | None = None
    cache_salt: str | None = None
    reuse_group: str | None = None
    session: Session | None = field(default=None, kw_only=True)
    # None until this row has been normalized as part of a workload.
    _legacy_session: bool | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.request_id = nonnegative_int(self.request_id, "request_id")
        self.prefill_len = _positive_int(self.prefill_len, "prefill_len")
        self.decode_len = _positive_int(self.decode_len, "decode_len")
        if self.arrival_time is not None and self.inter_arrival_time is not None:
            raise WorkloadValidationError(
                "arrival_time and inter_arrival_time are mutually exclusive"
            )
        if self.arrival_time is not None:
            self.arrival_time = _timestamp(self.arrival_time, "arrival_time")
        if self.inter_arrival_time is not None:
            self.inter_arrival_time = _timestamp(
                self.inter_arrival_time, "inter_arrival_time"
            )
        if self.turn is not None:
            self.turn = nonnegative_int(self.turn, "turn")
        if self.hash_ids is not None:
            if not isinstance(self.hash_ids, list):
                raise WorkloadValidationError("hash_ids must be a list when provided")
        if self.output_hash_ids is not None:
            if not isinstance(self.output_hash_ids, list):
                raise WorkloadValidationError(
                    "output_hash_ids must be a list when provided"
                )

    @property
    def id(self):
        return self.request_id

    @property
    def arrival_timestamp(self):
        return self.arrival_time

    def validate_prompt_length(self, limit):
        validate_prompt_length(self.request_id, self.prefill_len, limit)

    def to_request(self, block_size: int, tqdm_submit_func=None) -> Request:
        request = Request(
            id=self.request_id,
            prefill_len=self.prefill_len,
            decode_len=self.decode_len,
            block_size=block_size,
            arrival_timestamp=self.arrival_time,
            inter_arrival_time=self.inter_arrival_time,
            chat_id=self.chat_id,
            session=self.session,
            legacy_session=self._legacy_session is True,
            parent_chat_id=self.parent_chat_id,
            turn=self.turn,
            hash_ids=self.hash_ids,
            output_hash_ids=self.output_hash_ids,
            expert_histogram=self.expert_histogram,
            prefill_expert_histogram=self.prefill_expert_histogram,
            decode_expert_histogram=self.decode_expert_histogram,
            routing_assignments=self.routing_assignments,
            prefill_routing_assignments=self.prefill_routing_assignments,
            decode_routing_assignments=self.decode_routing_assignments,
            cache_salt=self.cache_salt,
            reuse_group=self.reuse_group,
        )
        request.tqdm_submit_func = tqdm_submit_func
        return request


class UserRequestList(list[UserRequest]):
    def to_requests(self, block_size: int, tqdm_submit_func=None) -> list[Request]:
        if any(
            req._legacy_session is None and (req.session is not None or req.chat_id)
            for req in self
        ):
            bind_sessions(self, (vars(req) for req in self))
        return [
            user_request.to_request(
                block_size=block_size,
                tqdm_submit_func=tqdm_submit_func,
            )
            for user_request in self
        ]

    def prefill_lens(self) -> list[int]:
        return [user_request.prefill_len for user_request in self]

    def decode_lens(self) -> list[int]:
        return [user_request.decode_len for user_request in self]


def _positive_int(value: Any, field_name: str) -> int:
    try:
        return integer(value, field_name, minimum=1)
    except ConfigurationError as error:
        raise WorkloadValidationError(str(error)) from error


def nonnegative_int(value: Any, field_name: str) -> int:
    """An integer field of a workload record; decimal digit strings are accepted."""
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    try:
        return integer(value, field_name)
    except ConfigurationError as error:
        raise WorkloadValidationError(str(error)) from error


def _timestamp(value, name):
    try:
        return float(number(value, name))
    except ConfigurationError as error:
        raise WorkloadValidationError(str(error)) from error
