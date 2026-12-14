"""Conversation identities within a workload and their replay-independent lineage."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from TokenSim.errors import WorkloadValidationError


def _identifier(value, field):
    if isinstance(value, str) and value.strip():
        return value
    if type(value) is int and value >= 0:
        return str(value)
    raise WorkloadValidationError(
        f"{field} must be a nonempty string or nonnegative integer"
    )


@dataclass(frozen=True, slots=True)
class Session:
    """One conversation. Parent and root IDs describe lineage, never cache keys."""

    id: str
    parent_id: str | None = None
    root_id: str | None = None

    def __post_init__(self):
        for name in ("id", "parent_id", "root_id"):
            value = getattr(self, name)
            if value is not None or name == "id":
                object.__setattr__(self, name, _identifier(value, f"session.{name}"))
        if self.root_id is None:
            object.__setattr__(self, "root_id", self.parent_id or self.id)
        if self.parent_id == self.id:
            raise WorkloadValidationError(
                f"session {self.id!r} cannot be its own parent"
            )
        if (self.parent_id is None) != (self.root_id == self.id):
            raise WorkloadValidationError(f"inconsistent root for session {self.id!r}")


def conversation_id(request):
    """Legacy requests can acquire chat metadata after construction."""
    session = getattr(request, "session", None)
    return session.id if session is not None else getattr(request, "chat_id", None)


def is_child(request):
    session = getattr(request, "session", None)
    if session is not None:
        return session.parent_id is not None
    return getattr(request, "parent_chat_id", None) is not None


def _declaration(record):
    values = record.get("session")
    if isinstance(values, Session):
        return dict(id=values.id, parent_id=values.parent_id, root_id=values.root_id)
    if values is None:
        values = {}
    if not isinstance(values, Mapping) or set(values) - {"id", "parent_id", "root_id"}:
        raise WorkloadValidationError("session accepts id, parent_id and root_id")
    fields = dict(values)
    for name, field in (
        ("session_id", "id"),
        ("parent_session_id", "parent_id"),
        ("root_session_id", "root_id"),
    ):
        if name in record:
            if field in fields and fields[field] != record[name]:
                raise WorkloadValidationError(f"conflicting {name} fields")
            fields[field] = record[name]
    if "id" not in fields:
        raise WorkloadValidationError("session requires an id")
    return {
        k: _identifier(v, f"session.{k}") if v is not None or k == "id" else None
        for k, v in fields.items()
    }


def _resolve(parents, roots):
    """Resolve forward references iteratively, including long parent chains."""
    sessions = {}
    for start in parents:
        path = {}
        node = start
        while node is not None and node not in sessions:
            if node in path:
                raise WorkloadValidationError(f"cycle in session parents at {node!r}")
            path[node] = parents.get(node)
            node = path[node]
        for key in reversed(path):
            parent = path[key]
            root = sessions[parent].root_id if parent is not None else key
            if roots.get(key, root) != root:
                raise WorkloadValidationError(f"inconsistent root for session {key!r}")
            sessions[key] = Session(key, parent, root)
    return sessions


def bind_sessions(requests, records):
    """Intern conversations within the selected rows of one workload."""
    parents, roots, selected = {}, {}, []
    declared, required = set(), set()
    for req, record in zip(requests, records, strict=True):
        explicit = not req._legacy_session and any(
            record.get(key) is not None
            for key in ("session", "session_id", "parent_session_id", "root_session_id")
        )
        if explicit:
            meta = _declaration(record)
            key = meta["id"]
            if req.chat_id and req.chat_id != key:
                raise WorkloadValidationError(f"chat_id conflicts with session {key!r}")
            parent = meta.get("parent_id", req.parent_chat_id)
            if parent is not None:
                required.add(parent)
            has_parent = "parent_id" in meta or "parent_chat_id" in record
            if (
                "parent_id" in meta
                and req.parent_chat_id
                and parent != req.parent_chat_id
            ):
                raise WorkloadValidationError(
                    f"parent_chat_id conflicts with session {key!r}"
                )
            if meta.get("root_id") is not None:
                root = meta["root_id"]
                if roots.setdefault(key, root) != root:
                    raise WorkloadValidationError(
                        f"conflicting roots for session {key!r}"
                    )
        elif req.chat_id:
            key = req.chat_id
            # Some traces point continuation turns back at the same chat.
            parent = req.parent_chat_id if req.parent_chat_id != key else None
            has_parent = "parent_chat_id" in record
        else:
            continue
        if has_parent and key in parents and parents[key] != parent:
            raise WorkloadValidationError(f"conflicting parents for session {key!r}")
        if has_parent:
            parents[key] = parent
        declared.add(key)
        selected.append((req, key, explicit))
    if required - declared:
        raise WorkloadValidationError(
            f"missing parent sessions: {sorted(required - declared)}"
        )
    for key in declared:
        parents.setdefault(key, None)
    sessions = _resolve(parents, roots)
    for req, key, explicit in selected:
        req.session = sessions[key]
        req._legacy_session = not explicit
