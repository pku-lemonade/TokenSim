"""Byte ranges for sharded and replicated tensor transfers."""

from dataclasses import dataclass

from TokenSim.config.cache_config import local_kv_heads


@dataclass(frozen=True, slots=True)
class Copy:
    source: int
    target: int
    nbytes: int


def copies(source, target, nbytes, *, src_sharded, dst_sharded):
    """Intersect consecutive tensor ranges, preferring a local replica."""
    if source == target and src_sharded == dst_sharded:
        return ()
    result = []
    for j, dst in enumerate(target):
        start, end = (
            (nbytes * j // len(target), nbytes * (j + 1) // len(target))
            if dst_sharded
            else (0, nbytes)
        )
        if not src_sharded:
            if dst not in source and start < end:
                result.append(Copy(source[j % len(source)], dst, end - start))
            continue
        for i, src in enumerate(source):
            if src == dst:
                continue
            overlap = min(end, nbytes * (i + 1) // len(source)) - max(
                start, nbytes * i // len(source)
            )
            if overlap > 0:
                result.append(Copy(src, dst, overlap))
    return tuple(result)


def _head_copies(totals, sources, targets, heads, per_head):
    """Copy each missing head from one replica and reuse local replicas."""
    local = local_kv_heads(heads, len(targets))
    replicas = max(1, len(sources) // heads)
    for i, target in enumerate(targets):
        begin = i * heads // len(targets)
        for head in range(begin, begin + local):
            start = head * len(sources) // heads
            if target in sources[start : start + replicas]:
                continue
            source = sources[start + i % replicas]
            totals[source, target] += per_head
