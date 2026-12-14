"""Valid KV rows in a paged prompt, indexed by absolute context positions."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Coverage:
    """A copy at end E contains [E - W, E) for each window W, clipped to its page.

    Window zero retains the full prefix. For a fixed, complete physical page,
    the earliest successful copy covers every later copy of that same page.
    """

    end: int
    windows: tuple[int, ...]
    layout: object | None = None

    def covers(self, start, stop, end):
        """Can a query at 'end' use this page without restoring older rows?"""
        return self.end <= end or all(
            not width or stop <= end - width or start >= self.end - width
            for width in self.windows
        )


class MissingKV:
    """Aggregate exact missing rows per window without expanding tokens or layers."""

    def __init__(self, model, end, layout=None):
        windows = model.attention_windows or (model.sliding_window,)
        # Descending widths emit disjoint or overlapping gaps left to right.
        widths = tuple(sorted(set(windows), key=lambda w: (bool(w), -w)))
        self.coverage = Coverage(end, widths, layout)
        self.by_window = dict.fromkeys(widths, 0)
        self.tokens = 0

    def add(self, start, stop, *, resident_end=None):
        """Intersect this page with each active window and remove resident rows."""
        if resident_end is not None and resident_end <= self.coverage.end:
            return False
        last = start
        for width in self.coverage.windows:
            lo = max(start, self.coverage.end - width) if width else start
            hi = stop
            if resident_end is not None:
                hi = min(stop, resident_end - width) if width else start
            if lo >= hi:
                continue
            self.by_window[width] += hi - lo
            # A token present in multiple layers counts only once in the trace.
            self.tokens += max(0, hi - max(lo, last))
            last = max(last, hi)
        return last > start


class LocalCopies:
    """Coalesce same-owner page copies in a single batch and publish after DMA."""

    def __init__(self, model, layout, manager):
        self.model = model
        self.layout = layout
        self.manager = manager
        self.pending = {}

    def prepare(self, request):
        end = request.num_computed_tokens
        missing = MissingKV(self.model, end, self.layout)
        if self.manager is None:
            missing.add(0, end)
            return missing
        size = self.manager.block_size
        blocks = self.manager.block_table.get_blocks(request.id)
        for index, block in enumerate(blocks):
            start = index * size
            if start >= end:
                break
            stop = min(end, start + size)
            if stop - start < size or not block.cached:
                missing.add(start, stop)
                continue
            prior = block.decode_copy
            if prior is not None and prior.layout is self.layout:
                if prior.covers(start, stop, end):
                    continue
            else:
                prior = None
            key = (block, block.content_epoch)
            prior, readers = self.pending.get(key, (prior, []))
            readers.append((request, missing.coverage))
            missing.add(start, stop, resident_end=prior.end if prior else None)
            if prior is None or prior.end > end:
                self.pending[key] = missing.coverage, readers
        return missing

    def commit(self):
        for (block, epoch), (_, readers) in self.pending.items():
            if block.content_epoch != epoch:
                continue
            live = (copy for request, copy in readers if not request.cancel_requested)
            copy = min(live, key=lambda c: c.end, default=None)
            if copy is not None:
                block.decode_copy = copy
