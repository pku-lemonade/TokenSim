"""Prefix identities, all-group recovery and computed-page publication."""

from __future__ import annotations

from dataclasses import dataclass

from TokenSim.block.prefix_cache import (
    RequestLocalPrefixKey,
    build_prefix_keys,
    make_extra_hash,
)


@dataclass(frozen=True)
class HybridReusePlan:
    request_id: int
    input_keys: tuple
    full_input_blocks: int
    total_logical_blocks: int
    has_hash_ids: bool
    hit_tokens: int
    effective_prefill_tokens: int
    hit_blocks: tuple
    group_hits: tuple

    @property
    def hit_block_count(self):
        return len(self.hit_blocks)

    @property
    def reuse_miss_blocks(self):
        return (
            max(0, self.full_input_blocks - len(self.hit_blocks))
            if self.has_hash_ids
            else 0
        )


class PrefixCacheMixin:
    """Prefix operations on the manager's shared group tables and pool."""

    def _input_keys(self, req, *, fine=False):
        if fine:
            cache, block_tokens, hashes = (
                self.fine_keys,
                req.trace_block_size,
                req.trace_hash_ids,
            )
        else:
            cache, block_tokens, hashes = self.keys, self.block_size, req.hash_ids or ()
        if req.id not in cache:
            prefix = hashes[: req.prefill_len // block_tokens]
            cache[req.id] = tuple(
                build_prefix_keys(prefix, self.model, req.cache_salt, req.reuse_group)
            )
        keys = cache[req.id]
        blocks = req.context_len // block_tokens
        if len(keys) < blocks:
            # Known prompt hashes remain shareable. Everything beyond that
            # proof uses a request-private identity, including a mixed block
            # containing the prompt's partial tail and generated outputs.
            parent = next(
                (
                    key
                    for key in reversed(keys)
                    if not isinstance(key, RequestLocalPrefixKey)
                ),
                None,
            )
            extra = make_extra_hash(self.model, req.cache_salt, req.reuse_group)
            keys += tuple(
                RequestLocalPrefixKey(
                    req.cache_identity, block_tokens, index, parent, extra
                )
                for index in range(len(keys), blocks)
            )
            cache[req.id] = keys
        return keys

    def _slot_key_function(self, req):
        """Resolve each key chain once for a lookup or publication batch."""
        keys = self._input_keys(req)
        traced = req.trace_hash_ids is not None
        fine = None

        def key_for(spec, index):
            nonlocal fine
            width = spec.block_tokens
            if traced and width < self.block_size:
                if fine is None:
                    fine = self._input_keys(req, fine=True)
                chain, unit = fine, req.trace_block_size
            else:
                chain, unit = keys, self.block_size
            containing = ((index + 1) * width - 1) // unit
            if containing >= len(chain):
                return None
            return spec.group_id, chain[containing], index % (unit // width)

        return keys, key_for

    def plan_reuse(self, req):
        state = (
            req.context_len,
            req.num_logical_token_blocks,
            self._cache_version,
            len(self.cache),
        )
        memo = self._plans.get(req.id)
        if memo is not None and memo[0] == state:
            return memo[1]
        plan = self._plan_reuse(req)
        self._plans[req.id] = (state, plan)
        return plan

    def _match_prefix(self, req, lookup, *, local_tokens=0, require_prefix=False):
        """Find the longest full prefix and the boundary all groups can restore."""
        keys, key_for = self._slot_key_function(req)
        start = local_tokens // self.block_size
        maximum = min(len(keys), (req.context_len - 1) // self.block_size)
        full = self.full_spec
        found = []
        # Mooncake checks its entire prefix but transfers only the missing suffix.
        for index in range(0 if require_prefix else start, maximum):
            page = lookup((full.group_id, keys[index], 0))
            if page is None:
                break
            if index >= start:
                found.append(page)

        contiguous = start + len(found)
        for blocks in range(contiguous, start, -1):
            boundary = blocks * self.block_size
            hits = []
            for spec in self.groups:
                if spec is full:
                    continue
                indices = (
                    spec.window_indices(boundary)
                    if spec.window_tokens
                    else range(start, blocks)
                )
                pairs = [(i, lookup(key_for(spec, i))) for i in indices]
                if any(page is None for _, page in pairs):
                    break
                # Leave the last EAGLE page private for the next forward pass.
                if spec.eagle:
                    pairs.pop()
                hits.append((spec.group_id, tuple(pairs)))
            else:
                selected = found[: blocks - start - full.eagle]
                full_hits = (full.group_id, tuple(enumerate(selected, start)))
                hits.insert(self._full_position, full_hits)
                return keys, contiguous * self.block_size, boundary, tuple(hits)
        return keys, contiguous * self.block_size, local_tokens, ()

    def _plan_reuse(self, req):
        keys, contiguous, matched, group_hits = self._match_prefix(req, self.cache.get)
        if contiguous > matched:
            req.shared_prefix_boundaries = (contiguous,)
        full_pairs = group_hits[self._full_position][1] if group_hits else ()
        return HybridReusePlan(
            req.id,
            keys,
            req.prefill_len // self.block_size,
            req.num_logical_token_blocks,
            bool(req.hash_ids),
            matched,
            max(0, req.prefill_len - matched),
            tuple(block for _, block in full_pairs),
            group_hits,
        )

    def _evict(self, block):
        key = block.block_hash
        if key is not None:
            copies = self.duplicates.get(key, {})
            if self.cache.get(key) is block:
                if copies:
                    first = next(iter(copies))
                    self.cache[key] = copies.pop(first)
                else:
                    self.cache.pop(key, None)
            else:
                copies.pop(block.block_number, None)
            if not copies:
                self.duplicates.pop(key, None)
            self.eviction_count += 1
            self._cache_version += 1
        block.clear_cache_metadata()

    def _register_page(self, block, key):
        """Index computed, restored and handed-off pages under the same identity."""
        block.block_hash, block.cached, block.is_full = key, True, True
        existing = self.cache.get(key)
        if existing is None:
            self.cache[key] = block
            return True
        if existing is not block:
            # Keep concurrent copies so evicting one cannot erase the others.
            self.duplicates.setdefault(key, {})[block.block_number] = block
        return False

    def _publish(self, spec, index, block, key_for, req):
        """Notify offload clients only for newly computed pages."""
        key = key_for(spec, index)
        if key is None:
            return False
        if block.block_hash != key:
            self._evict(block)
        if self._register_page(block, key):
            self._cache_version += 1
        for callback in self.publish_callbacks:
            callback(spec.group, index, block, req)
        return True

    def commit_input_cache(self, req):
        self.cache_computed(req)

    def cache_computed(self, req):
        tables = self.tables.get(req.id)
        if tables is None:
            return
        computed = req.num_computed_tokens
        shared = getattr(req, "shared_prefix_boundaries", None)
        state = (computed, req.context_len, shared)
        entry = self._committed.get(req.id)
        if entry is None or entry[0] != state:
            # A window page becomes publishable only once its retention
            # boundary (or EAGLE extension) is crossed; until the recorded
            # threshold, only full-group pages can change.
            windows = (
                entry is None
                or entry[0][2] != shared
                or entry[1] is None
                or computed >= entry[1]
            )
            threshold = self._publish_computed(req, tables, computed, windows)
            self._committed[req.id] = (state, threshold if windows else entry[1])
        req.input_cache_committed = not req.is_prefill

    def _publish_computed(self, req, tables, computed, windows=True):
        """Publish newly complete retained pages; return the next window threshold.

        The threshold is None when window pages must be checked again at the
        next change, for example after a page lacked its slot key.
        """
        keys, key_for = self._slot_key_function(req)
        interval = self.layout.retention_interval
        prefill_boundary = (
            max(0, req.prefill_len - 1) // self.block_size * self.block_size
        )
        all_boundaries = [
            boundary
            for boundary in (
                *getattr(req, "shared_prefix_boundaries", ()),
                prefill_boundary,
            )
            if boundary
        ]
        extra_boundaries = [
            boundary for boundary in all_boundaries if boundary <= computed
        ]
        deferred = False
        for spec in self.groups:
            table = tables[spec.group_id]
            bt = spec.block_tokens
            if not spec.window_tokens:
                end = min(computed // bt, len(keys))
                start = self.cached_progress[req.id]
                self.cached_progress[req.id] = end
                for index in range(start, end):
                    block = table[index]
                    if not block.cached:
                        self._publish(spec, index, block, key_for, req)
                continue
            if not windows or not table:
                continue
            if not self._tails_fit_segments:
                for index, block in list(table.items()):
                    if (
                        not block.cached
                        and (index + 1) * bt <= computed
                        and self._retained(spec, index, computed, extra_boundaries)
                    ):
                        deferred |= not self._publish(spec, index, block, key_for, req)
                continue
            # Window pages are retained only in the tail runs before each
            # retention segment end, shared prefix and prompt boundary. Window
            # tables hold ascending indices, so visiting the retained indices
            # in order publishes in table order.
            lowest = next(iter(table))
            boundaries = list(extra_boundaries)
            if interval:
                # Smallest segment end whose tail reaches ``lowest``.
                first = max(1, -(-(lowest - spec.eagle + 1) * bt // interval))
                boundaries.extend(
                    k * interval for k in range(first, computed // interval + 1)
                )
            candidates = set()
            for boundary in boundaries:
                candidates.update(spec.window_indices(boundary, lowest))
            for index in sorted(candidates):
                block = table.get(index)
                if (
                    block is not None
                    and not block.cached
                    and (index + 1) * bt <= computed
                ):
                    deferred |= not self._publish(spec, index, block, key_for, req)
        if not windows:
            return None
        if deferred or not self._tails_fit_segments:
            return None
        return self._window_threshold(computed, all_boundaries)

    def _window_threshold(self, computed, boundaries):
        """Smallest position past ``computed`` that can complete a retained run.

        Tails before a boundary are complete at the boundary; an EAGLE run
        ends one page past it. Boundaries are multiples of every page width.
        """
        candidates = list(boundaries)
        interval = self.layout.retention_interval
        if interval:
            segment = computed // interval * interval
            candidates += [segment, segment + interval]
        threshold = float("inf")
        for spec in self.groups:
            if not spec.window_tokens:
                continue
            extension = spec.block_tokens if spec.eagle else 0
            for boundary in candidates:
                for value in (boundary, boundary + extension):
                    if computed < value < threshold:
                        threshold = value
        return threshold

    def _retained(self, spec, index, computed, extra_boundaries):
        """Whether window page ``index`` lies in a retained tail run."""
        boundaries = list(extra_boundaries)
        interval = self.layout.retention_interval
        if interval:
            # EAGLE's retained run extends one block beyond the boundary.
            # Shift before locating the segment, including its first block.
            boundary = (
                (index - spec.eagle) * spec.block_tokens // interval
            ) * interval + interval
            if 0 < boundary <= computed:
                boundaries.append(boundary)
        return any(index in spec.window_indices(boundary) for boundary in boundaries)

    def forget_request(self, request_id):
        self.keys.pop(request_id, None)
        self.fine_keys.pop(request_id, None)
        self._plans.pop(request_id, None)
