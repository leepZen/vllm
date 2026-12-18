# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in prefill spans retained until the next measurement reset."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from socket import gethostname
from time import monotonic_ns
from typing import Any, Literal


def interval(start: int, end: int) -> dict[str, int]:
    return {"start_ns": start, "end_ns": end, "duration_ns": end - start}


class PrefillLatency:
    def __init__(self) -> None:
        self.requests: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self.totals: dict[str, int] = {}

    def record(
        self, request_id: str, segment: str, start: int, end: int, **details: Any
    ) -> None:
        spans = self.requests.setdefault(request_id, {})
        spans.setdefault(segment, []).append({**interval(start, end), **details})

    def add_total(self, segment: str, duration_ns: int) -> None:
        self.totals[segment] = self.totals.get(segment, 0) + duration_ns

    def snapshot(self) -> dict[str, Any]:
        return {
            "host": gethostname(),
            "requests": {
                req_id: {
                    name: [span.copy() for span in spans]
                    for name, spans in segments.items()
                }
                for req_id, segments in self.requests.items()
            },
            "shared_totals_ns": self.totals.copy(),
        }


_CACHE_HIT_FIELDS = ("hbm_hit_tokens", "dram_hit_tokens", "mooncake_hit_tokens")
_MOONCAKE_TIMING_FIELDS = (
    "mooncake_read_ns",
    "mooncake_batch_query_ns",
    "mooncake_batch_get_ns",
)


@dataclass
class _PrefillCacheHits:
    hbm_tokens: int
    valid_prefix_tokens: int
    external_details: tuple[int, bool] | None

    def counts(self) -> dict[str, int | None]:
        hbm = min(self.hbm_tokens, self.valid_prefix_tokens)
        external = self.valid_prefix_tokens - hbm
        if external == 0:
            dram, mooncake = 0, 0
        elif self.external_details is None:
            dram, mooncake = None, None
        else:
            dram_prefix, mooncake_l2 = self.external_details
            # The external interval begins where the HBM prefix ends.
            dram = max(0, min(dram_prefix, self.valid_prefix_tokens) - hbm)
            mooncake = external - dram if mooncake_l2 or dram == external else None
        return {
            "hbm_hit_tokens": hbm,
            "dram_hit_tokens": dram,
            "mooncake_hit_tokens": mooncake,
            "external_hit_tokens": external,
        }


def _cache_hit_totals(requests: dict[str, Any]) -> dict[str, int | None]:
    totals: dict[str, int | None] = {field: 0 for field in _CACHE_HIT_FIELDS}
    for request in requests.values():
        for prefill in request.get("prefill_total", ()):
            for field, total in totals.items():
                count = prefill.get(field)
                totals[field] = (
                    total + count if total is not None and count is not None else None
                )
    return totals


def _worker_cache_hit_counts(
    retrievals: list[dict[str, Any]], start: int, end: int
) -> tuple[int, int] | None:
    ranges_by_rank = defaultdict(set)
    for span in retrievals:
        ranges_by_rank[span["worker_rank"]].update(
            (max(start, left), min(end, right), tier)
            for left, right, tier in span["token_ranges"]
            if left < end and start < right
        )
    mooncake_ranges = []
    for ranges in ranges_by_rank.values():
        cursor = start
        for left, right, tier in sorted(ranges):
            if left != cursor or tier not in ("dram", "mooncake"):
                return None
            if tier == "mooncake":
                mooncake_ranges.append((left, right))
            cursor = right
        if cursor != end:
            return None
    if not ranges_by_rank:
        return None

    # A token needs a Mooncake read if any rank read its shard there.
    mooncake = 0
    cursor = start
    for left, right in sorted(mooncake_ranges):
        mooncake += max(0, right - max(left, cursor))
        cursor = max(cursor, right)
    return end - start - mooncake, mooncake


def merge_worker_cache_stats(snapshot: dict[str, Any]) -> None:
    """Add worker-side prefill reads to the scheduler's snapshot."""
    requests = snapshot["requests"]
    has_worker_stats = False
    for request in requests.values():
        retrievals = request.get("kv_retrieval", [])
        reads = request.get("mooncake_read", [])
        if not (retrievals or reads):
            continue
        has_worker_stats = True
        loaded_only_from_dram = False
        for prefill in request.get("prefill_total", ()):
            external = prefill.get("external_hit_tokens", 0)
            if not external or prefill.get("dram_hit_tokens") is not None:
                continue
            hbm = prefill["hbm_hit_tokens"]
            counts = _worker_cache_hit_counts(retrievals, hbm, hbm + external)
            if counts is not None:
                prefill["dram_hit_tokens"], prefill["mooncake_hit_tokens"] = counts
                loaded_only_from_dram = counts[1] == 0

        reads_by_rank = defaultdict(list)
        for read in reads:
            reads_by_rank[read["worker_rank"]].append(read)
        for lookup in request.get("cache_lookup", ()):
            if lookup["source"] != "external":
                continue
            if reads:
                for field in _MOONCAKE_TIMING_FIELDS:
                    if lookup.get(field) is not None:
                        continue
                    if all(read.get(field) is not None for read in reads):
                        lookup[field] = max(
                            sum(read[field] for read in rank_reads)
                            for rank_reads in reads_by_rank.values()
                        )
            elif loaded_only_from_dram:
                for field in _MOONCAKE_TIMING_FIELDS:
                    if lookup.get(field) is None:
                        lookup[field] = 0
    if has_worker_stats:
        snapshot["cache_hit_tokens"] = _cache_hit_totals(requests)


class SchedulerPrefillLatency(PrefillLatency):
    def __init__(self) -> None:
        super().__init__()
        # Scheduler enqueue and prefill start, respectively.
        self.queued: dict[str, tuple[int, int]] = {}
        self.checked: dict[str, int] = {}
        self.lookup_started: dict[str, int] = {}
        self.load_started: dict[str, int] = {}
        self.first_scheduled: dict[str, int] = {}
        self._cache_hits: dict[str, _PrefillCacheHits] = {}

    def enqueue(self, request_id: str) -> None:
        now = monotonic_ns()
        self.queued[request_id] = (now, now)
        self.requests.setdefault(request_id, {})

    def record_input_queue(self, request_id: str, start_ns: int, end_ns: int) -> None:
        self.record(request_id, "input_queue", start_ns, end_ns)
        if (queued := self.queued.get(request_id)) is not None:
            scheduler_enqueue_ns, prefill_start_ns = queued
            # Later ADD messages for a streaming session do not start its prefill.
            if end_ns <= scheduler_enqueue_ns:
                self.queued[request_id] = (
                    scheduler_enqueue_ns,
                    min(prefill_start_ns, start_ns),
                )

    def check(self, request_id: str) -> None:
        queued = self.queued.get(request_id)
        if queued is not None and request_id not in self.checked:
            scheduler_enqueue_ns, _ = queued
            now = monotonic_ns()
            self.checked[request_id] = now
            self.record(request_id, "waiting", scheduler_enqueue_ns, now)

    def schedule(self, request_id: str) -> None:
        if request_id in self.checked and request_id not in self.first_scheduled:
            now = monotonic_ns()
            self.first_scheduled[request_id] = now
            self.record(request_id, "scheduling", self.checked[request_id], now)

    def record_cache_lookup(
        self,
        request_id: str,
        start: int,
        end: int,
        *,
        source: Literal["local", "external"],
        matched_tokens: int | None = None,
        mooncake_read_timings_ns: tuple[dict[str, int | None], ...] = (),
    ) -> None:
        """Aggregate call timings and newly completed Mooncake prefetches."""
        lookups = self.requests[request_id].setdefault("cache_lookup", [])
        for lookup in lookups:
            if lookup["source"] == source:
                break
        else:
            lookup = {
                "source": source,
                "start_ns": start,
                "calls": 0,
                "total_call_ns": 0,
            }
            lookups.append(lookup)

        lookup["end_ns"] = end
        lookup["duration_ns"] = end - lookup["start_ns"]
        lookup["calls"] += 1
        lookup["total_call_ns"] += end - start

        if source == "external":
            for timings in mooncake_read_timings_ns:
                for field in _MOONCAKE_TIMING_FIELDS:
                    duration = timings.get(field)
                    total = lookup.get(field, 0)
                    lookup[field] = (
                        total + duration
                        if total is not None and duration is not None
                        else None
                    )
            lookup["matched_tokens"] = matched_tokens
            lookup["pending_count"] = lookup.get("pending_count", 0)
            if matched_tokens is None:
                lookup["pending_count"] += 1
                self.lookup_started.setdefault(request_id, start)
            else:
                result_start = self.lookup_started.pop(request_id, start)
                if "first_result_call" not in lookup:
                    lookup["first_result_call"] = lookup["calls"]
                    lookup["later_result_count"] = 0
                    lookup["later_result_total_ns"] = 0
                    self.record(
                        request_id, "external_lookup_elapsed", result_start, end
                    )
                else:
                    lookup["later_result_count"] += 1
                    lookup["later_result_total_ns"] += end - result_start

    def stage_cache_hits(
        self,
        request_id: str,
        hbm_tokens: int,
        external_tokens: int,
        external_details: tuple[int, bool] | None,
    ) -> None:
        """Stage the first accepted prefix, or a retry after losing all hits."""
        previous = self._cache_hits.get(request_id)
        if previous is None or previous.valid_prefix_tokens == 0:
            self._cache_hits[request_id] = _PrefillCacheHits(
                hbm_tokens, hbm_tokens + external_tokens, external_details
            )

    def trim_cache_hits(self, request_id: str, valid_prefix_tokens: int) -> None:
        """Limit the pending attribution to the prefix still valid for prefill."""
        if (hits := self._cache_hits.get(request_id)) is not None:
            hits.valid_prefix_tokens = min(
                hits.valid_prefix_tokens, valid_prefix_tokens
            )

    def finish(self, request_id: str, result_ready_ns: int | None = None) -> None:
        queued = self.queued.pop(request_id, None)
        self.checked.pop(request_id, None)
        self.lookup_started.pop(request_id, None)
        self.load_started.pop(request_id, None)
        self.first_scheduled.pop(request_id, None)
        hits = self._cache_hits.pop(request_id, None)
        if queued is not None and result_ready_ns is not None:
            _, prefill_start_ns = queued
            now = monotonic_ns()
            self.record(
                request_id,
                "first_token",
                result_ready_ns,
                now,
                boundary="engine_result_to_first_token",
            )
            self.record(
                request_id,
                "prefill_total",
                prefill_start_ns,
                now,
                **(hits.counts() if hits is not None else {}),
            )

    def snapshot(self) -> dict[str, Any]:
        snapshot = super().snapshot()
        for request in snapshot["requests"].values():
            for lookup in request.get("cache_lookup", ()):
                if lookup["source"] == "external":
                    for field in _MOONCAKE_TIMING_FIELDS:
                        lookup.setdefault(field, None)
        snapshot["cache_hit_tokens"] = _cache_hit_totals(snapshot["requests"])
        return snapshot

    def reset(self) -> None:
        self.requests.clear()
        self.totals.clear()
        self.queued.clear()
        self.checked.clear()
        self.lookup_started.clear()
        self.load_started.clear()
        self.first_scheduled.clear()
        self._cache_hits.clear()


_worker_trace: ContextVar[tuple[PrefillLatency, tuple[str, ...]] | None] = ContextVar(
    "worker_prefill_trace", default=None
)


def start_request_kv_load(request_id: str) -> int | None:
    trace = _worker_trace.get()
    return monotonic_ns() if trace is not None and request_id in trace[1] else None


def finish_request_kv_load(request_id: str, start_ns: int, boundary: str) -> None:
    trace = _worker_trace.get()
    if trace is not None and request_id in trace[1]:
        trace[0].record(
            request_id, "load_cache", start_ns, monotonic_ns(), boundary=boundary
        )


def _sum_known_durations(durations: Iterable[int | None]) -> int | None:
    total = 0
    for duration in durations:
        if duration is None:
            return None
        total += duration
    return total


def record_kv_retrieval(
    request_id: str,
    start_ns: int,
    token_ranges: Iterable[tuple[int, int, str]],
    mooncake_reads: Iterable[tuple[int, int, int | None, int | None]],
    *,
    failed: bool | None = None,
) -> None:
    """Record the host retrieve call separately from its native Mooncake reads."""
    trace = _worker_trace.get()
    if trace is None or request_id not in trace[1]:
        return

    recorder, _ = trace
    end_ns = monotonic_ns()
    # The Ascend adapter also calls this on exceptions and empty retrievals.
    # Token ranges alone do not tell us whether the entire load succeeded.
    recorder.record(
        request_id,
        "load_cache",
        start_ns,
        end_ns,
        boundary="lmcache_ascend_retrieve_host",
        failed=failed,
    )
    ranges = list(token_ranges)
    if ranges:
        recorder.record(
            request_id, "kv_retrieval", start_ns, end_ns, token_ranges=ranges
        )
    reads = list(mooncake_reads)
    if reads:
        starts, ends, query_times, get_times = zip(*reads)
        recorder.record(
            request_id,
            "mooncake_read",
            min(starts),
            max(ends),
            calls=len(reads),
            mooncake_read_ns=sum(end - start for start, end in zip(starts, ends)),
            mooncake_batch_query_ns=_sum_known_durations(query_times),
            mooncake_batch_get_ns=_sum_known_durations(get_times),
        )


@contextmanager
def worker_trace(
    recorder: PrefillLatency, request_ids: tuple[str, ...]
) -> Iterator[None]:
    token = _worker_trace.set((recorder, request_ids))
    try:
        yield
    finally:
        _worker_trace.reset(token)


@contextmanager
def trace_kv_load(boundary: str, request_id: str | None = None) -> Iterator[None]:
    trace = _worker_trace.get()
    if trace is None or (request_id is not None and request_id not in trace[1]):
        yield
        return

    recorder, _ = trace
    start = monotonic_ns()
    yield
    end = monotonic_ns()
    if request_id is None:
        recorder.add_total(boundary, end - start)
    else:
        recorder.record(request_id, "load_cache", start, end, boundary=boundary)
