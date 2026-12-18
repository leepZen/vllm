# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.entrypoints.serve.prefill_latency import router
from vllm.v1.metrics.prefill_device import read_npu_profile
from vllm.v1.metrics.prefill_latency import (
    PrefillLatency,
    SchedulerPrefillLatency,
    merge_worker_cache_stats,
    record_kv_retrieval,
    worker_trace,
)


def test_prefill_total_starts_at_engine_input_queue():
    recorder = SchedulerPrefillLatency()
    with patch(
        "vllm.v1.metrics.prefill_latency.monotonic_ns", side_effect=[200, 300, 500]
    ):
        recorder.enqueue("request")
        recorder.record_input_queue("request", 50, 100)
        recorder.check("request")
        recorder.finish("request", 400)

    spans = recorder.snapshot()["requests"]["request"]
    assert spans["waiting"][0]["start_ns"] == 200
    assert spans["prefill_total"] == [
        {"start_ns": 50, "end_ns": 500, "duration_ns": 450}
    ]


def test_reset_discards_requests_that_were_already_in_flight():
    recorder = SchedulerPrefillLatency()
    recorder.enqueue("old")
    recorder.check("old")
    recorder.schedule("old")
    initial = recorder.snapshot()

    recorder.reset()
    recorder.finish("old", 1)
    recorder.enqueue("new")
    recorder.check("new")

    assert set(initial["requests"]) == {"old"}
    assert set(recorder.snapshot()["requests"]) == {"new"}


def test_cache_hits_use_valid_prefix_and_reset_between_runs():
    recorder = SchedulerPrefillLatency()
    recorder.enqueue("mixed")
    recorder.stage_cache_hits("mixed", 256, 384, (384, True))
    recorder.trim_cache_hits("mixed", 576)
    recorder.stage_cache_hits("mixed", 576, 0, None)
    recorder.finish("mixed", 1)
    recorder.finish("mixed", 1)

    recorder.enqueue("hbm")
    recorder.stage_cache_hits("hbm", 256, 0, None)
    recorder.finish("hbm", 1)

    snapshot = recorder.snapshot()
    mixed = snapshot["requests"]["mixed"]["prefill_total"]
    assert len(mixed) == 1
    assert mixed[0]["hbm_hit_tokens"] == 256
    assert mixed[0]["dram_hit_tokens"] == 128
    assert mixed[0]["mooncake_hit_tokens"] == 192
    assert snapshot["cache_hit_tokens"] == {
        "hbm_hit_tokens": 512,
        "dram_hit_tokens": 128,
        "mooncake_hit_tokens": 192,
    }

    recorder.enqueue("in-flight")
    recorder.stage_cache_hits("in-flight", 256, 384, (384, True))
    recorder.reset()
    recorder.finish("in-flight", 1)
    assert recorder.snapshot()["cache_hit_tokens"] == {
        "hbm_hit_tokens": 0,
        "dram_hit_tokens": 0,
        "mooncake_hit_tokens": 0,
    }


def test_cache_hits_report_unavailable_attribution():
    recorder = SchedulerPrefillLatency()
    recorder.enqueue("legacy")
    recorder.stage_cache_hits("legacy", 256, 384, None)
    recorder.finish("legacy", 1)
    recorder.enqueue("other-l2")
    recorder.stage_cache_hits("other-l2", 256, 384, (384, False))
    recorder.finish("other-l2", 1)

    snapshot = recorder.snapshot()
    other = snapshot["requests"]["other-l2"]["prefill_total"][0]
    assert other["dram_hit_tokens"] == 128
    assert other["mooncake_hit_tokens"] is None
    assert snapshot["cache_hit_tokens"] == {
        "hbm_hit_tokens": 512,
        "dram_hit_tokens": None,
        "mooncake_hit_tokens": None,
    }


def test_cache_lookup_aggregates_attempts_by_source():
    recorder = SchedulerPrefillLatency()
    recorder.enqueue("request")
    recorder.record_cache_lookup("request", 10, 13, source="local")
    recorder.record_cache_lookup("request", 15, 20, source="external")
    initial = recorder.snapshot()["requests"]["request"]
    recorder.record_cache_lookup("request", 120, 122, source="local")
    recorder.record_cache_lookup(
        "request", 124, 126, source="external", matched_tokens=0
    )
    recorder.record_cache_lookup(
        "request", 130, 134, source="external", matched_tokens=8
    )
    recorder.record_cache_lookup("request", 140, 142, source="external")
    recorder.record_cache_lookup(
        "request", 160, 165, source="external", matched_tokens=16
    )
    recorder.record_cache_lookup("request", 180, 181, source="external")

    spans = recorder.snapshot()["requests"]["request"]
    assert len(spans["cache_lookup"]) == 2
    assert [entry["calls"] for entry in initial["cache_lookup"]] == [1, 1]
    assert spans["cache_lookup"] == [
        {
            "source": "local",
            "start_ns": 10,
            "end_ns": 122,
            "duration_ns": 112,
            "calls": 2,
            "total_call_ns": 5,
        },
        {
            "source": "external",
            "start_ns": 15,
            "end_ns": 181,
            "duration_ns": 166,
            "calls": 6,
            "total_call_ns": 19,
            "matched_tokens": None,
            "pending_count": 3,
            "first_result_call": 2,
            "later_result_count": 2,
            "later_result_total_ns": 29,
            "mooncake_read_ns": None,
            "mooncake_batch_query_ns": None,
            "mooncake_batch_get_ns": None,
        },
    ]
    assert spans["external_lookup_elapsed"] == [
        {"start_ns": 15, "end_ns": 126, "duration_ns": 111}
    ]


def test_npu_profile_counts_overlapping_tasks_once(tmp_path: Path):
    (tmp_path / "kernel_details.csv").write_text(
        "Accelerator Core,Start Time(us),Duration(us)\n"
        "AI_CORE,10,3\nAI_CORE,12,3\nAI_CPU,20,8\n",
        encoding="utf-8",
    )
    h2d = {"operation": "HostToDevice", "Start Time": 13, "End Time": 15}
    d2h = {"operation": "DeviceToHost", "Start Time": 15, "End Time": 20}
    (tmp_path / "trace_view.json").write_text(
        json.dumps([{"args": h2d}, {"args": d2h}]), encoding="utf-8"
    )

    assert read_npu_profile(tmp_path) == {"ai_core": 5000, "h2d": 2000}


def test_prefill_latency_api_reads_and_resets_request_spans():
    recorder = SchedulerPrefillLatency()
    recorder.enqueue("request")
    recorder.check("request")
    recorder.record_cache_lookup(
        "request",
        1,
        2,
        source="external",
        matched_tokens=32,
        mooncake_read_timings_ns=(
            {
                "mooncake_read_ns": 5_250_000,
                "mooncake_batch_query_ns": 250_000,
                "mooncake_batch_get_ns": 4_750_000,
            },
        ),
    )
    recorder.record_cache_lookup("request", 3, 4, source="external", matched_tokens=32)
    recorder.stage_cache_hits("request", 16, 32, (32, True))
    recorder.finish("request", 1)

    async def prefill_latency(reset: bool = False):
        if reset:
            recorder.reset()
            return [None]
        return [recorder.snapshot()]

    app = FastAPI()
    app.state.engine_client = SimpleNamespace(prefill_latency=prefill_latency)
    app.include_router(router)
    with TestClient(app) as client:
        url = "/v1/prefill_latency"
        payload = client.get(url).json()
        span = payload["engines"][0]["requests"]["request"]["waiting"][0]
        assert span["duration_ns"] == span["end_ns"] - span["start_ns"]
        lookup = payload["engines"][0]["requests"]["request"]["cache_lookup"][0]
        assert lookup["mooncake_read_ns"] == 5_250_000
        assert lookup["mooncake_batch_query_ns"] == 250_000
        assert lookup["mooncake_batch_get_ns"] == 4_750_000
        assert payload["engines"][0]["cache_hit_tokens"] == {
            "hbm_hit_tokens": 16,
            "dram_hit_tokens": 16,
            "mooncake_hit_tokens": 16,
        }
        assert client.post(f"{url}/reset").json() == {"reset": True}
        assert client.get(url).json()["engines"][0]["requests"] == {}


def test_mooncake_duration_keeps_zero_and_marks_incomplete_measurement():
    recorder = SchedulerPrefillLatency()
    recorder.enqueue("no-read")
    recorder.enqueue("retry")
    recorder.record_cache_lookup(
        "no-read",
        1,
        2,
        source="external",
        matched_tokens=0,
        mooncake_read_timings_ns=(
            {
                "mooncake_read_ns": 0,
                "mooncake_batch_query_ns": 0,
                "mooncake_batch_get_ns": 0,
            },
        ),
    )
    recorder.record_cache_lookup(
        "retry",
        1,
        2,
        source="external",
        matched_tokens=0,
        mooncake_read_timings_ns=(
            {"mooncake_read_ns": 10, "mooncake_batch_query_ns": 2},
            {"mooncake_read_ns": 20, "mooncake_batch_query_ns": 3},
        ),
    )
    requests = recorder.snapshot()["requests"]
    assert requests["no-read"]["cache_lookup"][0]["mooncake_read_ns"] == 0
    assert requests["no-read"]["cache_lookup"][0]["mooncake_batch_get_ns"] == 0
    assert requests["retry"]["cache_lookup"][0]["mooncake_read_ns"] == 30
    assert requests["retry"]["cache_lookup"][0]["mooncake_batch_query_ns"] == 5
    assert requests["retry"]["cache_lookup"][0]["mooncake_batch_get_ns"] is None
    recorder.record_cache_lookup(
        "retry",
        3,
        4,
        source="external",
        matched_tokens=0,
        mooncake_read_timings_ns=({"mooncake_read_ns": None},),
    )
    requests = recorder.snapshot()["requests"]
    assert requests["retry"]["cache_lookup"][0]["mooncake_read_ns"] is None
    assert requests["retry"]["cache_lookup"][0]["mooncake_batch_query_ns"] is None


def _render_report(snapshot: dict) -> str:
    report = (
        Path(__file__).resolve().parents[3] / "tools/profiler/report_prefill_latency.py"
    )
    return subprocess.run(
        [sys.executable, str(report), "-"],
        input=json.dumps({"engines": [snapshot]}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout


def test_report_displays_mooncake_read_ms_next_to_external_call_sum():
    recorder = SchedulerPrefillLatency()
    for request_id, total, query, get in (
        ("measured", 5_250_000, 250_000, 4_750_000),
        ("no-read", 0, 0, 0),
    ):
        recorder.enqueue(request_id)
        recorder.record_cache_lookup(
            request_id,
            0,
            1_000_000,
            source="external",
            matched_tokens=32,
            mooncake_read_timings_ns=(
                {
                    "mooncake_read_ns": total,
                    "mooncake_batch_query_ns": query,
                    "mooncake_batch_get_ns": get,
                },
            ),
        )

    snapshot = recorder.snapshot()
    snapshot["requests"]["legacy"] = {
        "cache_lookup": [
            {
                "source": "external",
                "start_ns": 0,
                "end_ns": 1,
                "duration_ns": 1,
                "mooncake_read_ns": 1_500_000,
            }
        ]
    }
    output = _render_report(snapshot)
    lookup = output.split("### Cache lookup (ms)", maxsplit=1)[1]
    assert (
        "External call sum | Mooncake read (ms) | Mooncake BatchQuery (ms) | "
        "Mooncake BatchGet (ms) | External first"
    ) in lookup
    assert "| measured | 0 | — | 1 | 1.000 | 5.250 | 0.250 | 4.750 |" in lookup
    assert "| no-read | 0 | — | 1 | 1.000 | 0.000 | 0.000 | 0.000 |" in lookup
    assert "| legacy | 0 | — | 1 | 0.000 | 1.500 | — | — |" in lookup


def test_worker_retrieval_stats_reach_the_prefill_report():
    scheduler = SchedulerPrefillLatency()
    scheduler.enqueue("ssd")
    scheduler.record_cache_lookup("ssd", 1, 2, source="external", matched_tokens=64)
    scheduler.stage_cache_hits("ssd", 0, 64, None)
    scheduler.trim_cache_hits("ssd", 48)
    scheduler.finish("ssd", 3)
    snapshot = scheduler.snapshot()
    requests = snapshot["requests"]

    ranks = [
        (
            [(0, 16, "dram"), (16, 64, "mooncake")],
            (1_000_000, 7_000_000, 500_000, 4_000_000),
        ),
        (
            [(0, 24, "dram"), (24, 64, "mooncake")],
            (1_000_000, 5_000_000, 750_000, 3_000_000),
        ),
    ]
    for rank, (ranges, read) in enumerate(ranks):
        worker = PrefillLatency()
        with (
            worker_trace(worker, ("ssd",)),
            patch(
                "vllm.v1.metrics.prefill_latency.monotonic_ns", return_value=8_000_010
            ),
        ):
            record_kv_retrieval("ssd", 10, ranges, [read], failed=False)
        for segment, spans in worker.snapshot()["requests"]["ssd"].items():
            requests["ssd"].setdefault(segment, []).extend(
                {**span, "worker_rank": rank, "host": "a5"} for span in spans
            )

    merge_worker_cache_stats(snapshot)
    assert len(requests["ssd"]["load_cache"]) == 2
    assert snapshot["cache_hit_tokens"] == {
        "hbm_hit_tokens": 0,
        "dram_hit_tokens": 16,
        "mooncake_hit_tokens": 32,
    }
    output = _render_report(snapshot)
    assert "| ssd | 0 | 16 | 32 |" in output
    assert "| ssd | 0 | — | 1 | 0.000 | 6.000 | 0.750 | 4.000 |" in output
    loads = output.split("### KV loads (ms)")[1].split("### Worker")[0]
    for rank in range(2):
        row = f"| ssd | lmcache_ascend_retrieve_host | {rank} | a5 | 1 | 0 | 8.000 |"
        assert loads.count(row) == 1


def test_kv_load_report_accepts_legacy_retrievals_without_double_counting():
    retrieval = {"worker_rank": 3, "host": "a5", "duration_ns": 2_000_000}
    requests = {
        "old": {"kv_retrieval": [retrieval, retrieval]},
        "both": {
            "kv_retrieval": [retrieval],
            "load_cache": [{**retrieval, "boundary": "explicit", "failed": True}],
        },
    }
    output = _render_report({"requests": requests})
    loads = output.split("### KV loads (ms)")[1].split("### Worker")[0]
    assert "| old | lmcache_ascend_retrieve_host | 3 | a5 | 2 | — | 4.000 |" in loads
    assert "| both | explicit | 3 | a5 | 1 | 1 | 2.000 |" in loads
    assert loads.count("| both |") == 1


def test_kv_load_timing_does_not_require_mooncake_reads_or_a_token_range():
    worker = PrefillLatency()
    with worker_trace(worker, ("dram", "empty")):
        record_kv_retrieval("dram", 1, [(0, 16, "dram")], [])
        record_kv_retrieval("empty", 1, [], [], failed=True)
        record_kv_retrieval("untracked", 1, [], [])
    requests = worker.snapshot()["requests"]
    assert set(requests) == {"dram", "empty"}
    load = requests["dram"]["load_cache"][0]
    assert load["duration_ns"] == requests["dram"]["kv_retrieval"][0]["duration_ns"]
    assert load["failed"] is None
    assert set(requests["empty"]) == {"load_cache"}
    assert requests["empty"]["load_cache"][0]["failed"] is True


def test_worker_retrieval_does_not_fill_unknown_fields():
    scheduler = SchedulerPrefillLatency()
    scheduler.enqueue("mixed")
    scheduler.record_cache_lookup("mixed", 1, 2, source="external", matched_tokens=16)
    scheduler.stage_cache_hits("mixed", 0, 16, None)
    scheduler.finish("mixed", 3)
    snapshot = scheduler.snapshot()
    request = snapshot["requests"]["mixed"]
    request["kv_retrieval"] = [
        {"worker_rank": 0, "token_ranges": [(0, 16, "mooncake")]},
        {"worker_rank": 1, "token_ranges": [(0, 8, "dram")]},
    ]
    request["mooncake_read"] = [{"worker_rank": 0, "mooncake_read_ns": 100}]

    merge_worker_cache_stats(snapshot)

    assert request["prefill_total"][0]["mooncake_hit_tokens"] is None
    assert request["cache_lookup"][0]["mooncake_read_ns"] == 100
    assert request["cache_lookup"][0]["mooncake_batch_get_ns"] is None
