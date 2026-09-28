from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from preprocess import trace_edges


def _spans() -> pd.DataFrame:
    rows = []
    pre_latencies = [1.0, 2.0, 10.0]
    post_latencies = [3.0, 4.0, 20.0]
    seconds = [91, 92, 98, 101, 102, 108]
    for index, (second, latency) in enumerate(
        zip(seconds, pre_latencies + post_latencies)
    ):
        parent_id = f"parent-{index}"
        rows.append(
            {
                "traceID": f"trace-{index}",
                "spanID": parent_id,
                "serviceName": "caller",
                "operationName": "GET",
                "startTimeMillis": second * 1000,
                "duration": latency,
                "statusCode": 0,
                "parentSpanID": np.nan,
            }
        )
        rows.append(
            {
                "traceID": f"trace-{index}",
                "spanID": f"child-{index}",
                "serviceName": "callee",
                "operationName": "GET /endpoint",
                "startTimeMillis": second * 1000,
                "duration": latency / 2,
                "statusCode": 0,
                "parentSpanID": parent_id,
            }
        )
    return pd.DataFrame(rows)


def test_load_spans_reads_raw_csv_directly(tmp_path: Path) -> None:
    trace_csv = tmp_path / "traces.csv"
    _spans().to_csv(trace_csv, index=False)

    loaded = trace_edges._load_spans(trace_csv)

    assert len(loaded) == len(_spans())
    assert list(loaded.columns) == trace_edges.TRACE_COLS
    assert loaded["traceID"].map(type).eq(str).all()
    assert loaded["spanID"].map(type).eq(str).all()


def test_window_summary_recomputes_pre_post_mean_and_p95(monkeypatch) -> None:
    load_count = 0

    def load_spans(_trace_csv: Path) -> pd.DataFrame:
        nonlocal load_count
        load_count += 1
        return _spans()

    monkeypatch.setattr(trace_edges, "_load_spans", load_spans)
    expected = {
        "pre_latency_mean": np.mean([1.0, 2.0, 10.0]),
        "pre_latency_p95": np.quantile([1.0, 2.0, 10.0], 0.95),
        "post_latency_mean": np.mean([3.0, 4.0, 20.0]),
        "post_latency_p95": np.quantile([3.0, 4.0, 20.0], 0.95),
    }

    for _ in range(2):
        summary = trace_edges.build_window_edge_summary(
            trace_csv=Path("raw/traces.csv"),
            inject_time=100,
            onset_offset_sec=0,
            window_sec=10,
            known_nodes={"caller", "callee"},
        )
        assert len(summary) == 1
        row = summary.iloc[0]
        assert row["caller"] == "caller"
        assert row["callee"] == "callee"
        for column, value in expected.items():
            assert row[column] == value

    assert load_count == 2
