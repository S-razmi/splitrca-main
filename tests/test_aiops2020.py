from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from model.graph import build_microservice_graph
from preprocess.aiops2020 import (
    FaultCase,
    _as_utc,
    _metric_tensor,
    build_aiops_edge_table,
    preprocess_aiops2020,
)
from preprocess.misc import sample_split
from preprocess.trace_edges import build_window_edge_summaries_from_parquet
from preprocess.trace_edges import build_window_edge_summaries


def _case() -> FaultCase:
    return FaultCase(
        fault_id=101,
        root_cause="docker_001",
        fault_type="cpu-fault",
        inject_time=pd.Timestamp("2020-05-22 00:48:00", tz="Asia/Shanghai").tz_convert("UTC"),
        duration_seconds=300,
    )


def test_naive_source_timestamps_are_converted_from_shanghai_to_utc() -> None:
    converted = _as_utc(pd.Series(["2020-05-22 00:48:00"]), "test")
    assert converted.iloc[0] == pd.Timestamp("2020-05-21 16:48:00", tz="UTC")

    with pytest.raises(ValueError, match="must be naive"):
        _as_utc(pd.Series([pd.Timestamp("2020-05-22 00:48:00", tz="UTC")]), "test")


def test_metric_tensor_averages_duplicates_and_does_not_backfill() -> None:
    case = _case()
    rows = [
        pd.DataFrame(
            {
                "datetime": [case.start + pd.Timedelta(seconds=1)] * 2
                + [case.start + pd.Timedelta(seconds=3)],
                "cmdb_id": ["docker_001"] * 3,
                "name": ["cpu"] * 3,
                "value": [2.0, 4.0, 9.0],
            }
        )
    ]
    tensor, mask = _metric_tensor(rows, case, ["docker_001"], ["cpu"])

    assert tensor.shape == (600, 1, 1)
    assert tensor[:4, 0, 0].tolist() == [0.0, 3.0, 3.0, 9.0]
    assert mask.tolist() == [[True]]


def test_aiops_edges_include_parent_calls_and_jdbc() -> None:
    case = _case()
    inject_ms = int(case.inject_time.timestamp() * 1000)
    frame = pd.DataFrame(
        [
            {
                "traceID": "trace-1", "spanID": "parent", "serviceName": "docker_001",
                "operationName": "RemoteProcess", "startTimeMillis": inject_ms - 100_000,
                "datetime": case.inject_time - pd.Timedelta(seconds=100), "duration": 10.0,
                "statusCode": 0.0, "parentSpanID": pd.NA, "callType": "RemoteProcess",
                "source_node": "docker_001", "callee_node": "docker_001",
            },
            {
                "traceID": "trace-1", "spanID": "child", "serviceName": "docker_002",
                "operationName": "CSF", "startTimeMillis": inject_ms - 99_000,
                "datetime": case.inject_time - pd.Timedelta(seconds=99), "duration": 5.0,
                "statusCode": 0.0, "parentSpanID": "parent", "callType": "CSF",
                "source_node": "docker_002", "callee_node": "docker_002",
            },
            {
                "traceID": "trace-1", "spanID": "jdbc", "serviceName": "db_003",
                "operationName": "JDBC", "startTimeMillis": inject_ms + 10_000,
                "datetime": case.inject_time + pd.Timedelta(seconds=10), "duration": 7.0,
                "statusCode": 0.0, "parentSpanID": "child", "callType": "JDBC",
                "source_node": "docker_002", "callee_node": "db_003",
            },
        ]
    )

    edges = build_aiops_edge_table(
        frame, case, {"docker_001", "docker_002", "db_003"}
    )
    actual = {
        (row.caller, row.callee, row.kind, row.lat, row.t)
        for row in edges.itertuples(index=False)
    }
    assert ("docker_001", "docker_002", "call", 10.0, -100.0) in actual
    assert ("docker_002", "db_003", "db", 7.0, 10.0) in actual


def test_cached_edge_summary_and_aiops_topology(tmp_path: Path) -> None:
    edge_path = tmp_path / "trace_edges.parquet"
    pd.DataFrame(
        [
            {"t": -2.0, "caller": "a", "callee": "b", "kind": "call", "lat": 2.0},
            {"t": -1.0, "caller": "a", "callee": "b", "kind": "call", "lat": 4.0},
            {"t": 1.0, "caller": "a", "callee": "b", "kind": "call", "lat": 8.0},
        ]
    ).to_parquet(edge_path, index=False)
    summary = build_window_edge_summaries_from_parquet(
        edge_path, [0], 3, {"a", "b"}
    )[0].iloc[0]
    assert summary["pre_latency_mean"] == 3.0
    assert summary["post_latency_mean"] == 8.0

    topology_path = tmp_path / "topology_edges.csv"
    topology_path.write_text("caller,callee,kind\na,b,call\n")
    adjacency, edges = build_microservice_graph(
        "AIOPS-2020", ["a", "b"], topology_path=topology_path
    )
    assert adjacency.tolist() == [[0, 1], [0, 0]]
    assert edges == [("a", "b")]


def test_cached_and_raw_edge_summaries_match(tmp_path: Path) -> None:
    trace_path = tmp_path / "traces.csv"
    pd.DataFrame(
        [
            {
                "traceID": "one", "spanID": "p1", "serviceName": "a",
                "operationName": "GET", "startTimeMillis": 998_000,
                "duration": 2.0, "statusCode": 0.0, "parentSpanID": None,
            },
            {
                "traceID": "one", "spanID": "c1", "serviceName": "b",
                "operationName": "work", "startTimeMillis": 998_100,
                "duration": 1.0, "statusCode": 0.0, "parentSpanID": "p1",
            },
            {
                "traceID": "two", "spanID": "p2", "serviceName": "a",
                "operationName": "GET", "startTimeMillis": 1_001_000,
                "duration": 8.0, "statusCode": 0.0, "parentSpanID": None,
            },
            {
                "traceID": "two", "spanID": "c2", "serviceName": "b",
                "operationName": "work", "startTimeMillis": 1_001_100,
                "duration": 1.0, "statusCode": 0.0, "parentSpanID": "p2",
            },
        ]
    ).to_csv(trace_path, index=False)
    cached_path = tmp_path / "trace_edges.parquet"
    pd.DataFrame(
        [
            {"t": -2.0, "caller": "a", "callee": "b", "kind": "call", "lat": 2.0},
            {"t": 1.0, "caller": "a", "callee": "b", "kind": "call", "lat": 8.0},
        ]
    ).to_parquet(cached_path, index=False)

    raw = build_window_edge_summaries(trace_path, 1_000, [0], 3, {"a", "b"})[0]
    cached = build_window_edge_summaries_from_parquet(
        cached_path, [0], 3, {"a", "b"}
    )[0]
    pd.testing.assert_frame_equal(raw, cached)


def test_selected_fault_preprocesses_to_splitrca_contract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    release = source / "AIOps挑战赛数据" / "data_release_v3.5"
    release.mkdir(parents=True)
    local_times = [pd.Timestamp("2020-05-22 00:48:00")] * 70
    mapping = pd.DataFrame(
        {
            "index": list(range(100, 170)),
            "name": ["docker_001"] * 70,
            "fault_desrcibtion": ["CPU fault"] * 70,
            "start_time": [value.strftime("%Y/%m/%d %H:%M") for value in local_times],
            "duration": ["5min"] * 70,
        }
    )
    mapping.to_csv(source / "故障整理（预赛）.csv", index=False)
    official = pd.DataFrame(
        {
            "fault_id": list(range(100, 170)),
            "start_time": local_times,
            "duration": ["5min"] * 70,
        }
    )
    official.to_excel(release / "0故障说明.xlsx", sheet_name="初赛故障时间01", index=False)
    nodes = (
        [f"os_{idx:03d}" for idx in range(1, 23)]
        + [f"db_{idx:03d}" for idx in range(1, 14)]
        + [f"redis_{idx:03d}" for idx in range(1, 13)]
        + [f"docker_{idx:03d}" for idx in range(1, 9)]
    )
    pd.DataFrame({"name": nodes}).to_excel(
        release / "1应用部署架构清单.xlsx", index=False
    )
    definitions = {
        "2操作系统指标.xlsx": "os_metric",
        "2数据库指标.xlsx": "db_metric",
        "2中间件指标.xlsx": "redis_metric",
        "2DCOS指标.xlsx": "container_cpu_used",
    }
    for filename, metric in definitions.items():
        sheet_name = "DCOS-docker" if filename == "2DCOS指标.xlsx" else "Sheet1"
        pd.DataFrame({"指标名称": [metric]}).to_excel(
            release / filename, sheet_name=sheet_name, index=False
        )

    case = _case()
    start_ms = int(case.start.timestamp() * 1000)
    metric_header = "itemid,name,bomc_id,timestamp,value,cmdb_id\n"
    docker_metric = metric_header + "1,container_cpu_used,x," + str(start_ms) + ",2.0,docker_001\n"
    trace_headers = {
        "trace_csf.csv": "callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id,serviceName\n",
        "trace_osb.csv": "callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id,serviceName\n",
        "trace_remote_process.csv": "callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id,serviceName\n",
        "trace_fly_remote.csv": "callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id,serviceName\n",
        "trace_jdbc.csv": "callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id,dsName\n",
        "trace_local.csv": "callType,startTime,elapsedTime,success,traceId,id,pid,cmdb_id,serviceName,dsName\n",
    }
    remote_rows = []
    csf_rows = []
    jdbc_rows = []
    for second in range(600):
        timestamp = start_ms + second * 1000
        remote_rows.append(
            f"RemoteProcess,{timestamp},10,True,t{second},p{second},None,docker_001,csf_001\n"
        )
        csf_rows.append(
            f"CSF,{timestamp},5,True,t{second},c{second},p{second},docker_002,csf_001\n"
        )
        jdbc_rows.append(
            f"JDBC,{timestamp},2,True,t{second},j{second},c{second},docker_002,db_003\n"
        )
    archive_path = source / "AIOps挑战赛数据" / "2020_05_22.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        day = "2020_05_22"
        for filename in ("os_linux.csv", "db_oracle_11g.csv", "mw_redis.csv"):
            archive.writestr(f"{day}/平台指标/{filename}", metric_header)
        archive.writestr(f"{day}/平台指标/dcos_docker.csv", docker_metric)
        for filename, header in trace_headers.items():
            body = ""
            if filename == "trace_remote_process.csv":
                body = "".join(remote_rows)
            elif filename == "trace_csf.csv":
                body = "".join(csf_rows)
            elif filename == "trace_jdbc.csv":
                body = "".join(jdbc_rows)
            archive.writestr(f"{day}/调用链指标/{filename}", header + body)

    output = preprocess_aiops2020(
        source, tmp_path / "processed", "1s", [101], overwrite=False
    )
    sequence_path = output / "cpu-fault" / "101" / "sequence.h5"
    with h5py.File(sequence_path) as sequence:
        assert sequence["x"].shape[:2] == (600, 55)
        assert sequence["node_feature_mask"].shape == sequence["x"].shape[1:]
        assert np.bincount(sequence["label"][:]).tolist() == [300, 300]
        assert np.isfinite(sequence["x"][:]).all()
        assert len(json.loads(sequence.attrs["feature_names"])) == sequence["x"].shape[2]
        feature_names = json.loads(sequence.attrs["feature_names"])
        cp_idx = feature_names.index("trace-cp-contribution")
        assert sequence["x"][:, :, cp_idx].sum() > 0
    assert (output / "cpu-fault" / "101" / "trace_edges.parquet").is_file()
    assert (output / "topology_edges.csv").is_file()
    with pytest.raises(FileExistsError, match="--overwrite"):
        preprocess_aiops2020(source, tmp_path / "processed", "1s", [101], False)


def test_aiops_preprocessor_rejects_invalid_source_and_frequency(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        preprocess_aiops2020(tmp_path / "missing", tmp_path / "out", "1s", [101], False)

    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="requires --input_freq 1s"):
        preprocess_aiops2020(source, tmp_path / "out", "1min", [101], False)


def test_aiops_fault_type_split_is_28_20_22() -> None:
    class DummyDataset:
        fault_ids = (
            ["cpu-fault"] * 15
            + ["db-close"] * 4
            + ["db-connection-limit"] * 6
            + ["network-delay"] * 28
            + ["network-loss"] * 17
        )

        def __len__(self):
            return len(self.fault_ids)

        def __getitem__(self, index):
            return index

    train, validation, test = sample_split(
        DummyDataset(), seed=123, train_ratio=0.4, test_gets_remainder=True
    )
    assert (len(train), len(validation), len(test)) == (28, 20, 22)
    repeated = sample_split(
        DummyDataset(), seed=123, train_ratio=0.4, test_gets_remainder=True
    )
    assert [split.indices for split in repeated] == [
        train.indices,
        validation.indices,
        test.indices,
    ]
