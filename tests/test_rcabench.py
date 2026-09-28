import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from preprocess import rcabench as rb

NORMAL_START = 1_700_000_000
NS = "ts3"
CALLER, CALLEE = "ts-ui-dashboard", "ts-basic-service"


def _ts(seconds):
    return pd.to_datetime(NORMAL_START + np.asarray(seconds, dtype=float), unit="s", utc=True)


def _metric_rows(times, metric, service, value, ns=NS, pod=None, **attrs):
    n = len(times)
    frame = pd.DataFrame(
        {
            "time": _ts(times),
            "metric": metric,
            "value": value if np.ndim(value) else np.full(n, float(value)),
            "service_name": service,
            "attr.k8s.namespace.name": ns,
            "attr.k8s.pod.name": pod if pod is not None else f"{service}-abc12-xyz34",
            "attr.k8s.container.name": attrs.get("container"),
            "attr.k8s.replicaset.name": attrs.get("replicaset"),
        }
    )
    return frame


def _write_case(root: Path, name="ts3-ts-basic-service-stress-abc123", fault_type=27,
                gt=(CALLEE,), abnormal_seconds=240, extra_gauge=None):
    case = root / rb.SOURCE_DIRNAME / name
    case.mkdir(parents=True)
    (case / ".finished").touch()
    inject = NORMAL_START + rb.NORMAL_SECONDS
    (case / "env.json").write_text(json.dumps({
        "NAMESPACE": NS,
        "NORMAL_START": str(NORMAL_START),
        "NORMAL_END": str(inject),
        "ABNORMAL_START": str(inject),
        "ABNORMAL_END": str(inject + abnormal_seconds),
    }))
    (case / "injection.json").write_text(json.dumps({
        "fault_type": fault_type,
        "ground_truth": {"service": list(gt)},
        "start_time": "2025-07-19T14:16:49Z",
    }))
    t = np.arange(0, rb.NORMAL_SECONDS + abnormal_seconds, 5.0)
    for part, sel in (("normal", t < rb.NORMAL_SECONDS), ("abnormal", t >= rb.NORMAL_SECONDS)):
        ts = t[sel]
        cpu = np.where(ts >= rb.NORMAL_SECONDS, 0.9, 0.1)
        gauges = [
            _metric_rows(ts, "container.cpu.usage", CALLEE, cpu),
            _metric_rows(ts, "container.cpu.usage", CALLER, 0.2),
            # Same metric of another deployment on the cluster: must be ignored.
            _metric_rows(ts, "container.cpu.usage", CALLEE, 50.0, ns="ts9"),
            _metric_rows(ts, "k8s.container.cpu_limit", CALLEE, 2.0),
            # Pod-state metric with an empty service_name.
            _metric_rows(ts, "k8s.container.ready", "", 1.0, pod=f"{CALLEE}-5f4cf487c7-ngv9z"),
            # Cumulative gauge refreshed every 15 s (exported every 5 s): +30 per 15 s.
            _metric_rows(ts, "container.memory.page_faults", CALLEE, np.floor(ts / 15) * 30.0),
        ]
        if extra_gauge is not None:
            gauges.append(_metric_rows(ts, extra_gauge, CALLEE, 1.0))
        pd.concat(gauges).to_parquet(case / f"{part}_metrics.parquet")
        # Java-agent metrics share one 60 s export tick per pod (30 s, 90 s, ...).
        ticks = ts[(ts % 60) == 30]
        pd.concat([
            _metric_rows(ts, "k8s.pod.network.io", CALLEE, ts * 0.5),
            _metric_rows(ticks, "jvm.thread.count", CALLEE, 40.0),
            _metric_rows(ticks, "processedSpans", CALLEE, 1.0),
        ]).to_parquet(case / f"{part}_metrics_sum.parquet")
        # No requests in the minute before the 150 s tick: no export there.
        hist_ticks = ticks[ticks != 150]
        pd.DataFrame({
            "time": _ts(hist_ticks), "metric": "http.server.request.duration", "count": 120.0,
            "sum": 6.0, "service_name": CALLEE, "attr.k8s.namespace.name": NS,
            "attr.k8s.pod.name": f"{CALLEE}-abc12-xyz34",
        }).to_parquet(case / f"{part}_metrics_histogram.parquet")
        spans = []
        for i, sec in enumerate(ts):
            parent, child = f"p{part}{i}", f"c{part}{i}"
            spans.append((sec, f"t{part}{i}", parent, "", CALLER, 30e6))
            spans.append((sec, f"t{part}{i}", child, parent, CALLEE, 20e6))
        tr = pd.DataFrame(spans, columns=["sec", "trace_id", "span_id", "parent_span_id",
                                          "service_name", "duration"])
        tr["time"] = _ts(tr.pop("sec"))
        tr["duration"] = tr["duration"].astype("uint64")
        tr["attr.status_code"] = "Unset"
        tr.to_parquet(case / f"{part}_traces.parquet")
        pd.DataFrame({
            "time": _ts(ts), "level": np.where(ts >= rb.NORMAL_SECONDS, "ERROR", "INFO"),
            "service_name": CALLEE,
        }).to_parquet(case / f"{part}_logs.parquet")
    return case


def test_build_case_contract(tmp_path):
    case = rb.load_case(_write_case(tmp_path))
    assert case.fault_type == "jvm-cpu-stress" and case.root_cause == CALLEE
    x, mask, edges = rb.build_case(case)
    assert x.shape == (rb.SEQUENCE_STEPS, len(rb.NODES), len(rb.FEATURE_NAMES))
    j = rb.NODES.index(CALLEE)
    f = rb.FEATURE_NAMES.index
    # Namespace filter: the ts9 value 50.0 never leaks into ts3.
    cpu = x[:, j, f("container.cpu.usage")]
    assert np.allclose(cpu[: rb.NORMAL_STEPS], 0.1) and np.allclose(cpu[rb.NORMAL_STEPS:], 0.9)
    # Counter -> per-second rate (value grows 0.5 per second).
    assert np.allclose(x[:, j, f("k8s.pod.network.io.rate")], 0.5)
    # Cumulative gauge refreshed every 15 s -> steady 2/s, not 0, 0, 6.
    assert np.allclose(x[:, j, f("container.memory.page_faults.rate")], 2.0)
    # Delta histogram: 120 requests per 60 s tick -> 2 req/s, mean 0.05 s. The
    # tick without an export (150 s = bin 30) recorded no requests: rate 0 until
    # the next tick (bin 42), the mean keeps its last value.
    rate = x[:, j, f("http.server.request.duration.rate")]
    silent = (np.arange(rb.SEQUENCE_STEPS) >= 30) & (np.arange(rb.SEQUENCE_STEPS) < 42)
    assert np.allclose(rate[silent], 0.0) and np.allclose(rate[~silent], 2.0)
    assert np.allclose(x[:, j, f("http.server.request.duration.mean")], 0.05)
    # Owner recovered from the pod name for an empty service_name.
    assert mask[j, f("k8s.container.ready")] and np.allclose(x[:, j, f("k8s.container.ready")], 1.0)
    # Error logs only during the fault.
    err = x[:, j, f("log_volume_error")]
    assert err[: rb.NORMAL_STEPS].sum() == 0 and err[rb.NORMAL_STEPS:].sum() > 0
    # Nodes without data are masked out.
    assert not mask[rb.NODES.index("mysql")].any()
    # One edge per call, caller -> callee, latency of the client span in ms.
    assert set(zip(edges.caller, edges.callee)) == {(CALLER, CALLEE)}
    assert np.allclose(edges.lat, 30.0)
    assert edges.t.min() < 0 <= edges.t.max()


def test_undeclared_metric_is_rejected(tmp_path):
    case = rb.load_case(_write_case(tmp_path, extra_gauge="brand.new.metric"))
    with pytest.raises(ValueError, match="undeclared gauge metrics"):
        rb.build_case(case)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"fault_type": 99}, "unknown fault_type"),
        ({"gt": ("not-a-node",)}, "ground truth outside node set"),
        ({"abnormal_seconds": 200}, "abnormal window"),
    ],
)
def test_load_case_validation(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        rb.load_case(_write_case(tmp_path, **kwargs))


def test_owner_resolution():
    frame = pd.DataFrame({
        "service_name": ["", "", "", "ts-order-service", ""],
        "attr.k8s.container.name": [None, "ts-food-service", None, None, None],
        "attr.k8s.pod.name": ["ts-order-service-66c6db4f9d-gqxqm", None, "mysql-0", None, None],
        "attr.k8s.replicaset.name": [None, None, None, None, "ts-route-service-5cdfd57bd7"],
    })
    assert rb._resolve_service(frame).tolist() == [
        "ts-order-service", "ts-food-service", "mysql", "ts-order-service", "ts-route-service"
    ]


def test_assign_splits_chronological_per_fault_type():
    def case(i, ft):
        return rb.RCABenchCase(f"c{ft}{i}", Path("."), NS, 0, ft, (CALLEE,), 0, 0)
    cases = [case(i, "a") for i in range(10)] + [case(i, "b") for i in range(2)]
    starts = {c.case_id: f"2025-01-{int(c.case_id[2:]) + 1:02d}" for c in cases}
    splits = rb.assign_splits(cases, starts)
    assert [splits[f"ca{i}"] for i in range(10)] == ["train"] * 4 + ["validation"] * 3 + ["test"] * 3
    assert splits["cb0"] == splits["cb1"] == "train"


def test_parent_cycle_raises_instead_of_growing_forever():
    from preprocess.traces import _longest_paths

    with pytest.raises(ValueError, match="cycle"):
        _longest_paths({"a": 1.0, "b": 1.0}, {"a": "b", "b": "a"})


def test_self_parent_span_is_dropped(tmp_path):
    path = _write_case(tmp_path)
    tr = pd.read_parquet(path / "normal_traces.parquet")
    tr.loc[0, "parent_span_id"] = tr.loc[0, "span_id"]
    tr.to_parquet(path / "normal_traces.parquet")
    with pytest.warns(RuntimeWarning, match="self-parent"):
        x, mask, edges = rb.build_case(rb.load_case(path))
    assert x.shape[0] == rb.SEQUENCE_STEPS


def _frame(times, values, metric="k8s.pod.network.io", pod="p0"):
    times = np.asarray(times, dtype=float)
    return pd.DataFrame({
        "service_name": CALLEE, "metric": metric, "attr.k8s.pod.name": pod,
        "rel": times, "bin": np.floor(times / rb.STEP_SECONDS).astype(int),
        "value": np.asarray(values, dtype=float),
    })


def test_counter_rate_between_value_changes_and_idle():
    t = np.arange(0, 120, 5.0)
    # Refreshed every 15 s at 3/s until 60 s, then unchanged (idle).
    v = np.minimum(np.floor(t / 15) * 45.0, 180.0)
    rate = rb._counter_series(_frame(t, v))[(CALLEE, "k8s.pod.network.io.rate")]
    assert np.isnan(rate[:3]).all()  # before the first change: unknown
    assert np.allclose(rate[3:13], 3.0)  # changes at 15..60 s, held to the next one
    # Last change at 60 s (bin 12): held COUNTER_IDLE_STEPS more, then idle.
    assert np.allclose(rate[12 + rb.COUNTER_IDLE_STEPS + 1 : 24], 0.0)


def test_counter_reset_gives_no_rate_and_pods_are_summed():
    t = np.arange(0, 60, 5.0)
    a = _frame(t, t * 1.0, pod="a")
    b = _frame(t, np.where(t < 30, t * 2.0, (t - 30) * 2.0), pod="b")  # reset at 30 s
    rate = rb._counter_series(pd.concat([a, b]))[(CALLEE, "k8s.pod.network.io.rate")]
    assert np.allclose(rate[1:6], 3.0)
    assert np.allclose(rate[6], 1.0)  # pod b's reset step contributes no rate


def test_tick_intervals():
    ticks = np.array([30.0, 90.0, 150.0, 300.0, 360.0])
    got = rb._tick_intervals(ticks, "c", "k")
    # 300 s follows a gap (restart): the span its export covers is unknown.
    assert np.allclose(got[[0, 1, 2, 4]], [60.0, 60.0, 60.0, 60.0]) and np.isnan(got[3])
    # A pod whose first tick is late in the window started inside it.
    assert np.isnan(rb._tick_intervals(np.array([100.0, 160.0]), "c", "k")[0])
    with pytest.raises(ValueError, match="agent ticks"):
        rb._tick_intervals(np.array([0.0, 5.0, 10.0]), "c", "k")


def test_leading_fill_is_bounded():
    early = np.full(rb.SEQUENCE_STEPS, np.nan)
    early[rb.LEADING_FILL_MAX_STEPS:] = 4.0
    late = np.full(rb.SEQUENCE_STEPS, np.nan)
    late[rb.LEADING_FILL_MAX_STEPS + 1:] = 4.0
    feats = ["a", "b"]
    x, mask = rb._fill_axis({(CALLEE, "a"): early, (CALLEE, "b"): late}, feats)
    j = rb.NODES.index(CALLEE)
    assert mask[j, 0] and np.allclose(x[:, j, 0], 4.0)
    assert not mask[j, 1] and np.allclose(x[:, j, 1], 0.0)
