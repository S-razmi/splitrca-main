"""Caller-side link table (method spec 11.0): one row per outgoing call, built from the caller's own spans.

Method: the destination service of every outgoing call is assumed to be recorded on the caller side, as standard
tracing conventions require, so each agent builds its call links from its own telemetry and no telemetry is exchanged
between agents. For datasets where that field is absent, the destination is recovered from the joined traces.

Columns: t (s from injection, the caller's span start), caller, callee (None when unnamed), kind (call / db / unnamed),
group (span name of an unnamed call), lat (the caller's own span duration), err (the caller's own span: 1 error, 0 ok,
NaN unknown), named.

Destination per dataset (from the M0 destination-field check):
  destination  recorded in the caller's own span: RE2-OB gRPC service in the operation name, MicroCERL call_instance
  joined       no destination field (RE2-TT, RCABENCH): recovered from the joined traces, i.e. the service of the one
               child span in another service. An outgoing call is a span with such a child (any span kind, so gateways
               that write server spans only are included), or a client span. A client span without any child span has
               no recoverable destination and stays unnamed (RCABENCH only: RE2 has no span kind). A span with children
               in several other services is dropped, as in the joined table.
Database calls are named by the naming rule in every dataset (RE2: DB_OP_RE and datastore_of; RCABENCH: SQL client
spans call 'mysql').
"""

import re

import numpy as np
import pandas as pd

from preprocess import microcerl, rcabench
from preprocess.trace_edges import DB_OP_RE, _load_spans, datastore_of

NAMING = {"RE2-OB": "destination", "RE2-TT": "joined", "RCABENCH": "joined", "MICROCERL-BOOKINFO": "destination",
          "MICROCERL-HIPSTER": "destination", "MICROCERL-SOCKSHOP": "destination"}
COLUMNS = ["t", "caller", "callee", "kind", "group", "lat", "err", "named"]
GRPC_RE = re.compile(r"^/?(?:grpc\.)?(?:[A-Za-z0-9_]+\.)+([A-Za-z0-9_]+)/[A-Za-z0-9_]+$")  # hipstershop.CartService/GetCart
URL_RE = re.compile(r"https?://([^/:\s]+)")  # HTTP GET http://ts-ui-dashboard:8080/...


def dest_from_name(name, services, unmatched=None):
    """Callee service named by an operation / span name (case ignored), or None. Names that look like a destination
    but match no service are counted in `unmatched` (a Counter) when given."""
    if not isinstance(name, str):
        return None
    m = GRPC_RE.match(name) or URL_RE.search(name)
    if m is None:
        return None
    found = {s.lower(): s for s in services}.get(m.group(1).lower())
    if found is None and unmatched is not None:
        unmatched[m.group(1)] += 1
    return found


def single_other_child(df, span, parent, service):
    """({span id: the one service its children in other services belong to}, span ids with more than one child span in
    another service, span ids with any child span)."""
    svc = df.drop_duplicates(span).set_index(span)[service]  # a few exports repeat a span
    child = df[df[parent].isin(svc.index)]
    has_child = set(child[parent])
    child = child[child[service] != child[parent].map(svc)]
    n = child.groupby(parent)[service].transform("size")
    return child[n == 1].set_index(parent)[service], set(child.loc[n > 1, parent]), has_child


def finish(rows, known):
    out = pd.DataFrame(rows)[COLUMNS]
    out = out[out["caller"].isin(known) & (~out["named"] | out["callee"].isin(known))]
    out = out[out["caller"] != out["callee"]]
    return out.sort_values(["t", "caller"], ignore_index=True)


def re2_local(trace_csv, inject_time, known, naming):
    df = _load_spans(trace_csv)
    err = (df["statusCode"] > 0).astype(float).where(df["statusCode"].notna())
    t = df["startTimeMillis"] // 1000 - inject_time
    db = df["operationName"].str.match(DB_OP_RE, na=False)
    store = df["serviceName"].map(lambda s: datastore_of(s, known))
    if naming == "destination":
        services = set(df["serviceName"]) | set(known)
        callee = df["operationName"].map(lambda n: dest_from_name(n, services)).where(lambda c: c != df["serviceName"])
    else:
        single, multi, _ = single_other_child(df, "spanID", "parentSpanID", "serviceName")
        callee = df["spanID"].map(single).where(~df["spanID"].isin(multi))
    callee = callee.where(~db, store)
    keep = callee.notna()
    return finish({"t": t[keep], "caller": df["serviceName"][keep], "callee": callee[keep],
                   "kind": np.where(db[keep], "db", "call"), "group": None, "lat": df["duration"][keep],
                   "err": err[keep], "named": True}, known)


def rcabench_local(case, known):
    """Outgoing calls: spans with one child in another service (destination recovered from the joined traces), SQL
    client spans (to 'mysql'), and client spans without any child span (unnamed)."""
    frame, _ = rcabench._trace_frame(case)
    single, multi, has_child = single_other_child(frame, "spanID", "parentSpanID", "serviceName")
    client = frame["attr.span_kind"] == "Client"
    sql = client & frame["span_name"].str.match(rcabench.SQL_SPAN_RE, case=False, na=False) \
        & (frame["serviceName"] != rcabench.DATASTORE_NODE)
    callee = frame["spanID"].map(single).where(~sql, rcabench.DATASTORE_NODE)
    unnamed = client & ~sql & ~frame["spanID"].isin(has_child)
    keep = (callee.notna() | unnamed) & ~frame["spanID"].isin(multi)
    f, callee, unnamed = frame[keep], callee[keep], unnamed[keep]
    return finish({"t": f["time"].astype("int64") / 1e9 - case.inject_time, "caller": f["serviceName"],
                   "callee": callee.where(~unnamed, None), "kind": np.where(sql[keep], "db", np.where(unnamed, "unnamed", "call")),
                   "group": f["span_name"].where(unnamed, None), "lat": f["duration"], "err": f["err"], "named": ~unnamed},
                  known)


def microcerl_local(case, nodes, start, steps):
    """The caller-side call records name their destination, so the local table is the joined table."""
    _, edges = microcerl.load_spans(case, nodes)
    e = microcerl.clip_edges(edges, case.case_id, start, steps)
    return finish(e.assign(group=None, named=True), set(nodes))
