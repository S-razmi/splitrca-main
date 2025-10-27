import pandas as pd
import re
from torch_geometric.data import Batch
from copy import deepcopy


def extract_service_name(feature_name: str):
    """
    Extracts the service (node) name from RCAEval metric columns.
    Returns None if the metric is not associated with a microservice container.
    """
    feature_name_lower = feature_name.lower()
    service_name = feature_name_lower.split("_")[0]
    return service_name


def unify_container_features(fused: pd.DataFrame, trace_csv: str, fill_value=0.0):
    """
    1. Removes non-container features (node, network, etc.)
    2. Normalizes feature names per service
    3. Ensures each container (service) has the same number of features
    """
    # Step 1 — Extract service names from trace data
    traces = pd.read_csv(trace_csv, usecols=["serviceName"])
    valid_services = set(traces["serviceName"].dropna().unique())

    svc_colmap = {}
    for col in fused.columns:
        if "_" not in col:
            continue

        prefix = col.split("_", 1)[0]

        # Step 2 — Keep only valid service-prefixed metrics
        if prefix not in valid_services:
            continue  # skip node/network/global features

        canonical = col.replace(prefix + "_", "", 1).lstrip("_")
        svc_colmap.setdefault(prefix, {})[canonical] = col

    # Step 3 — Get full union of canonical features
    all_features = sorted({f for m in svc_colmap.values() for f in m.keys()})

    # Step 4 — Reindex each service dataframe
    per_service = {}
    for svc in valid_services:
        mapping = svc_colmap.get(svc, {})
        if mapping:
            df_svc = fused.loc[:, list(mapping.values())].rename(
                columns={v: k for k, v in mapping.items()}
            )
        else:
            df_svc = pd.DataFrame(index=fused.index)  # empty → fill with zeros

        df_svc = df_svc.reindex(columns=all_features, fill_value=fill_value)
        per_service[svc] = df_svc

    return per_service, all_features


def collate_sequence(batch):
    seq_len = len(batch[0])
    batched_seq = []
    for t in range(seq_len):
        graphs_t = [deepcopy(sample[t]) for sample in batch]
        for g in graphs_t:
            g.y = g.y.view(-1)  # normalize shape
        batched_seq.append(Batch.from_data_list(graphs_t))
    return batched_seq
