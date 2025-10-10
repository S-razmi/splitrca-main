import torch
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from preprocess.metrics import prep_metrics
from preprocess.traces import prep_trace, extract_trace_edges
from preprocess.logs import prep_logs
from utils.data_loader import load_trace, load_logs, load_metrics
from utils.misc import extract_service_name


def extract_graph_samples(
    data_root: Path,
    save_root: Path,
    delta_minutes: int = 1,
    experiment_phase: str = "RE3",
):
    """
    Extract per-minute graph samples for RCAEval datasets and
    aggregate all normal/abnormal samples into a single pickle file per run.

    Args:
        data_root (Path): path to base RCAEval data directory (e.g., ./data)
        experiment_phase (str): experiment group ("RE2" or "RE3")
        save_root (Path): output directory to save pickles
        delta_minutes (int): safety margin before inject_time to still count as normal
    """

    # --------------------------- Validation ---------------------------
    exp = experiment_phase.upper()
    if exp == "RE1":
        print("❌ RE1 is metrics-only; skipping.")
        return
    if exp not in {"RE2", "RE3"}:
        raise ValueError("experiment_phase must be one of {'RE2', 'RE3'}")

    # --------------------------- Find experiments ---------------------------
    exp_folders = [
        p for p in data_root.iterdir() if p.is_dir() and p.name.startswith(exp)
    ]
    if not exp_folders:
        print(f"⚠️ No folders found for {exp} in {data_root}")
        return

    for exp_folder in exp_folders:
        print(f"\n=== Processing {exp_folder.name} ===")
        save_dir = save_root / exp / exp_folder.name
        save_dir.mkdir(parents=True, exist_ok=True)

        fault_folders = [p for p in exp_folder.iterdir() if p.is_dir()]
        for fault_folder in tqdm(fault_folders, desc=f"{exp_folder.name} faults"):
            fault_label = fault_folder.name

            for run_folder in sorted(fault_folder.iterdir()):
                if not run_folder.is_dir():
                    continue

                inject_path = run_folder / "inject_time.txt"
                if not inject_path.exists():
                    print(f"⚠️ Skipping {run_folder}, no inject_time.txt")
                    continue

                try:
                    inject_time = float(open(inject_path).read().strip())
                except Exception as e:
                    print(f"⚠️ Invalid inject_time.txt in {run_folder}: {e}")
                    continue

                # ------------------- Load telemetry -------------------
                try:
                    metrics_df = load_metrics(run_folder)
                    metrics_df["datetime"] = pd.to_datetime(
                        metrics_df["time"], unit="s", utc=True
                    )
                except Exception:
                    print(f"⚠️ Missing metrics in {run_folder}")
                    continue

                try:
                    logs_df = load_logs(run_folder)
                    logs_df["datetime"] = pd.to_datetime(
                        logs_df["timestamp"], unit="ns", utc=True
                    )
                except Exception:
                    logs_df = pd.DataFrame(columns=["datetime"])

                try:
                    trace_df = load_trace(run_folder)
                    trace_df["datetime"] = pd.to_datetime(
                        trace_df["startTimeMillis"], unit="ms", utc=True
                    )
                except Exception:
                    trace_df = pd.DataFrame(columns=["datetime"])

                # ------------------- Preprocess each modality -------------------
                minute_metrics = (
                    prep_metrics(metrics_df) if not metrics_df.empty else pd.DataFrame()
                )
                minute_logs = (
                    prep_logs(logs_df) if not logs_df.empty else pd.DataFrame()
                )
                minute_trace = (
                    prep_trace(trace_df) if not trace_df.empty else pd.DataFrame()
                )

                # Extract graph structure (edges)
                edges_by_minute = {}
                if not trace_df.empty:
                    _, edges_by_minute = extract_trace_edges(trace_df)

                # Fuse all modalities
                dfs = [
                    df
                    for df in [minute_metrics, minute_logs, minute_trace]
                    if not df.empty
                ]
                if not dfs:
                    print(f"⚠️ No usable data in {run_folder}")
                    continue

                # ------------------- Fuse metrics, logs, traces -------------------
                fused = dfs[0]
                for df in dfs[1:]:
                    fused = fused.join(df, how="outer")
                fused = fused.fillna(0.0)

                # traces = pd.read_csv(trace_df, usecols=["serviceName"])
                valid_containers = set(logs_df["container_name"].dropna().unique())

                svc_colmap = {}
                for col in fused.columns:
                    if "_" not in col:
                        continue

                    prefix = col.split("_", 1)[0]

                    # Step 2 — Keep only valid service-prefixed metrics
                    if prefix not in valid_containers:
                        continue  # skip node/network/global features

                    canonical = col.replace(prefix + "_", "", 1).lstrip("_")
                    svc_colmap.setdefault(prefix, {})[canonical] = col

                # Step 3 — Get full union of canonical features
                all_features = sorted(
                    {f for m in svc_colmap.values() for f in m.keys()}
                )

                # Step 4 — Reindex each service dataframe
                per_service = {}
                for svc in valid_containers:
                    mapping = svc_colmap.get(svc, {})
                    if mapping:
                        df_svc = fused.loc[:, list(mapping.values())].rename(
                            columns={v: k for k, v in mapping.items()}
                        )
                    else:
                        df_svc = pd.DataFrame(
                            index=fused.index
                        )  # empty → fill with zeros

                    df_svc = df_svc.reindex(columns=all_features, fill_value=0)
                    per_service[svc] = df_svc
                # ------------------- ART-style normalization -------------------
                # Compute normalization stats from normal (pre-injection) window only
                normal_mask = fused.index < pd.to_datetime(
                    inject_time, unit="s", utc=True
                )

                if normal_mask.any():
                    mu = fused.loc[normal_mask].mean()
                    sigma = (
                        fused.loc[normal_mask].std(ddof=0).replace(0, 1e-8)
                    )  # avoid div by zero
                else:
                    # fallback: use global mean/std if no normal region found
                    mu = fused.mean()
                    sigma = fused.std(ddof=0).replace(0, 1e-8)

                # Apply z-score normalization to full data
                fused = (fused - mu) / sigma
                fused = fused.fillna(0.0)

                # ------------------- Build graph samples -------------------
                normal_samples, abnormal_samples = [], []

                # Precompute trace-derived services up to each minute
                trace_df = trace_df.copy()
                trace_df["minute"] = trace_df["datetime"].dt.floor("min")

                # Precompute cumulative service sets up to each minute
                unique_minutes = sorted(trace_df["minute"].unique())
                services_seen = set()
                services_by_minute = {}

                for m in unique_minutes:
                    current_services = set(
                        trace_df.loc[trace_df["minute"] <= m, "serviceName"].unique()
                    )
                    services_seen |= current_services
                    services_by_minute[m] = sorted(list(services_seen))

                for minute, row in fused.iterrows():
                    ts_unix = minute.timestamp()
                    label = 0 if ts_unix < inject_time - 60 * delta_minutes else 1
                    edges = edges_by_minute.get(minute, [])

                    # Use trace-derived active nodes up to this minute
                    active_services = services_by_minute.get(minute, [])
                    if not active_services:
                        continue  # skip if no trace data yet

                    # Keep only features whose service name prefix matches active services
                    # (Metric columns may look like ts-order-service_container-... etc.)
                    matched_cols = [
                        c for c in row.index if any(svc in c for svc in active_services)
                    ]

                    if not matched_cols:
                        continue  # no matching metrics

                    feature_row = row[matched_cols]
                    # Map each service to its features
                    service_features = {}
                    for col, val in feature_row.items():
                        svc = next((s for s in active_services if s in col), None)
                        if svc:
                            service_features.setdefault(svc, []).append(val)

                    # Build feature matrix for active nodes
                    nodes = list(service_features.keys())
                    node_features = torch.tensor(
                        [service_features[n] for n in nodes], dtype=torch.float
                    )

                    # Map nodes to indices for edge building
                    node_idx = {n: i for i, n in enumerate(nodes)}
                    edge_index = (
                        torch.tensor(
                            [
                                [node_idx[e[0]], node_idx[e[1]]]
                                for e in edges
                                if e[0] in node_idx and e[1] in node_idx
                            ],
                            dtype=torch.long,
                        ).T
                        if edges
                        else torch.empty((2, 0), dtype=torch.long)
                    )

                    sample = {
                        "x": node_features,
                        "edge_index": edge_index,
                        "label": label,
                        "timestamp": minute,
                        "fault": fault_label,
                        "experiment": exp_folder.name,
                        "run": run_folder.name,
                    }

                    (normal_samples if label == 0 else abnormal_samples).append(sample)

                # ------------------- Save aggregated pickles -------------------
                out_dir = save_dir / fault_label / run_folder.name
                out_dir.mkdir(parents=True, exist_ok=True)

                if normal_samples:
                    with open(out_dir / "normal.pkl", "wb") as f:
                        pickle.dump(normal_samples, f)
                if abnormal_samples:
                    with open(out_dir / "abnormal.pkl", "wb") as f:
                        pickle.dump(abnormal_samples, f)

                print(
                    f"✅ {fault_label}/{run_folder.name}: saved "
                    f"{len(normal_samples)} normal, {len(abnormal_samples)} abnormal samples → {out_dir}"
                )

    print(f"\n🎯 Extraction complete for {experiment_phase}")
