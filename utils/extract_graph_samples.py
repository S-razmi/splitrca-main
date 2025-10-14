import torch
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from functools import reduce
import csv


from preprocess.metrics import prep_metrics
from preprocess.traces import prep_trace, extract_trace_edges
from preprocess.logs import prep_logs
from utils.data_loader import load_trace, load_logs, load_metrics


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
        counter = 0

        fault_folders = [p for p in exp_folder.iterdir() if p.is_dir()]
        for fault_folder in tqdm(fault_folders, desc=f"{exp_folder.name} faults"):
            fault_label = fault_folder.name
            counter += 1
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

                trace_nodes = set([c.split("_")[0] for c in minute_trace.columns])
                logs_nodes = set([c.split("_")[0] for c in minute_logs.columns])
                metrics_nodes = set([c.split("_")[0] for c in minute_metrics.columns])

                trace_features = set([c.split("_")[1] for c in minute_trace.columns])
                logs_features = set([c.split("_")[1] for c in minute_logs.columns])
                metrics_features = set(
                    [c.split("_")[1] for c in minute_metrics.columns]
                )

                nodes = trace_nodes | logs_nodes | metrics_nodes
                features = trace_features | metrics_features
                node_idx = {n: i for i, n in enumerate(nodes)}

                # Extract graph structure (edges)
                edges_by_minute = {}
                if not trace_df.empty:
                    _, edges_by_minute = extract_trace_edges(trace_df)

                # ------------------- Fuse metrics, logs, traces -------------------
                dfs = [minute_metrics, minute_trace]
                fused = reduce(
                    lambda left, right: pd.merge(
                        left, right, left_index=True, right_index=True, how="outer"
                    ),
                    dfs,
                )
                minute_metrics = minute_metrics.apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0.0)
                minute_trace = minute_trace.apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0.0)

                # ---------------------------------------------------------
                # 2️⃣  variance-stabilizing transform on trace features
                # ---------------------------------------------------------
                # these are typically heavy-tailed latency metrics
                minute_trace = np.log1p(
                    np.clip(minute_trace, a_min=0, a_max=None)
                )  # log1p for positive values

                # ---------------------------------------------------------
                # 3️⃣  clip outliers (winsorization)
                # ---------------------------------------------------------
                # Avoid rare extreme spikes dominating μ/σ
                q_low, q_high = minute_trace.quantile(0.01), minute_trace.quantile(0.99)
                minute_trace = minute_trace.clip(lower=q_low, upper=q_high, axis=1)

                # ---------------------------------------------------------
                # 4️⃣  fuse modalities (outer join on timestamp)
                # ---------------------------------------------------------
                dfs = [minute_metrics, minute_trace]
                fused = reduce(
                    lambda left, right: pd.merge(
                        left, right, left_index=True, right_index=True, how="outer"
                    ),
                    dfs,
                )
                fused = fused.fillna(0.0)

                # ---------------------------------------------------------
                # 5️⃣  compute normalization statistics from normal window
                # ---------------------------------------------------------
                # normal_mask = fused.index < pd.to_datetime(inject_time, unit="s", utc=True)

                mu = fused.mean()
                sigma = fused.std(ddof=0)

                # floor small std to avoid divide-by-zero
                sigma = sigma.clip(lower=1e-3, upper=1e6)

                # ---------------------------------------------------------
                # 6️⃣  z-score normalization and final clipping
                # ---------------------------------------------------------
                fused = (fused - mu) / sigma
                fused = fused.clip(-10, 10)
                # # ------------------- ART-style normalization -------------------
                # # Compute normalization stats from normal (pre-injection) window only
                # normal_mask = fused.index < pd.to_datetime(
                #     inject_time, unit="s", utc=True
                # )

                # if normal_mask.any():
                #     mu = fused.loc[normal_mask].mean()
                #     sigma = (
                #         fused.loc[normal_mask].std(ddof=0).replace(0, 1e-8)
                #     )  # avoid div by zero
                # else:
                #     # fallback: use global mean/std if no normal region found
                #     mu = fused.mean()
                #     sigma = fused.std(ddof=0).replace(0, 1e-8)

                # # Apply z-score normalization to full data
                # fused = (fused - mu) / sigma

                node_feature_dictionary = {}
                index = minute_logs.index
                for node in nodes:
                    columns = [f"{node}_{feature}" for feature in features]
                    df = pd.DataFrame(columns=list(columns), index=index)
                    df = (
                        fused.reindex(index=df.index, columns=df.columns)
                        .apply(pd.to_numeric, errors="coerce")
                        .fillna(0.0)
                    )
                    node_feature_dictionary[node] = df

                # ------------------- Build graph samples -------------------
                normal_samples, abnormal_samples = [], []

                for minute in fused.index:
                    ts_unix = minute.timestamp()
                    label = 0 if ts_unix < inject_time - 60 * delta_minutes else 1
                    edges = edges_by_minute.get(minute, [])

                    # Use trace-derived active nodes up to this minute

                    node_features = torch.tensor(
                        np.array(
                            [
                                node_feature.loc[minute].to_list()
                                for node_feature in node_feature_dictionary.values()
                            ]
                        ),
                        dtype=torch.float,
                    )

                    # Ensure output directory exists
                    out_dir = Path("temp")
                    out_dir.mkdir(parents=True, exist_ok=True)

                    csv_path = out_dir / f"{counter}.csv"

                    with open(csv_path, "a", newline="") as f:
                        writer = csv.writer(f)
                        # Safely get first dataframe
                        df = next(iter(node_feature_dictionary.values()))
                        # Write its column names as one row
                        writer.writerow(df.columns.tolist())

                    print(f"✅ Saved feature names → {csv_path}")
                    # Map nodes to indices for edge building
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
