import torch
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from functools import reduce
import traceback

from preprocess.metrics import prep_metrics, find_feature_union
from preprocess.traces import prep_trace, extract_trace_edges
from preprocess.logs import prep_logs
from preprocess.drain import prep_drain_features
from preprocess.drain import TemplateExtractor
from utils.data_loader import load_trace, load_logs, load_metrics
from utils.misc import auto_convert_timestamp
from utils.service_names import *
from preprocess.log_normalizers import tt_normalizer, ss_ob_normalizer
from utils.misc import get_processed_path

def drain_logs(
    data_root: Path,
    save_root: Path,
    experiment_phases: list = ["RE2", "RE3"],
):
    """
    Extract per-minute graph samples for RCAEval datasets and
    aggregate all normal/abnormal samples into pickle files per run.

    Each run_folder is isolated: if one fails, processing continues.
    """
    exp = [e.upper() for e in experiment_phases]
    exp_folders = [
        p
        for p in data_root.iterdir()
        if p.is_dir() and any(p.name.startswith(e) for e in exp)
    ]
    if not exp_folders:
        print(f"⚠️ No folders found for {exp} in {data_root}")
        return

    for exp_folder in exp_folders:
        exp_phase = exp_folder.name.split("-")[0]
        system_id = exp_folder.name.split("-")[1]
        print(f"\n=== Processing {exp_folder.name} ===")
        if "SS" in str(exp_folder) or "RE1" in str(exp_folder):
            print(f"Path {exp_folder} Skipped!")
            continue
        save_dir = Path(save_root) / exp_phase / exp_folder.name
        save_dir.mkdir(parents=True, exist_ok=True)
        fault_folders = [p for p in exp_folder.iterdir() if p.is_dir()]
        template_miner = TemplateExtractor()
        for fault_folder in tqdm(fault_folders, desc=f"{exp_folder.name} faults"):
            root_cause = fault_folder.name.split("_")[0]
            fault_label = fault_folder.name.split("_")[1]
            for run_folder in sorted(fault_folder.iterdir()):
                if not run_folder.is_dir():
                    continue
                out_dir = save_dir / fault_folder.name / run_folder.name
                out_dir.mkdir(parents=True, exist_ok=True)
                inject_path = run_folder / "inject_time.txt"
                if not inject_path.exists():
                    print(f"⚠️ Skipping {run_folder}, no inject_time.txt")
                    continue

                try:
                    inject_time = float(open(inject_path).read().strip())
                    inject_time = auto_convert_timestamp(inject_time)
                except Exception as e:
                    print(f"⚠️ Invalid inject_time.txt in {run_folder}: {e}")
                    continue
                try:
                    logs_df = load_logs(dataset_name=run_folder)
                except Exception as e:
                    print(f"⚠️ Failed to load logs in {run_folder}: {e}")

                try:
                    if "TT" in str(exp_folder):
                        logs_df["message_norm"] = logs_df["message"].apply(
                            tt_normalizer
                        )
                    else:
                        logs_df["message_norm"] = logs_df["message"].apply(
                            ss_ob_normalizer
                        )
                    logs_df["message_template"] = logs_df["message_norm"].apply(
                        template_miner.extract_template
                    )
                    logs_df["template_id"] = logs_df["message_norm"].apply(
                        template_miner.extract_template_id
                    )

                    logs_df.to_csv(out_dir / "logsts.csv")
                except Exception as e:
                    print(f"⚠️ Failed to prepare logs in {run_folder}: {e}")
                    continue


def extract_graph_samples(
    fault_folder: Path,
    logsts_path: Path=None,
    metrics_path: Path=None,
    traces_path: Path=None,
    save: bool = False,
):
    """
    Extract per-minute graph samples for RCAEval datasets and
    aggregate all normal/abnormal samples into pickle files per run.

    Each run_folder is isolated: if one fails, processing continues.
    """

    exp_phase = fault_folder.parent.parent.name.split("-")[0]
    system_id = fault_folder.parent.parent.name.split("-")[1]
    feature_union = find_feature_union(fault_folder.parent.parent)

    print(f"\n=== Processing {fault_folder} ===")
    if "SS" in str(fault_folder) or "RE1" in str(fault_folder):
        print(f"Path {fault_folder} Skipped!")
        return

    root_cause = fault_folder.parent.name.split("_")[0]
    fault_label = fault_folder.parent.name.split("_")[1]
    try:
        if not fault_folder.is_dir():
            raise Exception(f"{fault_folder} is not a directory")

        inject_path = fault_folder / "inject_time.txt"
        if not inject_path.exists():
            raise Exception(f"{fault_folder} no inject_time.txt")

        try:
            inject_time = float(open(inject_path).read().strip())
            inject_time = auto_convert_timestamp(inject_time)
        except Exception as e:
            raise Exception(f"Invalid inject_time.txt in {fault_folder}: {e}")

        # ------------------- Load telemetry -------------------
        try:
            if metrics_path is None:
                metrics_df = load_metrics(fault_folder)
            else:
                metrics_df = load_metrics(metrics_path)
        except Exception as e:
            raise Exception(f"Failed to load metrics in {fault_folder}: {e}")

        try:
            if logsts_path is None:
                logs_df = load_logs(dataset_name=fault_folder,file_name="logsts.csv")
            else:
                logs_df = load_logs(logsts_path,file_name="logsts.csv")
        except Exception as e:
            raise Exception(f"Failed to load logs in {fault_folder}: {e}")

        try:
            if traces_path is None:
                trace_df = load_trace(fault_folder)
            else:
                trace_df = load_trace(traces_path)
        except Exception as e:
            raise Exception(f"Failed to load trace in {fault_folder}: {e}")

        # ------------------- Preprocess -------------------
        minute_metrics = (
            prep_metrics(metrics_df=metrics_df)
            if not metrics_df.empty
            else pd.DataFrame()
        )

        minute_trace = (
            prep_trace(trace_df) if not trace_df.empty else pd.DataFrame()
        )

        trace_features = {c.split("_")[1] for c in minute_trace.columns}
        # logs_features = {c.split("_")[1] for c in minute_logs.columns}
        metrics_features = set(feature_union)
        if system_id == "TT":
            service_nodes = set([col.split("_")[0] for col in minute_metrics.columns if col.split("_")[0] in TT_BUSINESS_SERVICES])
            non_service_nodes = set([col.split("_")[0] for col in minute_metrics.columns if col.split("_")[0] not in TT_BUSINESS_SERVICES])
        elif system_id == "SS":
            service_nodes = set([col.split("_")[0] for col in minute_metrics.columns if col.split("_")[0] in SS_BUSINESS_SERVICES])
            non_service_nodes = set([col.split("_")[0] for col in minute_metrics.columns if col.split("_")[0] not in SS_BUSINESS_SERVICES])
        elif system_id == "OB":
            service_nodes = set([col.split("_")[0] for col in minute_metrics.columns if col.split("_")[0] in OB_BUSINESS_SERVICES])
            non_service_nodes = set([col.split("_")[0] for col in minute_metrics.columns if col.split("_")[0] not in OB_BUSINESS_SERVICES])

        features = trace_features | metrics_features


        # ------------------- Build edges -------------------
        edges_by_minute = {}
        if not trace_df.empty:
            try:
                _, edges_by_minute = extract_trace_edges(trace_df)
            except Exception as e:
                print(f"⚠️ Edge extraction failed in {fault_folder}: {e}")  

        # ------------------- Fuse -------------------
        dfs = [minute_metrics, minute_trace]
        fused = (
            reduce(
                lambda left, right: pd.merge(
                    left,
                    right,
                    left_index=True,
                    right_index=True,
                    how="outer",
                ),
                dfs,
            )
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
        )

        # minute_logs = prep_drain_features(service_nodes, fused.index,logs_df)

        # ------------------- Build node features -------------------
        # node_feature_dict = {}
        # node_feature_dict = {}
        nodes_list = sorted(list(service_nodes | non_service_nodes))
        node_idx = {n: i for i, n in enumerate(nodes_list)} # Update node_idx to match sorted list
        
        # Create Node Type Mask (1 for Service, 0 for Non-Service)
        # Shape: [Num_Nodes]
        node_type_mask = torch.tensor(
            [1.0 if n in service_nodes else 0.0 for n in nodes_list],
            dtype=torch.float
        )
        
        # Pre-compute (Time, Nodes, Features) array
        # First, ensure all DFs have same index and store them
        node_dfs = []
        for node in nodes_list:
            cols = [f"{node}_{feat}" for feat in features]
            df = (
                fused.reindex(columns=cols)
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
                .astype(np.float32)
            )
            node_dfs.append(df)
            
        # Stack values: each df is (Time, Features). Result: (Time, Nodes, Features)
        # We assume all DFs have the same index as 'fused'.
        all_metric_features = np.stack([df.values for df in node_dfs], axis=1)
        all_metric_features_tensor = torch.tensor(all_metric_features, dtype=torch.float)
        
        # Add Node Type Mask as an extra feature
        # Mask shape: [Num_Nodes] -> [1, Num_Nodes, 1] -> broadcasted
        T, N, F_dim = all_metric_features_tensor.shape
        type_feat = node_type_mask.view(1, N, 1).expand(T, N, 1)
        
        # Concatenate: Metrics + Logs + Type
        # Ensure minute_logs matches dimensions. If minute_logs only covers service_nodes, we might need padding.
        # However, drain_features usually expects specific nodes. Let's assume drain handles it or returns zeros for infra if not present.
        # Actually, prep_drain_features takes 'service_nodes'. We should probably update it to take 'nodes_list' or zero-pad here.
        # Current prep_drain_features likely returns [T, Len(service_nodes), Hidden].
        # We need to align it with nodes_list.
        
        # Re-Generate Logs features for ALL nodes (Infra will have 0 logs)
        minute_logs = prep_drain_features(logs_df=logs_df,nodes=set(nodes_list),minutes=fused.index)
        minute_logs = minute_logs.permute(1, 0, 2) # [T, N, Log_Dim]

        total_features = torch.cat([all_metric_features_tensor, minute_logs, type_feat], dim=2)
        graph_samples = []
        for min_idx, minute in enumerate(fused.index):
            try:
                ts_unix = minute.timestamp()
                label = (
                    0
                    if ts_unix < inject_time.timestamp()
                    else 1
                )
                edges = edges_by_minute.get(minute, [])
                
                # Fast slicing instead of slow pandas lookup
                node_features = total_features[min_idx]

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
                    "root_cause": root_cause,
                    "fault_type": fault_label,
                    "experiment": fault_folder.parent.name,
                    "run": fault_folder.name,
                    "node_names": list(nodes_list),
                    "node_masks": node_type_mask, # 1=Business, 0=Infra
                }
                graph_samples.append(sample)
            except Exception as e:
                raise Exception(
                    f"Error building sample at {minute} in {fault_folder}: {e}"
                )
        # ------------------- Save -------------------
        if save:
            try:
                if graph_samples:
                    save_folder = get_processed_path(fault_folder,"processed_data")
                    with open(save_folder / "sequence.pkl", "wb") as f:
                        pickle.dump(graph_samples, f)
                    print(
                        f"✅ Saved {save_folder}: "
                        f"{len(graph_samples)} Samples"
                    )
            except Exception as e:
                raise Exception(f"Saving failed for {save_folder}: {e}")
        return graph_samples

    except Exception as e:
        raise Exception(
            f"❌ Failed to extract graph samples for {fault_folder}:\n{e}"
        )

