import torch
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from functools import reduce

from preprocess.metrics import prep_metrics, find_feature_union, _nan_report
from preprocess.traces import prep_trace, extract_trace_edges
from preprocess.drain import prep_drain_features
from preprocess.drain import TemplateExtractor
from utils.data_loader import load_trace, load_logs, load_metrics
from utils.misc import auto_convert_timestamp
from utils.service_names import *
from preprocess.log_normalizers import tt_normalizer, ss_ob_normalizer
from utils.misc import get_processed_path

def drain_logs(
    exp_folder: Path,
    save_root: Path,
):
    """
    Run Drain parsing on all logs within a specific experiment folder (Dataset).
    Resets TemplateExtractor for this dataset.
    Saves output to 'logts_1.csv'.
    """
    print(f"\n=== Draining Logs for {exp_folder.name} ===")

    # save_dir = Path(save_root) / exp_phase / exp_folder.name
    # The processed path structure in run_preprocess usually ends with the run name. 
    # Here we are iterating over runs inside the exp_folder.
    
    # We want to save to: save_root / exp_phase / exp_folder.name / fault / run / logts_1.csv
    # But get_processed_path usually handles the structure.
    # Let's align with how run_preprocess expects it.
    
    fault_folders = [p for p in exp_folder.iterdir() if p.is_dir()]
    template_miner = TemplateExtractor() # Reset per Dataset
    
    for fault_folder in tqdm(fault_folders, desc=f"{exp_folder.name} faults"):
        for run_folder in sorted(fault_folder.iterdir()):
            if not run_folder.is_dir():
                continue
            
            # Construct processed output directory
            # Structure: processed_dir / exp_phase / exp_name / fault_name / run_name
            # helper get_processed_path(run_folder, save_root) does this.
            out_dir = get_processed_path(run_folder, save_root)
            out_dir.mkdir(parents=True, exist_ok=True)
            
            # Check inject time existence (optional, but good for validity)
            inject_path = run_folder / "inject_time.txt"
            if not inject_path.exists():
                # print(f"⚠️ Skipping {run_folder}, no inject_time.txt")
                continue

            try:
                logs_df = load_logs(dataset_name=run_folder)
            except Exception as e:
                print(f"⚠️ Failed to load logs in {run_folder}: {e}")
                continue

            try:
                if "TT" in str(exp_folder):
                    logs_df["message_norm"] = logs_df["message"].map(
                        tt_normalizer
                    )
                else:
                    logs_df["message_norm"] = logs_df["message"].map(
                        ss_ob_normalizer
                    )
                logs_df[["message_template", "template_id"]] = pd.DataFrame(
                    logs_df["message_norm"].map(template_miner.extract_template).tolist(),
                    index=logs_df.index
                )
                # Save as logts_1.csv
                logs_df.to_csv(out_dir / "logts_1.csv")
            except Exception as e:
                print(f"⚠️ Failed to prepare logs in {run_folder}: {e}")
                continue


def _write_nan_report(save_folder: Path, fault_folder: Path, nan_metrics: dict, nan_trace: dict, nan_fused: dict):
    """
    Write a human-readable NaN report to ``save_folder/nan_report.txt``.
    Reports NaN counts per column for metrics, traces, and the fused DataFrame,
    all measured BEFORE fillna so you can see the real extent of missing data.
    """
    save_folder = Path(save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)
    report_path = save_folder / "nan_report.txt"

    def _fmt_section(stats: dict) -> str:
        lines = []
        label = stats.get("label", "unknown")
        shape = stats.get("shape", ("?", "?"))
        total = stats.get("total_nans", 0)
        cols  = stats.get("cols_with_nans", {})
        lines.append(f"[{label}]")
        lines.append(f"  Shape : {shape[0]} rows × {shape[1]} cols")
        lines.append(f"  Total NaNs : {total}")
        if cols:
            lines.append(f"  Columns with NaNs ({len(cols)}):")
            for col, cnt in cols.items():
                lines.append(f"    {col:<60s}  {cnt:>6d}")
        else:
            lines.append("  No NaN values found ✓")
        return "\n".join(lines)

    with open(report_path, "w") as f:
        f.write(f"NaN Report — {fault_folder}\n")
        f.write("=" * 70 + "\n\n")
        f.write(_fmt_section(nan_metrics) + "\n\n")
        f.write(_fmt_section(nan_trace)   + "\n\n")
        f.write(_fmt_section(nan_fused)   + "\n")


def extract_graph_samples(
    fault_folder: Path,
    logsts_path: Path = None,
    metrics_path: Path = None,
    traces_path: Path = None,
    save: bool = False,
    load_from_cache: bool = False,
    input_freq: str = "1min",
):
    """
        Extract per-minute graph samples for RCAEval datasets and
        aggregate all normal/abnormal samples into pickle files per run.
    2
        Each run_folder is isolated: if one fails, processing continues.
    """
    system_id = fault_folder.parent.parent.name.split("-")[1]
    feature_union = find_feature_union(fault_folder.parent.parent)
    save_folder = get_processed_path(fault_folder, "processed_data")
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

        try:
            if metrics_path is None:
                metrics_df = load_metrics(fault_folder)
            else:
                metrics_df = load_metrics(metrics_path)
        except Exception as e:
            raise Exception(f"Failed to load metrics in {fault_folder}: {e}")

        try:
            if logsts_path is None:
                logs_df = load_logs(dataset_name=fault_folder, file_name="logts_1.csv")
            else:
                logs_df = load_logs(logsts_path, file_name="logts_1.csv")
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
        # ------------------- Load telemetry -------------------
        if load_from_cache:
            minute_trace = pd.read_csv(save_folder / "traces.csv")
            minute_trace["minute"] = pd.to_datetime(minute_trace["minute"])
            minute_trace.set_index("minute", inplace=True)
            nan_trace = _nan_report(minute_trace, "traces/cached (before fillna)")
            minute_trace.fillna(0.0, inplace=True)

            try:
                minute_metrics, nan_metrics = (
                    prep_metrics(metrics_df=metrics_df, input_freq=input_freq)
                    if not metrics_df.empty
                    else (pd.DataFrame(), {"label": "metrics", "shape": (0, 0), "total_nans": 0, "cols_with_nans": {}})
                )
            except Exception as e:
                raise Exception(f"Failed to preprocess metrics in {fault_folder}: {e}")
        else:
            try:
                minute_trace, nan_trace = (
                    prep_trace(trace_df, input_freq=input_freq) if not trace_df.empty
                    else (pd.DataFrame(), {"label": "traces", "shape": (0, 0), "total_nans": 0, "cols_with_nans": {}})
                )
            except Exception as e:
                raise Exception(f"Failed to preprocess trace in {fault_folder}: {e}")
            try:
                minute_metrics, nan_metrics = (
                    prep_metrics(metrics_df=metrics_df, input_freq=input_freq)
                    if not metrics_df.empty
                    else (pd.DataFrame(), {"label": "metrics", "shape": (0, 0), "total_nans": 0, "cols_with_nans": {}})
                )
            except Exception as e:
                raise Exception(f"Failed to preprocess metrics in {fault_folder}: {e}")

        trace_features = {c.split("_")[1] for c in minute_trace.columns}
        # logs_features = {c.split("_")[1] for c in minute_logs.columns}
        metrics_features = set(feature_union)
        if system_id == "TT":
            service_base = {n.rsplit("-", 1)[0] for n in TT_BUSINESS_SERVICES}

            service_nodes = {
                col.split("_")[0]
                for col in minute_metrics.columns
                if col.split("_")[0].rsplit("-", 1)[0] in service_base
            }

            non_service_nodes = {
                col.split("_")[0]
                for col in minute_metrics.columns
                if col.split("_")[0].rsplit("-", 1)[0] not in service_base
            }
            # service_nodes = set(
            #     [
            #         col.split("_")[0].removesuffix("-service")
            #         for col in minute_metrics.columns
            #         if col.split("_")[0].removesuffix("-service") in [n.removesuffix("-service") for n in TT_BUSINESS_SERVICES]
            #     ]
            # )
            # non_service_nodes = set(
            #     [
            #         col.split("_")[0].removesuffix("-service")
            #         for col in minute_metrics.columns
            #         if col.split("_")[0].removesuffix("-service") not in [n.removesuffix("-service") for n in TT_BUSINESS_SERVICES]
            #     ]
            # )
        elif system_id == "SS":
            service_nodes = set(
                [
                    col.split("_")[0]
                    for col in minute_metrics.columns
                    if col.split("_")[0] in SS_BUSINESS_SERVICES
                ]
            )
            non_service_nodes = set(
                [
                    col.split("_")[0]
                    for col in minute_metrics.columns
                    if col.split("_")[0] not in SS_BUSINESS_SERVICES
                ]
            )
        elif system_id == "OB":
            service_base = {n.rsplit("-", 1)[0] for n in OB_BUSINESS_SERVICES}

            service_nodes = {
                col.split("_")[0]
                for col in minute_metrics.columns
                if col.split("_")[0].rsplit("-", 1)[0] in service_base
            }
            non_service_nodes = {
                col.split("_")[0]
                for col in minute_metrics.columns
                if col.split("_")[0].rsplit("-", 1)[0] not in service_base
            }
            # service_nodes = set(
            #     [
            #         col.split("_")[0]
            #         for col in minute_metrics.columns
            #         if col.split("_")[0] in OB_BUSINESS_SERVICES
            #     ]
            # )
            # non_service_nodes = set(
            #     [
            #         col.split("_")[0]
            #         for col in minute_metrics.columns
            #         if col.split("_")[0] not in OB_BUSINESS_SERVICES
            #     ]
            # )

        features = list(trace_features) + list(metrics_features)

        # ------------------- Build edges -------------------
        edges_by_minute = {}
        if not trace_df.empty:
            try:
                _, edges_by_minute = extract_trace_edges(trace_df, input_freq=input_freq)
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
        )
        nan_fused = _nan_report(fused, "fused (metrics + traces, before fillna)")
        fused = fused.fillna(0.0)


        # ------------------- Build node features -------------------
        nodes_list = sorted(list(service_nodes | non_service_nodes))
        node_idx = {
            n: i for i, n in enumerate(nodes_list)
        }  # Update node_idx to match sorted list

        # Create Node Type Mask (1 for Service, 0 for Non-Service)
        # Shape: [Num_Nodes]
        node_type_mask = torch.tensor(
            [1.0 if n in service_nodes else 0.0 for n in nodes_list], dtype=torch.float
        )

        # Pre-compute (Time, Nodes, Features) array
        # First, ensure all DFs have same index and store them
        node_dfs = []
        for node in nodes_list:
            cols = [f"{node}_{feat}" for feat in features]
            df = (
                fused.reindex(columns=cols)
                .apply(pd.to_numeric, errors="coerce")
                .astype(np.float32)
            ).fillna(0.0)
            node_dfs.append(df)

        all_cols = [f"{node}_{feat}" for node in nodes_list for feat in features]
        all_data = fused.reindex(columns=all_cols).apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32)
        node_arrays = np.split(all_data, len(nodes_list), axis=1)
       
        # Stack values: each df is (Time, Features). Result: (Time, Nodes, Features)
        # We assume all DFs have the same index as 'fused'.
        all_metric_features = np.stack([arr for arr in node_arrays], axis=1)
        all_metric_features_tensor = torch.tensor(
            all_metric_features, dtype=torch.float
        )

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
        if load_from_cache:
            log_features = pd.read_csv(save_folder / "log_features.csv")
            log_features["window_start"] = pd.to_datetime(log_features["window_start"])
        else:
            log_features = None
        minute_logs, log_features = prep_drain_features(
            logs_df=logs_df,
            features_df=log_features,
            nodes=set(nodes_list),
            minutes=fused.index,
            input_freq=input_freq,
        )
        minute_logs = minute_logs.permute(1, 0, 2)  # [T, N, Log_Dim]

        features = features + log_features
        total_features = torch.cat(
            [all_metric_features_tensor, minute_logs, type_feat], dim=2
        )
        timestamps = fused.index.view("int64") / 1e9
        inject_ts = inject_time.timestamp()

        labels = (timestamps >= inject_ts).astype(np.int8)

        node_info = {n: [i, node_type_mask[i].item()] for i, n in enumerate(nodes_list)}

        experiment = fault_folder.parent.name
        run = fault_folder.name

        graph_samples = [
            {
                "x": total_features[i],
                "label": int(labels[i]),
                "timestamp": timestamps[i],
                "root_cause": root_cause,
                "fault_type": fault_label,
                "experiment": experiment,
                "run": run,
                "node_info": node_info,
                "feature_names": features,
            }
            for i in range(len(total_features))
        ]

        # graph_samples = []
        # for min_idx, minute in enumerate(fused.index):
        #     try:
        #         ts_unix = minute.timestamp()
        #         label = 0 if ts_unix < inject_time.timestamp() else 1
        #         edges = edges_by_minute.get(minute, [])

        #         # Fast slicing instead of slow pandas lookup
        #         node_features = total_features[min_idx]

        #         edge_index = (
        #             torch.tensor(
        #                 [
        #                     [node_idx[e[0]], node_idx[e[1]]]
        #                     for e in edges
        #                     if e[0] in node_idx and e[1] in node_idx
        #                 ],
        #                 dtype=torch.long,
        #             ).T
        #             if edges
        #             else torch.empty((2, 0), dtype=torch.long)
        #         )
        #         node_idx = {
        #             n: [i, node_type_mask[i].item()] for i, n in enumerate(nodes_list)
        #         }  # Update node_idx to match sorted list
        #         sample = {
        #             "x": node_features,
        #             "edge_index": edge_index,
        #             "label": label,
        #             "timestamp": minute.timestamp(),
        #             "root_cause": root_cause,
        #             "fault_type": fault_label,
        #             "experiment": fault_folder.parent.name,
        #             "run": fault_folder.name,
        #             "node_info": node_idx,
        #             "feature_names": features,
        #         }
        #         graph_samples.append(sample)
        #     except Exception as e:
        #         raise Exception(
        #             f"Error building sample at {minute} in {fault_folder}: {e}"
        #         )
        # ------------------- Save -------------------
        if save:
            try:
                if graph_samples:
                    with open(save_folder / "sequence.pkl", "wb") as f:
                        pickle.dump(graph_samples, f)
                    print(f"✅ Saved {save_folder}: " f"{len(graph_samples)} Samples")
                # Write NaN report regardless of whether graph_samples is empty
                _write_nan_report(
                    save_folder,
                    fault_folder,
                    nan_metrics=nan_metrics,
                    nan_trace=nan_trace,
                    nan_fused=nan_fused,
                )
            except Exception as e:
                raise Exception(f"Saving failed for {save_folder}: {e}")
        return graph_samples

    except Exception as e:
        raise Exception(f"❌ Failed to extract graph samples for {fault_folder}:\n{e}")
