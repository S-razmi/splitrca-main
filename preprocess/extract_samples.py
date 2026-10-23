import torch
import pandas as pd
import numpy as np
from pathlib import Path
from functools import reduce

from preprocess.metrics import prep_metrics, find_feature_union, report_nan
from preprocess.traces import prep_trace_tt_ob, prep_trace_ss
from preprocess.log_features import (
    LOG_FEATURES,
    TEMPLATE_MAP_FILE,
    is_above_info,
    load_template_map,
    log_tensor,
    message_heads,
    write_template_counts,
)
from utils.loader import load_trace, load_logs, load_metrics
from preprocess.misc import auto_convert_timestamp, get_processed_path, write_report_nan
from utils.h5_io import save_sequence_h5
from utils.service_names import *


def run_heads(run_folder: Path) -> list:
    """Distinct message heads of an RE2 run in time order (input of the dataset's template fit)."""
    logs = pd.read_csv(run_folder / "logs.csv", usecols=["timestamp", "message"]).sort_values("timestamp", kind="stable")
    return list(message_heads(logs["message"]).unique())


def extract_samples(
    fault_folder: Path,
    metrics_path: Path = None,
    traces_path: Path = None,
    save: bool = False,
    load_from_cache: bool = False,
    input_freq: str = "1min",
    feature_union: list = None,
):
    """
        Extract per-minute graph samples for RCAEval datasets and
        aggregate all normal/abnormal samples into pickle files per run.
    2
        Each run_folder is isolated: if one fails, processing continues.
    """
    system_id = fault_folder.parent.parent.name.split("-")[1]
    if feature_union is None:
        feature_union = find_feature_union(fault_folder.parent.parent)
    save_folder = get_processed_path(fault_folder, Path("processed_data"))
    print(f"\n=== Processing {fault_folder} ===")
    if "RE1" in str(fault_folder):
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
            logs_df = load_logs(dataset_name=fault_folder, file_name="logs.csv")
        except Exception as e:
            raise Exception(f"Failed to load logs in {fault_folder}: {e}")

        # ------------------- Load telemetry -------------------
        if load_from_cache:
            minute_trace = pd.read_csv(save_folder / "traces.csv")
            minute_trace["minute"] = pd.to_datetime(minute_trace["minute"])
            minute_trace.set_index("minute", inplace=True)
            nan_trace = report_nan(minute_trace, "traces/cached (before fillna)")
            minute_trace.fillna(0.0, inplace=True)

            try:
                minute_metrics, nan_metrics = (
                    prep_metrics(metrics_df=metrics_df, input_freq=input_freq)
                    if not metrics_df.empty
                    else (
                        pd.DataFrame(),
                        {
                            "label": "metrics",
                            "shape": (0, 0),
                            "total_nans": 0,
                            "cols_with_nans": {},
                        },
                    )
                )
            except Exception as e:
                raise Exception(f"Failed to preprocess metrics in {fault_folder}: {e}")
        else:
            try:
                if system_id in ["TT", "OB"]:
                    trace_df = load_trace(fault_folder)
                    minute_trace, nan_trace = prep_trace_tt_ob(
                        trace_df, input_freq=input_freq
                    )
                elif system_id == "SS":
                    minute_trace, nan_trace = prep_trace_ss(
                        logs_df, input_freq=input_freq
                    )
            except Exception as e:
                raise Exception(f"Failed to preprocess trace in {fault_folder}: {e}")
            try:
                minute_metrics, nan_metrics = (
                    prep_metrics(metrics_df=metrics_df, input_freq=input_freq)
                    if not metrics_df.empty
                    else (
                        pd.DataFrame(),
                        {
                            "label": "metrics",
                            "shape": (0, 0),
                            "total_nans": 0,
                            "cols_with_nans": {},
                        },
                    )
                )
            except Exception as e:
                raise Exception(f"Failed to preprocess metrics in {fault_folder}: {e}")

        # sorted(): set iteration order is not stable across calls, and feature
        # order must be identical across every sample (mu_h/std_h/feature_names
        # are all positionally indexed against it downstream).
        trace_features = sorted({c.split("_")[1] for c in minute_trace.columns})
        # logs_features = {c.split("_")[1] for c in minute_logs.columns}
        metrics_features = sorted(set(feature_union))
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
        elif system_id == "SS":
            service_base = {n.rsplit("-", 1)[0] for n in SS_BUSINESS_SERVICES}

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

        features = (
            trace_features + metrics_features
        )  # TODO: add feature mask name or remove the feature names (preferably since its not really a feature!)

        # ------------------- Fuse -------------------
        dfs = [minute_metrics, minute_trace]
        fused = reduce(
            lambda left, right: pd.merge(
                left,
                right,
                left_index=True,
                right_index=True,
                how="outer",
            ),
            dfs,
        ).apply(pd.to_numeric, errors="coerce")
        nan_fused = report_nan(fused, "fused (metrics + traces, before fillna)")
        fused = fused.fillna(0.0)
        existing_fused_cols = set(
            fused.columns
        )  # columns actually present before zero-padding

        # ------------------- Build node features -------------------
        nodes_list = sorted(list(service_nodes | non_service_nodes))
        node_type_mask = torch.tensor(
            [1.0 if n in service_nodes else 0.0 for n in nodes_list], dtype=torch.float
        )

        all_cols = [f"{node}_{feat}" for node in nodes_list for feat in features]
        all_data = (
            fused.reindex(columns=all_cols)
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .values.astype(np.float32)
        )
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
        # Shared log features (preprocess.log_features) on the fused time grid; infra nodes have no logs.
        step_of = {ts: i for i, ts in enumerate(fused.index)}
        log_lines = pd.DataFrame({
            "step": logs_df["datetime"].dt.floor(input_freq).map(step_of).fillna(-1).astype(int),
            "node": logs_df["container_name"],
            "head": message_heads(logs_df["message"]),
            "above_info": is_above_info(logs_df["level"], logs_df["message"]),
        })
        template_map = load_template_map(save_folder.parent.parent / TEMPLATE_MAP_FILE)
        log_x, node_log_mask, log_counts = log_tensor(log_lines, nodes_list, len(fused.index), template_map)
        minute_logs = torch.from_numpy(log_x)  # [T, N, Log_Dim]

        # --- Compute per-node feature availability mask ---
        # metrics+traces: available if the {node}_{feature} column existed before zero-padding
        _mt_features = (
            features  # features = trace + metrics at this point, before log append
        )
        node_mt_mask = np.array(
            [
                [f"{node}_{feat}" in existing_fused_cols for feat in _mt_features]
                for node in nodes_list
            ],
            dtype=bool,
        )  # [N, len(mt_features)]
        # logs: node_log_mask from log_tensor (the node logs at least one line in the window)
        # type flag: always available for every node
        node_feature_mask = torch.tensor(
            np.concatenate(
                [
                    node_mt_mask,
                    node_log_mask,
                    np.ones((len(nodes_list), 1), dtype=bool),
                ],
                axis=1,
            ),
            dtype=torch.bool,
        )  # [N, F_total]

        features = features + list(LOG_FEATURES)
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
                "node_feature_mask": node_feature_mask,  # [N, F_total] bool — same for all timesteps
            }
            for i in range(len(total_features))
        ]
        # ------------------- Save -------------------
        if save:
            try:
                save_folder.mkdir(parents=True, exist_ok=True)
                if graph_samples:
                    write_template_counts(log_counts, save_folder)
                    save_sequence_h5(graph_samples, save_folder / "sequence.h5")
                    print(f"✅ Saved {save_folder}: " f"{len(graph_samples)} Samples")
                # Write NaN report regardless of whether graph_samples is empty
                write_report_nan(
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
