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
from configs import LOG_EMBEDDER_BATCH_SIZE
from preprocess.log_normalizers import tt_normalizer, ss_ob_normalizer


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

    feature_union = find_feature_union(exp_folders)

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
    data_root: Path,
    save_root: Path,
    delta_minutes: int = 1,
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

    feature_union = find_feature_union(exp_folders)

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
        # for fault_folder in tqdm(fault_folders, desc=f"{exp_folder.name} faults"):
        #     root_cause = fault_folder.name.split("_")[0]
        #     fault_label = fault_folder.name.split("_")[1]
        #     for run_folder in sorted(fault_folder.iterdir()):
        #         if not run_folder.is_dir():
        #             continue

        #         inject_path = run_folder / "inject_time.txt"
        #         if not inject_path.exists():
        #             print(f"⚠️ Skipping {run_folder}, no inject_time.txt")
        #             continue

        #         try:
        #             inject_time = float(open(inject_path).read().strip())
        #             inject_time = auto_convert_timestamp(inject_time)
        #         except Exception as e:
        #             print(f"⚠️ Invalid inject_time.txt in {run_folder}: {e}")
        #             continue
        #         try:
        #             logs_df = load_logs(dataset_name=run_folder)
        #         except Exception as e:
        #             print(f"⚠️ Failed to load logs in {run_folder}: {e}")

        #         if "TT" in str(exp_folder):
        #             logs_df["message_norm"] = logs_df["message"].apply(tt_normalizer)
        #         else:
        #             logs_df["message_norm"] = logs_df["message"].apply(ss_ob_normalizer)

        #         _ = logs_df["message_norm"].apply(template_miner.extract_template_id)

        for fault_folder in tqdm(fault_folders, desc=f"{exp_folder.name} faults"):
            root_cause = fault_folder.name.split("_")[0]
            fault_label = fault_folder.name.split("_")[1]
            for run_folder in sorted(fault_folder.iterdir()):
                template_miner = TemplateExtractor()
                if not run_folder.is_dir():
                    continue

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
                    # ------------------- Load telemetry -------------------
                    try:
                        metrics_df = load_metrics(run_folder)
                    except Exception as e:
                        print(f"⚠️ Failed to load metrics in {run_folder}: {e}")
                        continue

                    try:
                        logs_df = load_logs(dataset_name=run_folder)
                    except Exception as e:
                        print(f"⚠️ Failed to load logs in {run_folder}: {e}")
                        continue

                    try:
                        trace_df = load_trace(run_folder)
                    except Exception as e:
                        print(f"⚠️ Failed to load trace in {run_folder}: {e}")
                        continue

                    # ------------------- Preprocess -------------------
                    minute_metrics = (
                        prep_metrics(metrics_df=metrics_df)
                        if not metrics_df.empty
                        else pd.DataFrame()
                    )

                    minute_trace = (
                        prep_trace(trace_df) if not trace_df.empty else pd.DataFrame()
                    )

                    trace_nodes = {c.split("_")[0] for c in minute_trace.columns}
                    logs_nodes = set(logs_df["container_name"])
                    metrics_nodes = {
                        c.split("_")[0]
                        for c in minute_metrics.columns
                        if len(c.split("_")[0]) > 2
                    }

                    trace_features = {c.split("_")[1] for c in minute_trace.columns}
                    # logs_features = {c.split("_")[1] for c in minute_logs.columns}
                    metrics_features = set(feature_union)

                    nodes = sorted(trace_nodes | logs_nodes | metrics_nodes)
                    print(f"{run_folder} {fault_folder}, {len(nodes)}")
                    features = trace_features | metrics_features
                    node_idx = {n: i for i, n in enumerate(nodes)}

                    # ------------------- Build edges -------------------
                    edges_by_minute = {}
                    if not trace_df.empty:
                        try:
                            _, edges_by_minute = extract_trace_edges(trace_df)
                        except Exception as e:
                            print(f"⚠️ Edge extraction failed in {run_folder}: {e}")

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

                    # ------------------- Normalize -------------------
                    # normal_mask = fused.index < inject_time
                    # mu = (fused.loc[normal_mask] if normal_mask.any() else fused).mean()
                    # sigma = (
                    #     (fused.loc[normal_mask] if normal_mask.any() else fused)
                    #     .std(ddof=0)
                    #     .replace(0, 1e-8)
                    # )
                    # fused = ((fused - mu) / sigma).clip(-10, 10)
                    if "TT" in str(exp_folder):
                        logs_df["message_norm"] = logs_df["message"].apply(
                            tt_normalizer
                        )
                    else:
                        logs_df["message_norm"] = logs_df["message"].apply(
                            ss_ob_normalizer
                        )
                    minute_logs = prep_drain_features(nodes, logs_df, template_miner)

                    # ------------------- Build node features -------------------
                    node_feature_dict = {}
                    for node in nodes:
                        cols = [f"{node}_{feat}" for feat in features]
                        df = (
                            fused.reindex(columns=cols)
                            .apply(pd.to_numeric, errors="coerce")
                            .fillna(0.0)
                        )
                        node_feature_dict[node] = df

                    graph_samples = []
                    for min_idx, minute in enumerate(fused.index):
                        try:
                            ts_unix = minute.timestamp()
                            label = (
                                0
                                if ts_unix
                                < inject_time.timestamp() - 60 * delta_minutes
                                else 1
                            )
                            edges = edges_by_minute.get(minute, [])
                            metric_feat = torch.tensor(
                                np.array(
                                    [
                                        node_feature_dict[node].loc[minute].to_list()
                                        for node in nodes
                                    ]
                                ),
                                dtype=torch.float,
                            )

                            log_feat = minute_logs[:, min_idx, :].squeeze(axis=1)

                            node_features = torch.cat((metric_feat, log_feat), dim=1)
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
                                "experiment": exp_folder.name,
                                "run": run_folder.name,
                                "node_names": list(nodes),
                            }
                            graph_samples.append(sample)
                        except Exception as e:
                            print(
                                f"⚠️ Error building sample at {minute} in {run_folder}: {e}"
                            )
                            continue

                except Exception as e:
                    print(
                        f"❌ {exp_folder.name}/{fault_folder.name}/{run_folder.name} failed:\n{e}"
                    )
                    traceback.print_exc()
                    continue

                # ------------------- Save -------------------
                out_dir = save_dir / fault_folder.name / run_folder.name
                out_dir.mkdir(parents=True, exist_ok=True)
                try:
                    if graph_samples:
                        with open(out_dir / "sequence.pkl", "wb") as f:
                            pickle.dump(graph_samples, f)
                    print(
                        f"✅ {fault_folder.name}/{run_folder.name}: "
                        f"{len(graph_samples)} Samples"
                    )
                except Exception as e:
                    print(f"❌ Saving failed for {run_folder}: {e}")
                    traceback.print_exc()
                    continue
