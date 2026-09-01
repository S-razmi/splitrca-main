import os
import re
import argparse
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime
from prettytable import PrettyTable
from model.ablation import AblationConfig, SIGNAL_KEYS, str2bool
from model.setup import prepare_datasets, setup_devices
from model.training import run_env


def discover_dataset_dir(preprocessed_data_dir: Path):
    # --- Discover all candidate dataset directories (2 levels deep under processed_dir) ---
    all_dirs = [
        tb
        for phase in sorted(preprocessed_data_dir.iterdir())
        if phase.is_dir()
        for tb in sorted(phase.iterdir())
        if tb.is_dir()
    ]
    if args.data_group != ["all"]:
        all_dirs = [d for d in all_dirs if d.name in args.data_group]

    if not all_dirs:
        print(
            f"⚠️  No datasets found under '{args.processed_dir}' matching {args.data_group}"
        )
        return None

    print(f"\n📂 Found {len(all_dirs)} dataset(s): {[d.name for d in all_dirs]}\n")
    return all_dirs


def process_splitrca(args, parent_dir=None, split_seed=None):
    ablation_config = AblationConfig.from_args(args)
    preprocessed_root = Path(args.processed_dir)
    all_dirs = discover_dataset_dir(preprocessed_root)

    # Create output folder — inside parent_dir when running repeats
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if parent_dir is not None:
        out_dir = os.path.join(parent_dir, f"{timestamp}_seed{args.seed}")
    else:
        out_dir = os.path.join(
            args.outbase,
            args.data_group_name,
            ablation_config.name(),
            f"{timestamp}_seed{args.seed}",
        )
    os.makedirs(out_dir, exist_ok=True)

    # --- Process each dataset independently ---
    for dataset_dir in all_dirs:
        print(f"\n{'='*60}")
        print(f"  Dataset: {dataset_dir.name}")
        print(f"{'='*60}")

        # 1. Load + split + normalise this one dataset
        exclude_features = [
            # 'trace-lat-p95',
            "trace-in-edge-cv",
            #  'trace-lat-p99',
            "trace-out-edge-reqcount",
            "trace-in-edge-reqcount",
            #  'trace-lat-mean',
            "trace-in-edge-p95",
            "trace-cp-ratio",
            #  'trace-reqcount',
            "trace-out-edge-cv",
            "trace-cp-contribution",
            #  'trace-lat-cv',
            "trace-out-edge-p95",
        ]
        if exclude_features:
            print(f"  🚫 Excluding features: {exclude_features}")

        dataset = prepare_datasets(
            dataset=dataset_dir,
            batch_size=args.batch_size,
            seed=split_seed,
            train_ratio=args.split_ratio,
            use_logs=args.use_logs,
            use_traces=args.use_traces,
            use_metrics=args.use_metrics,
            from_cache=args.from_cache,
            input_freq=args.input_freq,
            exclude_features=exclude_features,
            normalization_window_size=args.normalization_window_size,
            normalization=args.normalization,
        )
        if not dataset:
            print(f"  ⚠️  No data loaded for {dataset_dir.name}, skipping.")
            continue

        # 2. Build per-node models + server for this dataset
        clients, server, _ = setup_devices(dataset, args)

        # 3. Train + evaluate (shared output folder, tagged with dataset name)
        run_env(
            clients,
            server,
            args.num_rounds,
            args.local_epoch,
            args,
            out_dir=out_dir,
            dataset=dataset_dir.name,
        )

    return out_dir


_TEST_COLS = [
    "round",
    "experiment",
    "test_rec_loss",
    "test_ad_f1",
    "test_ad_prec",
    "test_ad_rec",
    "test_avg5",
    "test_macro_avg5",
    "runtime_sec",
    "memory_mb",
    "communication_cost_bytes",
]


def _read_training_log(csv_path):
    """Parse training_log.csv which mixes 6-col train rows and a 7-col test row."""
    train_rows, test_rows = [], []
    with open(csv_path) as f:
        header = next(f).strip().split(",")
        for line in f:
            vals = line.strip().split(",")
            if not vals or vals == [""]:
                continue
            if vals[0] == "test" and len(vals) == len(_TEST_COLS):
                test_rows.append(dict(zip(_TEST_COLS, vals)))
            elif len(vals) == len(header):
                train_rows.append(dict(zip(header, vals)))

    train_df = (
        pd.DataFrame(train_rows, columns=header)
        if train_rows
        else pd.DataFrame(columns=header)
    )
    for col in header:
        if col != "round":
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
    if not train_df.empty:
        train_df["round"] = pd.to_numeric(train_df["round"], errors="coerce")

    test_df = (
        pd.DataFrame(test_rows, columns=_TEST_COLS)
        if test_rows
        else pd.DataFrame(columns=_TEST_COLS)
    )
    for col in _TEST_COLS:
        if col not in {"round", "experiment"}:
            test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

    return train_df, test_df


_TRAIN_LINE_RE = re.compile(
    r"(?:\[(?P<dataset>[^\]]+)\]\s+)?Round\s+(?P<round>\d+):\s+"
    r"TrainLoss=(?P<train_loss>[0-9.eE+\-]+)\s+"
    r"TrainEvalRecLoss=(?P<train_eval_rec_loss>[0-9.eE+\-]+)\s+"
    r"TrainAD_F1=(?P<train_ad_f1>[0-9.eE+\-]+)\s+"
    r"ValRecLoss=(?P<val_rec_loss>[0-9.eE+\-]+)\s+"
    r"ValAD_F1=(?P<val_ad_f1>[0-9.eE+\-]+)"
)
_TEST_HEADER_RE = re.compile(r"(?:\[(?P<dataset>[^\]]+)\]\s+)?TEST RESULTS")
_TEST_VALUES_RE = re.compile(
    r"RecLoss=(?P<rec_loss>[0-9.eE+\-]+)\s+"
    r"AD_F1=(?P<ad_f1>[0-9.eE+\-]+)\s+"
    r"AD_Prec=(?P<ad_prec>[0-9.eE+\-]+)\s+"
    r"AD_Rec=(?P<ad_rec>[0-9.eE+\-]+)\s+"
    r"(?:Avg_Delay=(?P<avg_delay>[0-9.eE+\-]+)steps\s+\([^)]*\)\s+)?"
    r"RCA_Avg5=(?P<rca_avg5>[0-9.eE+\-]+)\s+"
    r"RCA_MacroAvg5=(?P<rca_macro_avg5>[0-9.eE+\-]+)\s+"
)


def _parse_training_log_txt(log_path):
    """Return (train_rows, test_rows) parsed from a training_log.txt file."""
    train_rows, test_rows = [], []
    pending_dataset = None
    with open(log_path) as f:
        for line in f:
            m = _TRAIN_LINE_RE.search(line)
            if m:
                g = m.groupdict()
                train_rows.append(
                    {
                        "dataset": g.get("dataset") or "",
                        "round": int(g["round"]),
                        "train_loss": float(g["train_loss"]),
                        "train_eval_rec_loss": float(g["train_eval_rec_loss"]),
                        "train_ad_f1": float(g["train_ad_f1"]),
                        "val_rec_loss": float(g["val_rec_loss"]),
                        "val_ad_f1": float(g["val_ad_f1"]),
                    }
                )
                continue

            m = _TEST_HEADER_RE.search(line)
            if m:
                pending_dataset = m.group("dataset") or ""
                continue

            if pending_dataset is not None:
                m = _TEST_VALUES_RE.search(line)
                if m:
                    g = m.groupdict()
                    row_dict = {
                        "dataset": pending_dataset,
                        "rec_loss": float(g["rec_loss"]),
                        "ad_f1": float(g["ad_f1"]),
                        "ad_prec": float(g["ad_prec"]),
                        "ad_rec": float(g["ad_rec"]),
                        "rca_avg5": float(g["rca_avg5"]),
                        "rca_macro_avg5": float(g["rca_macro_avg5"]),
                    }
                    if g.get("avg_delay") is not None:
                        row_dict["avg_delay"] = float(g["avg_delay"])
                    test_rows.append(row_dict)
                    pending_dataset = None

    return train_rows, test_rows


_EVAL_DETAIL_NUMERIC = [
    "Train #",
    "Train Loss",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "Avg Delay",
    "Recon Loss",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "RCA Entropy",
]


def aggregate_eval_details(repeat_dirs, repeats_root):
    """Average per-fault-type test rows from evaluation_details.csv across repeats.
    Also appends an Overall row from averaged test_summary.csv values.
    Writes repeats_avg_eval_details.csv and returns the averaged DataFrame.
    """
    dfs = []
    for d in repeat_dirs:
        p = os.path.join(d, "evaluation_details.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            dfs.append(df)

    if not dfs:
        return None

    combined = pd.concat(dfs, ignore_index=True)
    test_df = combined[combined["Phase"] == "test"].copy()
    if test_df.empty:
        return None

    for col in _EVAL_DETAIL_NUMERIC:
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

    avg = (
        test_df.groupby(["Client", "Fault Type"])[_EVAL_DETAIL_NUMERIC]
        .mean()
        .reset_index()
    )

    # Append an Overall row computed from the already-averaged per-fault-type rows.
    # Use a Samples-weighted mean so ratio columns aggregate correctly.
    numeric_cols = [c for c in _EVAL_DETAIL_NUMERIC if c in avg.columns]
    if numeric_cols:
        if "Samples" in avg.columns and avg["Samples"].sum() > 0:
            total_samples = avg["Samples"].sum()
            overall_row = {
                "Client": "Overall",
                "Fault Type": "all",
                "Samples": total_samples,
            }
            for col in numeric_cols:
                if col != "Samples":
                    overall_row[col] = (avg[col] * avg["Samples"]).sum() / total_samples
        else:
            overall_row = {"Client": "Overall", "Fault Type": "all"}
            for col in numeric_cols:
                overall_row[col] = avg[col].mean()
        avg = pd.concat([avg, pd.DataFrame([overall_row])], ignore_index=True)

    out_path = os.path.join(repeats_root, "repeats_avg_eval_details.csv")
    avg.to_csv(out_path, index=False)
    print(f"  Averaged eval CSV → {out_path}")
    return avg


def aggregate_repeat_results(repeat_dirs, repeats_root):
    """Average training_log.csv across all repeat runs and write a summary CSV."""
    summary_file = os.path.join(repeats_root, "repeats_avg_training_log.csv")

    train_dfs, test_dfs = [], []
    for d in repeat_dirs:
        csv_path = os.path.join(d, "training_log.csv")
        if not os.path.exists(csv_path):
            continue
        train_df, test_df = _read_training_log(csv_path)
        if not train_df.empty:
            train_dfs.append(train_df)
        if not test_df.empty:
            test_dfs.append(test_df)

    if not train_dfs and not test_dfs:
        print(
            "No training_log.csv files found across repeats — skipping CSV aggregation."
        )
        return

    rows = []
    if train_dfs:
        combined = pd.concat(train_dfs)
        rows.append(combined.groupby("round").mean().reset_index())

    if test_dfs:
        combined_test = pd.concat(test_dfs)
        numeric_cols = [c for c in _TEST_COLS if c not in {"round", "experiment"}]
        avg_test = combined_test[numeric_cols].mean().to_frame().T
        avg_test.insert(0, "round", "test")
        rows.append(avg_test)

    pd.concat(rows, ignore_index=True).to_csv(summary_file, index=False)
    print(f"  Averaged CSV  → {summary_file}")


def generate_avg_report(repeat_dirs, args, repeats_root, avg_eval_df=None):
    """Parse training_log.txt from every repeat and write a human-readable average report."""
    _TRAIN_NUMERIC = [
        "train_loss",
        "train_eval_rec_loss",
        "train_ad_f1",
        "val_rec_loss",
        "val_ad_f1",
    ]
    _TEST_NUMERIC = [
        "rec_loss",
        "ad_f1",
        "ad_prec",
        "ad_rec",
        "avg_delay",
        "rca_avg5",
        "rca_macro_avg5",
    ]

    all_train, all_test = [], []
    for d in repeat_dirs:
        log_path = os.path.join(d, "training_log.txt")
        if os.path.exists(log_path):
            tr, te = _parse_training_log_txt(log_path)
            all_train.extend(tr)
            all_test.extend(te)

    if not all_train and not all_test:
        print("  No training_log.txt files found — skipping text report.")
        return

    n = len(repeat_dirs)
    report_file = os.path.join(repeats_root, "repeats_avg_report.txt")

    with open(report_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f"Average Report — {n} Repeat(s)\n")
        f.write(f"Seeds : {args.seed} → {args.seed + n - 1}\n")
        f.write(f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Arguments:\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"  {k}: {v}\n")
        f.write("=" * 70 + "\n\n")

        # ---- Training rounds, per dataset ----
        if all_train:
            train_df = pd.DataFrame(all_train)
            datasets = sorted(train_df["dataset"].unique())
            for ds in datasets:
                tag = f"[{ds}] " if ds else ""
                sub = train_df[train_df["dataset"] == ds]
                avg = sub.groupby("round")[_TRAIN_NUMERIC].mean()
                f.write(f"--- {tag}Training Rounds (avg over {n} repeat(s)) ---\n\n")
                for rnd, row in avg.iterrows():
                    f.write(
                        f"{tag}Round {rnd}: "
                        f"TrainLoss={row['train_loss']:.4f} "
                        f"TrainEvalRecLoss={row['train_eval_rec_loss']:.4f} "
                        f"TrainAD_F1={row['train_ad_f1']:.4f} "
                        f"ValRecLoss={row['val_rec_loss']:.4f} "
                        f"ValAD_F1={row['val_ad_f1']:.4f}\n"
                    )
                f.write("\n")

        # ---- Per-fault-type test results (averaged across repeats) ----
        if avg_eval_df is not None and not avg_eval_df.empty:
            f.write("=" * 70 + "\n")
            f.write(f"TEST RESULTS PER FAULT TYPE (avg over {n} repeat(s))\n")
            f.write("=" * 70 + "\n")
            for client in sorted(avg_eval_df["Client"].unique()):
                sub = avg_eval_df[avg_eval_df["Client"] == client].copy()
                f.write(f"\n[{client}]\n")
                t = PrettyTable()
                t.field_names = [
                    "Fault Type",
                    "Samples",
                    "TP",
                    "FN",
                    "FP",
                    "TN",
                    "Avg Delay",
                    "Recon Loss",
                    "AC@1",
                    "AC@3",
                    "AC@5",
                    "Avg@5",
                    "RCA Entropy",
                ]
                for _, row in sub.iterrows():
                    t.add_row(
                        [
                            row["Fault Type"],
                            f"{row['Samples']:.1f}",
                            f"{row['TP']:.3f}",
                            f"{row['FN']:.3f}",
                            f"{row['FP']:.3f}",
                            f"{row['TN']:.3f}",
                            f"{row['Avg Delay']:.2f}",
                            f"{row['Recon Loss']:.4f}",
                            f"{row['AC@1']:.2f}",
                            f"{row['AC@3']:.2f}",
                            f"{row['AC@5']:.2f}",
                            f"{row['Avg@5']:.2f}",
                            (
                                f"{row['RCA Entropy']:.4f}"
                                if "RCA Entropy" in row and pd.notna(row["RCA Entropy"])
                                else "—"
                            ),
                        ]
                    )
                f.write(str(t) + "\n")
            f.write("\n")

        # ---- Test results, per dataset + overall ----
        if all_test:
            test_df = pd.DataFrame(all_test)
            datasets = sorted(test_df["dataset"].unique())
            f.write("=" * 70 + "\n")
            f.write(f"TEST RESULTS (avg over {n} repeat(s))\n")
            f.write("=" * 70 + "\n")

            def _fmt_test_line(avg, tag):
                avail = [
                    c for c in _TEST_NUMERIC if c in avg.index and pd.notna(avg[c])
                ]
                delay_str = (
                    f"  Avg_Delay={avg['avg_delay']:.2f}steps"
                    if "avg_delay" in avail
                    else ""
                )
                return (
                    f"\n{tag}TEST RESULTS\n"
                    f"  RecLoss={avg['rec_loss']:.4f}  "
                    f"AD_F1={avg['ad_f1']:.4f}  "
                    f"AD_Prec={avg['ad_prec']:.4f}  "
                    f"AD_Rec={avg['ad_rec']:.4f}"
                    f"{delay_str}  "
                    f"RCA_Avg5={avg['rca_avg5']:.4f}  "
                    f"RCA_MacroAvg5={avg['rca_macro_avg5']:.4f}  "
                )

            for ds in datasets:
                tag = f"[{ds}] " if ds else ""
                avail_cols = [c for c in _TEST_NUMERIC if c in test_df.columns]
                avg = test_df[test_df["dataset"] == ds][avail_cols].mean()
                f.write(_fmt_test_line(avg, tag))
            if len(datasets) > 1:
                avail_cols = [c for c in _TEST_NUMERIC if c in test_df.columns]
                overall = test_df[avail_cols].mean()
                f.write(_fmt_test_line(overall, "[OVERALL] "))
            f.write("\n" + "=" * 70 + "\n")

    print(f"  Averaged report → {report_file}")


def repeat_splitrca(args):
    """Run process_splitrca num_repeats times with different seeds, then average results."""
    num_repeats = args.num_repeats
    base_seed = args.seed
    ablation_config = AblationConfig.from_args(args)

    # All repeats live under one shared root folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    repeats_root = os.path.join(
        args.outbase,
        args.data_group_name,
        ablation_config.name(),
        f"{timestamp}_repeats{num_repeats}_seed{base_seed}",
    )
    os.makedirs(repeats_root, exist_ok=True)

    repeat_dirs = []
    for i in range(num_repeats):
        seed = base_seed + i if base_seed is not None else None
        if seed is not None:
            args.seed = seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)

        print(f"\n{'#'*70}")
        seed_str = f"  (seed={seed})" if seed is not None else ""
        print(f"  REPEAT {i + 1}/{num_repeats}{seed_str}")
        print(f"{'#'*70}")

        out_dir = process_splitrca(args, parent_dir=repeats_root, split_seed=base_seed)
        if out_dir is not None:
            repeat_dirs.append(out_dir)

    args.seed = base_seed  # restore

    if repeat_dirs:
        print(f"\n{'='*70}")
        print(f"Aggregating results from {len(repeat_dirs)} repeat(s)…")
        aggregate_repeat_results(repeat_dirs, repeats_root)
        avg_eval_df = aggregate_eval_details(repeat_dirs, repeats_root)
        generate_avg_report(repeat_dirs, args, repeats_root, avg_eval_df=avg_eval_df)
        print(f"{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=[
            "dummy",
            "splitrca",
            "tcn",
            "gru",
            "lstm",
            "problstm",
            "transformer",
        ],
        default="lstm",
        help="Which model to use",
    )
    parser.add_argument("--device", type=str, default="gpu", help="CPU / GPU device.")
    parser.add_argument(
        "--enable_fl",
        type=bool,
        default=False,
        help="enable federated learning;",
    )

    parser.add_argument(
        "--num_rounds", type=int, default=3, help="number of rounds to simulate;"
    )
    parser.add_argument(
        "--local_epoch", type=int, default=5, help="number of local epochs;"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="learning rate for inner solver; 0.1 was tuned for problstm's "
        "variance-clamped NLL loss and destabilizes plain MSE/Huber "
        "regression (e.g. --model lstm), causing training to collapse to a "
        "near-constant prediction.",
    )
    parser.add_argument(
        "--hidden", type=int, default=64, help="Number of hidden units."
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size.")

    parser.add_argument("--seed", help="seed for randomness;", type=int, default=123)
    parser.add_argument(
        "--num_repeats",
        help="Number of times to repeat the experiment with different seeds (seed, seed+1, …).",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--datapath",
        type=Path,
        default="data",
        help="The input path of data.",
    )
    parser.add_argument(
        "--outbase", type=str, default="outputs", help="The base path for outputting."
    )
    parser.add_argument(
        "--processed_dir",
        type=str,
        default="processed_data",
        help="The base path for saving preprocessed data.",
    )
    parser.add_argument("--repeat", help="index of repeating;", type=int, default=None)
    parser.add_argument(
        "--data_group",
        nargs="+",
        help="specify the group of datasets",
        type=str,
        default=["RE2-TT"],
    )
    parser.add_argument(
        "--window_size", help="Window size for historical graphs", type=int, default=200
    )
    parser.add_argument(
        "--normalization_window_size",
        help="Window size for historical graphs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--normalization",
        choices=["rolling", "minmax", "zscore"],
        default="minmax",
        help=(
            "Normalization strategy: 'rolling' = sliding-window z-score; "
            "'minmax' = per-experiment global min-max scaling to [0, 1]."
            "'zscore' = per-experiment global zscore scaling to [0, 1]. based on pre fault statistics"
        ),
    )
    parser.add_argument(
        "--input_freq",
        help="Input frequency for preprocessing",
        type=str,
        default="1s",
    )
    parser.add_argument(
        "--split_ratio", help="Split ratio for train dataset", type=float, default=0.4
    )
    parser.add_argument(
        "--use_logs", help="include logs in input", type=bool, default=True
    )
    parser.add_argument(
        "--use_metrics", help="include metrics in input", type=bool, default=True
    )
    parser.add_argument(
        "--use_traces", help="include traces in input", type=bool, default=True
    )

    parser.add_argument("--from_cache", help="use cached data", type=bool, default=True)
    parser.add_argument(
        "--ad_window",
        help="Rolling history window for signal anomaly detection",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--entropy_drop_thresh",
        help="Entropy collapse threshold",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--mean_elev_thresh", help="Mean elevation threshold", type=float, default=2.0
    )
    parser.add_argument(
        "--std_elev_thresh", help="Std expansion threshold", type=float, default=2.0
    )
    parser.add_argument(
        "--rca_lookback",
        help="Number of steps before the first detected anomaly"
        "to include in RCA loss accumulation (0 = start exactly at detection)",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--rca_use_gt_anomaly",
        action="store_true",
        default=False,
        help="Use ground-truth fault labels to trigger RCA instead of the predicted anomaly alarm. "
        "AD metrics are still computed from predictions; only the RCA loss accumulation window changes.",
    )
    parser.add_argument(
        "--pagerank_alpha",
        help="Teleport probability for PageRank ranking.",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--ablation_config",
        type=str,
        default=None,
        help="Path to a JSON file containing ablation switches.",
    )
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--use_floor_removal", type=str2bool, default=None)
    parser.add_argument("--use_confidence_weighting", type=str2bool, default=None)
    parser.add_argument("--use_pagerank", type=str2bool, default=None)
    parser.add_argument("--num_probe_channels", type=int, choices=[1, 4], default=None)
    parser.add_argument(
        "--disabled_signals",
        nargs="*",
        choices=SIGNAL_KEYS,
        default=None,
        help="Golden signals to exclude from AD and RCA.",
    )
    parser.add_argument("--use_entropy_trigger", type=str2bool, default=None)
    parser.add_argument("--use_std_trigger", type=str2bool, default=None)
    parser.add_argument("--use_mean_trigger", type=str2bool, default=None)
    parser.add_argument(
        "--ad_mode",
        choices=["geometry", "percentile"],
        default=None,
    )
    parser.add_argument(
        "--signal_vote_threshold",
        type=int,
        default=None,
        help="Number of enabled golden signals that must fire for a system anomaly.",
    )
    parser.add_argument("--signal_vote_window", type=int, default=None)
    parser.add_argument(
        "--per_signal_trigger_threshold",
        type=int,
        default=None,
        help="Number of geometry triggers required for a per-signal flag.",
    )
    parser.add_argument(
        "--no_pagerank",
        action="store_true",
        default=True,
        help="Disable PageRank and rank nodes by raw anomaly score only.",
    )
    parser.add_argument(
        "--save_weights",
        action="store_true",
        help="Save the best weights based on validation F1.",
        default=False,
    )
    parser.add_argument(
        "--eval_train",
        action="store_true",
        default=True,
        help="Run full RCA evaluation on the training split each round. "
        "When disabled (default), only the training reconstruction loss is reported.",
    )
    parser.add_argument(
        "--save_pickles",
        action="store_true",
        default=True,
        help="Save optional diagnostic pickle artifacts such as node loss maps.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        default=False,
        help="After training, load best weights and evaluate on the test split.",
    )
    parser.add_argument(
        "--load_weights",
        type=str,
        default=None,
        help="Path to weights file to load. If provided, skips training.",
    )
    # ---- TCN-specific hyper-parameters (only used when --model tcn) ----------
    parser.add_argument(
        "--tcn_levels",
        type=int,
        default=3,
        help="Number of TCN residual blocks (dilation doubles each level).",
    )
    parser.add_argument(
        "--tcn_kernel",
        type=int,
        default=3,
        help="Kernel size for causal convolutions in TCN blocks.",
    )
    parser.add_argument(
        "--tcn_dropout",
        type=float,
        default=0.1,
        help="Dropout probability inside TCN causal conv layers.",
    )
    parser.add_argument(
        "--gru_layers",
        type=int,
        default=1,
        help="Number of layers in GRU.",
    )
    parser.add_argument(
        "--gru_dropout",
        type=float,
        default=0.1,
        help="Dropout probability for GRU (only applied if gru_layers > 1).",
    )
    parser.add_argument(
        "--lstm_layers",
        type=int,
        default=1,
        help="Number of layers in the LSTM (used by both --model lstm and --model problstm).",
    )
    parser.add_argument(
        "--lstm_dropout",
        type=float,
        default=0.1,
        help="Dropout probability for the LSTM (used by both --model lstm and --model problstm).",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="L2 weight decay (Adam) applied to every per-node optimizer.",
    )
    parser.add_argument(
        "--lr_factor",
        type=float,
        default=0.5,
        help="Factor by which each per-node LR is reduced on plateau (ReduceLROnPlateau).",
    )
    parser.add_argument(
        "--lr_patience",
        type=int,
        default=3,
        help="Number of local epochs with no train-loss improvement before reducing a node's LR.",
    )
    parser.add_argument(
        "--transformer_layers",
        type=int,
        default=1,
        help="Number of layers in Transformer.",
    )
    parser.add_argument(
        "--transformer_nhead",
        type=int,
        default=4,
        help="Number of attention heads in Transformer.",
    )
    parser.add_argument(
        "--transformer_dropout",
        type=float,
        default=0.1,
        help="Dropout for Transformer.",
    )
    try:
        args = parser.parse_args()
    except IOError as msg:
        parser.error(str(msg))

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if isinstance(args.data_group, list):
        args.data_group_name = "_".join(args.data_group)
    else:
        args.data_group_name = args.data_group

    outpath = os.path.join(args.outbase, args.data_group_name)
    Path(outpath).mkdir(parents=True, exist_ok=True)
    print(f"Output Path: {outpath}")
    if args.repeat is not None:
        Path(os.path.join(outpath, "repeats")).mkdir(parents=True, exist_ok=True)

    repeat_splitrca(args)
