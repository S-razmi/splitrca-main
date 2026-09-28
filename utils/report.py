from datetime import datetime
import pandas as pd
import re
from prettytable import PrettyTable
import os

_TEST_COLS = [
    "round",
    "experiment",
    "test_rec_loss",
    "test_ad_f1",
    "test_ad_prec",
    "test_ad_rec",
    "test_macro_avg5",
    "test_trig_avg5",
    "test_det_rate",
    "test_fa_rate",
    "test_avg_delay",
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
    r"TrainAD_F1=(?P<train_ad_f1>[0-9.eE+\-]+)\s+"
    r"ValRecLoss=(?P<val_rec_loss>[0-9.eE+\-]+)\s+"
    r"ValAD_F1=(?P<val_ad_f1>[0-9.eE+\-]+)"
    r"(?:\s+ValDet=(?P<val_det_rate>[0-9.eE+\-]+)\s+ValFA=(?P<val_fa_rate>[0-9.eE+\-]+)"
    r"\s+ValAvg5=(?P<val_avg5>[0-9.eE+\-]+)\s+ValTrigAvg5=(?P<val_trig_avg5>[0-9.eE+\-]+))?"
)
_TEST_HEADER_RE = re.compile(r"(?:\[(?P<dataset>[^\]]+)\]\s+)?TEST RESULTS")
_TEST_VALUES_RE = re.compile(
    r"RecLoss=(?P<rec_loss>[0-9.eE+\-]+)\s+"
    r"AD_F1=(?P<ad_f1>[0-9.eE+\-]+)\s+"
    r"AD_Prec=(?P<ad_prec>[0-9.eE+\-]+)\s+"
    r"AD_Rec=(?P<ad_rec>[0-9.eE+\-]+)\s+"
    r"(?:Det=(?P<det_rate>[0-9.eE+\-]+)\s+FA=(?P<fa_rate>[0-9.eE+\-]+)\s+)?"
    r"(?:Avg_Delay=(?P<avg_delay>[0-9.eE+\-]+)steps\s+\([^)]*\)\s+)?"
    r"RCA_Avg5=(?P<rca_macro_avg5>[0-9.eE+\-]+)\s*"
    r"(?:Trig_Avg5=(?P<trig_avg5>[0-9.eE+\-]+))?"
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
                row = {
                    "dataset": g.get("dataset") or "",
                    "round": int(g["round"]),
                    "train_loss": float(g["train_loss"]),
                    "train_ad_f1": float(g["train_ad_f1"]),
                    "val_rec_loss": float(g["val_rec_loss"]),
                    "val_ad_f1": float(g["val_ad_f1"]),
                }
                for key in ("val_det_rate", "val_fa_rate", "val_avg5", "val_trig_avg5"):
                    if g.get(key) is not None:
                        row[key] = float(g[key])
                train_rows.append(row)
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
                        "rca_macro_avg5": float(g["rca_macro_avg5"]),
                    }
                    for key in ("avg_delay", "det_rate", "fa_rate", "trig_avg5"):
                        if g.get(key) is not None:
                            row_dict[key] = float(g[key])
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
    "MCC",
    "F1",
    "Prec",
    "Rec",
    "Det Rate",
    "FA Rate",
    "Avg Delay",
    "Recon Loss",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "AC@1 trig",
    "AC@3 trig",
    "AC@5 trig",
    "Avg@5 trig",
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
        "train_ad_f1",
        "val_rec_loss",
        "val_ad_f1",
        "val_det_rate",
        "val_fa_rate",
        "val_avg5",
        "val_trig_avg5",
    ]
    _TEST_NUMERIC = [
        "rec_loss",
        "ad_f1",
        "ad_prec",
        "ad_rec",
        "det_rate",
        "fa_rate",
        "avg_delay",
        "rca_macro_avg5",
        "trig_avg5",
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
        if args.cross_validation:
            from preprocess.misc import CV_NUM_PARTITIONS

            f.write(
                f"Average Report — {n} Run(s) = {args.num_repeats} Repeat(s) × "
                f"{CV_NUM_PARTITIONS} Cross-Validation Fold(s)\n"
            )
        else:
            f.write(f"Average Report — {n} Repeat(s)\n")
        f.write(f"Seeds : {args.seed} → {args.seed + args.num_repeats - 1}\n")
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
                cols = [c for c in _TRAIN_NUMERIC if c in sub.columns]
                avg = sub.groupby("round")[cols].mean()
                f.write(f"--- {tag}Training Rounds (avg over {n} run(s)) ---\n\n")
                for rnd, row in avg.iterrows():
                    line = (
                        f"{tag}Round {rnd}: "
                        f"TrainLoss={row['train_loss']:.4f} "
                        f"TrainAD_F1={row['train_ad_f1']:.4f} "
                        f"ValRecLoss={row['val_rec_loss']:.4f} "
                        f"ValAD_F1={row['val_ad_f1']:.4f}"
                    )
                    for key, label in (
                        ("val_det_rate", "ValDet"),
                        ("val_fa_rate", "ValFA"),
                        ("val_avg5", "ValAvg5"),
                        ("val_trig_avg5", "ValTrigAvg5"),
                    ):
                        if key in row and pd.notna(row[key]):
                            line += f" {label}={row[key]:.4f}"
                    f.write(line + "\n")
                f.write("\n")

        # ---- Per-fault-type test results (averaged across repeats) ----
        if avg_eval_df is not None and not avg_eval_df.empty:
            f.write("=" * 70 + "\n")
            f.write(f"TEST RESULTS PER FAULT TYPE (avg over {n} run(s))\n")
            f.write("=" * 70 + "\n")
            for client in sorted(avg_eval_df["Client"].unique()):
                sub = avg_eval_df[avg_eval_df["Client"] == client].copy()
                f.write(f"\n[{client}]\n")
                cols = [
                    c
                    for c in _EVAL_DETAIL_NUMERIC
                    if c in sub.columns and c not in ("Train #", "Train Loss")
                ]
                t = PrettyTable()
                t.field_names = ["Fault Type"] + cols
                for _, row in sub.iterrows():
                    cells = [row["Fault Type"]]
                    for c in cols:
                        v = row[c]
                        if pd.isna(v):
                            cells.append("—")
                        elif c == "Samples":
                            cells.append(f"{v:.1f}")
                        elif c in ("TP", "FN", "FP", "TN"):
                            cells.append(f"{v:.1f}")
                        else:
                            cells.append(f"{v:.3f}")
                    t.add_row(cells)
                f.write(str(t) + "\n")
            f.write("\n")

        # ---- Test results, per dataset + overall ----
        if all_test:
            test_df = pd.DataFrame(all_test)
            datasets = sorted(test_df["dataset"].unique())
            f.write("=" * 70 + "\n")
            f.write(f"TEST RESULTS (avg over {n} run(s))\n")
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
                det_str = (
                    f"  Det={avg['det_rate']:.4f}  FA={avg['fa_rate']:.4f}"
                    if "det_rate" in avail and "fa_rate" in avail
                    else ""
                )
                trig_str = (
                    f"  Trig_Avg5={avg['trig_avg5']:.4f}" if "trig_avg5" in avail else ""
                )
                return (
                    f"\n{tag}TEST RESULTS\n"
                    f"  RecLoss={avg['rec_loss']:.4f}  "
                    f"AD_F1={avg['ad_f1']:.4f}  "
                    f"AD_Prec={avg['ad_prec']:.4f}  "
                    f"AD_Rec={avg['ad_rec']:.4f}"
                    f"{det_str}"
                    f"{delay_str}  "
                    f"RCA_Avg5={avg['rca_macro_avg5']:.4f}"
                    f"{trig_str}  "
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
