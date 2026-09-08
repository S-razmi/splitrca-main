import pandas as pd
import os
import resource
import time
from datetime import datetime
import numpy as np
import torch
from pathlib import Path

from model.ablation import AblationConfig
from utils.utils import freq_to_seconds


def _estimate_communication_cost(clients, rounds: int, args) -> int:
    """Approximate FL bytes exchanged for model sync/aggregation."""
    if not getattr(args, "enable_fl", False):
        return 0
    total_param_bytes = 0
    for client in clients:
        for model in client.node_models.values():
            total_param_bytes += sum(
                p.numel() * p.element_size() for p in model.parameters()
            )
    # One upload and one download per round.
    return int(total_param_bytes * max(1, rounds) * 2)


_SCORE_KEYS = (
    "ad_f1_score",
    "ad_prec_score",
    "ad_rec_score",
    "avg_delay_steps",
    "det_rate",
    "fa_rate",
    "rca_macro_avg5",
    "trig_macro_avg5",
)


def _with_nan_scores(recon_results: dict) -> dict:
    """Pad a reconstruction_loss() result with NaN for every detection/RCA
    metric so the per-round bookkeeping below stays uniform. NaN (not 0)
    so the logs/CSVs cannot be mistaken for real scores."""
    out = dict(recon_results)
    for key in _SCORE_KEYS:
        out[key] = float("nan")
    out["rca_acc"] = [float("nan")] * 4
    out["trig_acc"] = [float("nan")] * 4
    return out


def run_env(
    clients,
    server,
    COMMUNICATION_ROUNDS,
    local_epoch,
    args,
    frac=1.0,
    out_dir=None,
    dataset=None,
):
    """
    Federated learning loop for splitrca.
    Aggregates:
      1. Shared Weights (Public Encoder + Decoder)
      2. Fault Prototypes (Codebook)
    Reports:
      1. Reconstruction Loss (MSE)
      2. Anomaly Detection Metrics (Precision, Recall, F1)
    """

    # 1. Setup Logging
    run_start = time.perf_counter()
    ablation_config = AblationConfig.from_args(args)
    if args.eval_mode not in ("full", "recon"):
        raise ValueError(f"eval_mode must be 'full' or 'recon', got {args.eval_mode!r}")
    # 'recon': per-round evaluation computes only the reconstruction loss
    # (inference without detection/RCA); the final best-weights evaluation
    # and the test evaluation still run the full pipeline once.
    recon_only = args.eval_mode == "recon"
    if out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = f"outputs/{args.data_group_name}/{timestamp}_seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)
    ablation_config.save(out_dir)

    ds_tag = f"[{dataset}] " if dataset else ""
    log_file = f"{out_dir}/training_log.txt"
    log_csv = f"{out_dir}/training_log.csv"
    eval_csv = f"{out_dir}/evaluation_details.csv"
    test_summary_csv = f"{out_dir}/test_summary.csv"
    fingerprints_file = f"{out_dir}/fault_fingerprints.pkl"
    csv_file = f"{out_dir}/results.csv"
    report_file = f"{out_dir}/training_report.txt"

    # --- Write split-sample report for this dataset ---
    # Each client carries the split_report produced by prepare_datasets.
    for client in clients:
        split_report = getattr(client, "split_report", None)
        if split_report:
            ds_label = f"Dataset: {client.name}"
            with open(report_file, "a") as rf:
                rf.write(f"\n{ds_label}\n")
                rf.write(split_report + "\n")

    # Write args + datetime header (only once, on first open)
    header_written = os.path.exists(log_file)
    with open(log_file, "a") as f:
        if not header_written:
            f.write("=" * 70 + "\n")
            f.write(
                f"Experiment started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            f.write("Arguments:\n")
            args_dict = vars(args)
            for k, v in sorted(args_dict.items()):
                f.write(f"  {k}: {v}\n")
            f.write("=" * 70 + "\n\n")
        f.write(
            f"--- {ds_tag}splitrca Training — Rounds: {COMMUNICATION_ROUNDS}, Epochs: {local_epoch} ---\n\n"
        )

    # Initial Sync: Send initialized global weights to all clients
    if args.enable_fl:
        for client in clients:
            server.sync_to_client(client)

    if args.load_weights:
        print(f"Loading weights from {args.load_weights}...")
        try:
            _load_weights_dir = Path(args.load_weights) / "weights"
            if _load_weights_dir.exists():
                # Per-node format: one .pt file per node inside weights/
                loaded_node_weights = {}
                for pt_file in sorted(_load_weights_dir.glob("*.pt")):
                    node_name = pt_file.stem
                    loaded_node_weights[node_name] = torch.load(
                        pt_file, map_location=args.device
                    )
                for client in clients:
                    client.set_public_weights(loaded_node_weights)
                print(
                    f"Successfully loaded per-node weights ({len(loaded_node_weights)} nodes)."
                )
            else:
                # Legacy single-file format
                path = Path(args.load_weights) / f"best_weights_{dataset}.pt"
                saved_weights = torch.load(path, map_location=args.device)
                if "aggregated_node_weights" in saved_weights:
                    for client in clients:
                        client.set_public_weights(
                            saved_weights["aggregated_node_weights"]
                        )
                else:
                    for client in clients:
                        if client.id in saved_weights:
                            client.set_public_weights(saved_weights[client.id])
                print("Successfully loaded weights (legacy format).")
        except Exception as e:
            print(f"Failed to load weights: {e}")
            return
        COMMUNICATION_ROUNDS = 1

    # Per-node best weights tracked independently by reconstruction error.
    # best_node_recon: {node_name -> best val recon error seen so far}
    # _best_node_weights: {node_name -> state_dict}  (in-memory, always authoritative)
    # On disk (when save_weights=True): {out_dir}/weights/{node_name}.pt
    best_node_recon: dict = {}
    _best_node_weights: dict = {}
    _weights_dir = os.path.join(out_dir, "weights") if out_dir else None

    # -----------------------------------------------------------
    # Main Communication Loop
    # -----------------------------------------------------------
    for round_idx in range(1, COMMUNICATION_ROUNDS + 1):
        print(f"\n--- Global Round {round_idx}/{COMMUNICATION_ROUNDS} ---")

        # -------------------------------
        # 1. Client Selection
        # -------------------------------
        if frac >= 1.0:
            selected_clients = clients
        else:
            selected_clients = server.randomSample_clients(clients, frac)
        # -------------------------------
        # 2. Local Training
        # -------------------------------

        if not args.load_weights:
            for client in selected_clients:
                # Train
                client.train(local_epoch)

        # -------------------------------
        # 3. Server Aggregation
        # -------------------------------
        # A. Aggregate Weights (Weighted Average)
        if args.enable_fl and not args.load_weights:
            server.aggregate_weights(selected_clients, weighted=True)

        # -------------------------------
        # 4. Broadcast Updates
        # -------------------------------
        if args.enable_fl and not args.load_weights:
            for client in clients:
                server.sync_to_client(client)

        # -------------------------------
        # 5. Evaluation & Reporting
        # -------------------------------
        # We evaluate every round (or every K rounds)
        if round_idx % 1 == 0:
            print(f"\n[Round {round_idx}] Evaluation:")

            # Metrics Storage
            metrics = {
                "ids": [],
                "sizes": [],
                "train_loss": [],
                "val_rec_loss": [],
                "val_ad_f1_score": [],
                "val_ad_prec_score": [],
                "val_ad_rec_score": [],
                "val_avg_delay": [],
                "val_macro_avg_5": [],
                "val_trig_avg_5": [],
                "val_det_rate": [],
                "val_fa_rate": [],
                "train_ad_f1_score": [],
                "train_ad_prec_score": [],
                "train_ad_rec_score": [],
                "train_avg_delay": [],
                "train_macro_avg_5": [],
                "train_trig_avg_5": [],
            }

            all_round_fingerprints = (
                {} if getattr(args, "save_pickles", False) else None
            )

            _round_node_recon: dict = {}  # {client_name: {node_name: float}}

            for client in clients:
                # A. Get Training Loss (from last step of local training)
                # Handle case where client wasn't selected this round (use last known)
                if len(client.train_stats["trainLosses"]) > 0:
                    train_loss = client.train_stats["trainLosses"][-1]
                else:
                    train_loss = 0.0

                if recon_only:
                    # Model-selection mode: run the node models once, keep the
                    # pre-fault reconstruction error, skip detection and RCA.
                    eval_results = _with_nan_scores(
                        client.reconstruction_loss(loader_name="val")
                    )
                else:
                    eval_results = client.evaluate(
                        loader_name="val",
                        log_file=log_file,
                        csv_file=eval_csv,
                        save_dir=out_dir,
                    )
                _round_node_recon[client.name] = eval_results.get(
                    "per_node_val_loss", {}
                )

                if getattr(args, "eval_train", False):
                    if recon_only:
                        train_eval_results = _with_nan_scores(
                            client.reconstruction_loss(loader_name="train_eval")
                        )
                    else:
                        train_eval_results = client.evaluate(
                            loader_name="train_eval",
                            log_file=log_file,
                            csv_file=eval_csv,
                            save_dir=out_dir,
                        )
                else:
                    train_eval_results = None

                if all_round_fingerprints is not None:
                    client_fps = eval_results.get("fingerprints", {})
                    for ftype, fp_tensor in client_fps.items():
                        all_round_fingerprints[(client.name, ftype)] = fp_tensor

                # Collect Data
                metrics["ids"].append(client.id)
                metrics["sizes"].append(client.train_size)
                metrics["train_loss"].append(train_loss)
                metrics["val_rec_loss"].append(eval_results["val_rec_loss"])
                metrics["val_ad_f1_score"].append(eval_results["ad_f1_score"])
                metrics["val_ad_prec_score"].append(eval_results["ad_prec_score"])
                metrics["val_ad_rec_score"].append(eval_results["ad_rec_score"])
                metrics["val_avg_delay"].append(eval_results["avg_delay_steps"])
                metrics["val_macro_avg_5"].append(eval_results["rca_macro_avg5"])
                metrics["val_trig_avg_5"].append(eval_results["trig_macro_avg5"])
                metrics["val_det_rate"].append(eval_results["det_rate"])
                metrics["val_fa_rate"].append(eval_results["fa_rate"])

                metrics["train_ad_f1_score"].append(
                    train_eval_results["ad_f1_score"] if train_eval_results else 0.0
                )
                metrics["train_ad_prec_score"].append(
                    train_eval_results["ad_prec_score"] if train_eval_results else 0.0
                )
                metrics["train_ad_rec_score"].append(
                    train_eval_results["ad_rec_score"] if train_eval_results else 0.0
                )
                metrics["train_avg_delay"].append(
                    train_eval_results["avg_delay_steps"] if train_eval_results else 0.0
                )
                metrics["train_macro_avg_5"].append(
                    train_eval_results["rca_macro_avg5"] if train_eval_results else 0.0
                )
                metrics["train_trig_avg_5"].append(
                    train_eval_results["trig_macro_avg5"] if train_eval_results else 0.0
                )

                _freq_s = freq_to_seconds(args.input_freq)
                if recon_only:
                    _client_log = (
                        f"  Client {client.id} ({client.name}): Size {client.train_size} "
                        f"Train Loss: {train_loss:.4f} | Val Recon: {eval_results['val_rec_loss']:.4f}"
                        + (
                            f" | Train Recon: {train_eval_results['val_rec_loss']:.4f}"
                            if train_eval_results is not None
                            else ""
                        )
                    )
                    print(_client_log)
                    _val_delay_s = float("nan")
                else:
                    _val_delay_s = eval_results["avg_delay_steps"] * _freq_s
                _client_log = (
                    f"  Client {client.id} ({client.name}): Size {client.train_size} "
                    f"Train Loss: {train_loss:.4f}\n"
                    f"    Val   | Recon: {eval_results['val_rec_loss']:.4f} | AD F1: {eval_results['ad_f1_score']:.4f} (Prec: {eval_results['ad_prec_score']:.4f}, Rec: {eval_results['ad_rec_score']:.4f}) | Delay: {eval_results['avg_delay_steps']:.1f} steps ({_val_delay_s:.0f}s) | RCA AC@1 {eval_results['rca_acc'][0]:.2f} Avg@5 {eval_results['rca_macro_avg5']:.2f} | Trig Avg@5 {eval_results['trig_macro_avg5']:.2f} | Det {eval_results['det_rate']:.2f} FA {eval_results['fa_rate']:.3f}"
                )
                if train_eval_results is not None and not recon_only:
                    _trn_delay_s = train_eval_results["avg_delay_steps"] * _freq_s
                    _client_log += f"\n    Train | Recon: {train_eval_results['val_rec_loss']:.4f} | AD F1: {train_eval_results['ad_f1_score']:.4f} (Prec: {train_eval_results['ad_prec_score']:.4f}, Rec: {train_eval_results['ad_rec_score']:.4f}) | Delay: {train_eval_results['avg_delay_steps']:.1f} steps ({_trn_delay_s:.0f}s) | RCA AC@1 {train_eval_results['rca_acc'][0]:.2f} Avg@5 {train_eval_results['rca_macro_avg5']:.2f} | Trig Avg@5 {train_eval_results['trig_macro_avg5']:.2f} | Det {train_eval_results['det_rate']:.2f} FA {train_eval_results['fa_rate']:.3f}"
                if not recon_only:
                    print(_client_log)

            total_samples = sum(metrics["sizes"])

            def weighted_avg(key):
                if not metrics[key] or total_samples == 0:
                    return 0.0
                return (
                    sum(v * s for v, s in zip(metrics[key], metrics["sizes"]))
                    / total_samples
                )

            _freq_s = freq_to_seconds(args.input_freq)
            w_train_loss = weighted_avg("train_loss")
            w_val_rec_loss = weighted_avg("val_rec_loss")
            w_val_ad_f1 = weighted_avg("val_ad_f1_score")
            w_val_ad_prec = weighted_avg("val_ad_prec_score")
            w_val_ad_rec = weighted_avg("val_ad_rec_score")
            w_val_avg_delay = weighted_avg("val_avg_delay")
            w_val_macro_avg_5 = weighted_avg("val_macro_avg_5")
            w_val_trig_avg_5 = weighted_avg("val_trig_avg_5")
            w_val_det_rate = weighted_avg("val_det_rate")
            w_val_fa_rate = weighted_avg("val_fa_rate")

            w_train_ad_f1 = weighted_avg("train_ad_f1_score")
            w_train_ad_prec = weighted_avg("train_ad_prec_score")
            w_train_ad_rec = weighted_avg("train_ad_rec_score")
            w_train_avg_delay = weighted_avg("train_avg_delay")
            w_train_macro_avg_5 = weighted_avg("train_macro_avg_5")
            w_train_trig_avg_5 = weighted_avg("train_trig_avg_5")

            _eval_train_enabled = getattr(args, "eval_train", False)
            print("-" * 75)
            print(f"Global Round {round_idx} Summary | Total Samples: {total_samples}")
            print(
                f"Reconstruction Loss: Train = {w_train_loss:.4f} | Val = {w_val_rec_loss:.4f}"
            )
            if recon_only:
                print("Evaluation mode: recon — detection/RCA skipped this round")
            else:
                print(
                    f"Anomaly Detection Val  : F1={w_val_ad_f1:.4f} (Prec={w_val_ad_prec:.4f}, Rec={w_val_ad_rec:.4f}) | Avg Delay={w_val_avg_delay:.1f} steps ({w_val_avg_delay * _freq_s:.0f}s)"
                )
                if _eval_train_enabled:
                    print(
                        f"Anomaly Detection Train: F1={w_train_ad_f1:.4f} (Prec={w_train_ad_prec:.4f}, Rec={w_train_ad_rec:.4f}) | Avg Delay={w_train_avg_delay:.1f} steps ({w_train_avg_delay * _freq_s:.0f}s)"
                    )
                print(
                    f"Anomaly Detection Val  : Det Rate={w_val_det_rate:.3f} | Pre-fault FA Rate={w_val_fa_rate:.3f}"
                )
                print(
                    f"RCA Val  : Avg@5={w_val_macro_avg_5:.4f} | Triggered Avg@5={w_val_trig_avg_5:.4f}"
                )
                if _eval_train_enabled:
                    print(
                        f"RCA Train: Avg@5={w_train_macro_avg_5:.4f} | Triggered Avg@5={w_train_trig_avg_5:.4f}"
                    )
            print("-" * 75)

            # ----------------------------------------------------
            # Log to File
            # ----------------------------------------------------
            log_msg = (
                f"{ds_tag}Round {round_idx}: "
                f"TrainLoss={w_train_loss:.4f} "
                f"TrainAD_F1={w_train_ad_f1:.4f} "
                f"ValRecLoss={w_val_rec_loss:.4f} "
                f"ValAD_F1={w_val_ad_f1:.4f} "
                f"ValDet={w_val_det_rate:.4f} "
                f"ValFA={w_val_fa_rate:.4f} "
                f"ValAvg5={w_val_macro_avg_5:.4f} "
                f"ValTrigAvg5={w_val_trig_avg_5:.4f}\n"
            )

            with open(log_file, "a") as f:
                f.write(log_msg)

            # Global summary to CSV
            summary_data = {
                "round": [round_idx],
                "train_loss": [w_train_loss],
                "val_rec_loss": [w_val_rec_loss],
                "val_ad_f1": [w_val_ad_f1],
                "val_det_rate": [w_val_det_rate],
                "val_fa_rate": [w_val_fa_rate],
                "val_avg5": [w_val_macro_avg_5],
                "val_trig_avg5": [w_val_trig_avg_5],
            }
            if _eval_train_enabled:
                summary_data["train_ad_f1"] = [w_train_ad_f1]
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_csv(
                log_csv, mode="a", header=not os.path.exists(log_csv), index=False
            )

            if all_round_fingerprints:
                import pickle

                if os.path.exists(fingerprints_file):
                    with open(fingerprints_file, "rb") as f:
                        master_fps = pickle.load(f)
                else:
                    master_fps = {}
                master_fps[round_idx] = all_round_fingerprints
                with open(fingerprints_file, "wb") as f:
                    pickle.dump(master_fps, f)

            # Optional: Save breakdown to CSV
            df = pd.DataFrame(metrics)
            df["round"] = round_idx
            # Reorder columns for readability if desired
            cols = list(metrics.keys())
            cols.insert(0, "round")
            df = df[cols]

            df.to_csv(
                csv_file, mode="a", header=not os.path.exists(csv_file), index=False
            )

            # ----------------------------------------------------
            # Track Best Weights per Node (by reconstruction error)
            # Each node's weights are saved independently when its
            # validation reconstruction error improves vs. its own history.
            # ----------------------------------------------------
            if not getattr(args, "load_weights", ""):
                # Aggregate per-node recon across clients (average)
                _node_recon_agg: dict = {}
                for _client_node_recon in _round_node_recon.values():
                    for _node_name, _recon in _client_node_recon.items():
                        if _node_name not in _node_recon_agg:
                            _node_recon_agg[_node_name] = []
                        _node_recon_agg[_node_name].append(_recon)

                _improved_nodes = []
                for _node_name, _recon_list in _node_recon_agg.items():
                    _valid = [r for r in _recon_list if r < float("inf")]
                    if not _valid:
                        continue
                    _avg_recon = float(np.mean(_valid))
                    if _avg_recon < best_node_recon.get(_node_name, float("inf")):
                        best_node_recon[_node_name] = _avg_recon
                        # Retrieve current state_dict for this node
                        _sd = None
                        if (
                            args.enable_fl
                            and hasattr(server, "aggregated_node_weights")
                            and _node_name in server.aggregated_node_weights
                        ):
                            _sd = server.aggregated_node_weights[_node_name]
                        else:
                            for _c in clients:
                                if _node_name in _c.node_models:
                                    _sd = _c.node_models[_node_name].state_dict()
                                    break
                        if _sd is not None:
                            _best_node_weights[_node_name] = {
                                p: t.cpu().clone() for p, t in _sd.items()
                            }
                            _improved_nodes.append(f"{_node_name}({_avg_recon:.4f})")
                            if getattr(args, "save_weights", False) and _weights_dir:
                                os.makedirs(_weights_dir, exist_ok=True)
                                torch.save(
                                    _best_node_weights[_node_name],
                                    os.path.join(_weights_dir, f"{_node_name}.pt"),
                                )
                if _improved_nodes:
                    _summary = ", ".join(_improved_nodes[:5])
                    _ellipsis = "..." if len(_improved_nodes) > 5 else ""
                    print(
                        f"  Best weights updated for {len(_improved_nodes)} node(s): {_summary}{_ellipsis}"
                        + (
                            f" → {_weights_dir}/"
                            if getattr(args, "save_weights", False) and _weights_dir
                            else ""
                        )
                    )

    # -----------------------------------------------------------
    # Post-Training: Final Train/Val Evaluation with Best Weights
    # -----------------------------------------------------------
    # The per-round val/train_eval calls above (and the node_loss_map files
    # they write) use each round's in-progress weights, not the best ones —
    # re-run both here against the restored best weights so the final
    # reported metrics and node_loss_map_*.h5 files reflect the checkpoint
    # that's actually kept, not just whatever the last round happened to be.

    # Restore best weights — always from the in-memory snapshot so that
    # parallel SLURM jobs cannot interfere via a shared checkpoint file.
    if _best_node_weights and not getattr(args, "load_weights", ""):
        print(
            f"\nRestoring best per-node weights from memory for final evaluation ({len(_best_node_weights)} nodes)..."
        )
        try:
            for client in clients:
                client.set_public_weights(_best_node_weights)
            print("Best per-node weights restored successfully.")
        except Exception as e:
            print(f"Warning: failed to restore best weights: {e}")

    print(f"\n{'='*75}")
    print(f"{ds_tag}FINAL EVALUATION (best weights)")
    print(f"{'='*75}")

    _eval_train_enabled = getattr(args, "eval_train", False)
    final_metrics = {
        "ids": [],
        "sizes": [],
        "val_rec_loss": [],
        "val_ad_f1_score": [],
        "val_ad_prec_score": [],
        "val_ad_rec_score": [],
        "val_avg_delay": [],
        "val_macro_avg_5": [],
        "val_trig_avg_5": [],
        "val_det_rate": [],
        "val_fa_rate": [],
        "train_ad_f1_score": [],
        "train_ad_prec_score": [],
        "train_ad_rec_score": [],
        "train_avg_delay": [],
        "train_macro_avg_5": [],
        "train_trig_avg_5": [],
    }

    for client in clients:
        val_results = client.evaluate(
            loader_name="val",
            log_file=log_file,
            csv_file=eval_csv,
            save_dir=out_dir,
        )
        final_metrics["ids"].append(client.id)
        final_metrics["sizes"].append(client.train_size)
        final_metrics["val_rec_loss"].append(val_results["val_rec_loss"])
        final_metrics["val_ad_f1_score"].append(val_results["ad_f1_score"])
        final_metrics["val_ad_prec_score"].append(val_results["ad_prec_score"])
        final_metrics["val_ad_rec_score"].append(val_results["ad_rec_score"])
        final_metrics["val_avg_delay"].append(val_results["avg_delay_steps"])
        final_metrics["val_macro_avg_5"].append(val_results["rca_macro_avg5"])
        final_metrics["val_trig_avg_5"].append(val_results["trig_macro_avg5"])
        final_metrics["val_det_rate"].append(val_results["det_rate"])
        final_metrics["val_fa_rate"].append(val_results["fa_rate"])

        if _eval_train_enabled:
            train_eval_results = client.evaluate(
                loader_name="train_eval",
                log_file=log_file,
                csv_file=eval_csv,
                save_dir=out_dir,
            )
        else:
            train_eval_results = None

        final_metrics["train_ad_f1_score"].append(
            train_eval_results["ad_f1_score"] if train_eval_results else 0.0
        )
        final_metrics["train_ad_prec_score"].append(
            train_eval_results["ad_prec_score"] if train_eval_results else 0.0
        )
        final_metrics["train_ad_rec_score"].append(
            train_eval_results["ad_rec_score"] if train_eval_results else 0.0
        )
        final_metrics["train_avg_delay"].append(
            train_eval_results["avg_delay_steps"] if train_eval_results else 0.0
        )
        final_metrics["train_macro_avg_5"].append(
            train_eval_results["rca_macro_avg5"] if train_eval_results else 0.0
        )
        final_metrics["train_trig_avg_5"].append(
            train_eval_results["trig_macro_avg5"] if train_eval_results else 0.0
        )

        _freq_s = freq_to_seconds(args.input_freq)
        _val_delay_s = val_results["avg_delay_steps"] * _freq_s
        _client_log = (
            f"  Client {client.id} ({client.name}):\n"
            f"    Val   | Recon: {val_results['val_rec_loss']:.4f} | "
            f"AD F1: {val_results['ad_f1_score']:.4f} "
            f"(Prec: {val_results['ad_prec_score']:.4f}, Rec: {val_results['ad_rec_score']:.4f}) | "
            f"Delay: {val_results['avg_delay_steps']:.1f} steps ({_val_delay_s:.0f}s) | "
            f"RCA AC@1 {val_results['rca_acc'][0]:.2f} Avg@5 {val_results['rca_macro_avg5']:.2f} | Trig Avg@5 {val_results['trig_macro_avg5']:.2f} | Det {val_results['det_rate']:.2f} FA {val_results['fa_rate']:.3f}"
        )
        if train_eval_results is not None:
            _trn_delay_s = train_eval_results["avg_delay_steps"] * _freq_s
            _client_log += (
                f"\n    Train | Recon: {train_eval_results['val_rec_loss']:.4f} | "
                f"AD F1: {train_eval_results['ad_f1_score']:.4f} "
                f"(Prec: {train_eval_results['ad_prec_score']:.4f}, Rec: {train_eval_results['ad_rec_score']:.4f}) | "
                f"Delay: {train_eval_results['avg_delay_steps']:.1f} steps ({_trn_delay_s:.0f}s) | "
                f"RCA AC@1 {train_eval_results['rca_acc'][0]:.2f} Avg@5 {train_eval_results['rca_macro_avg5']:.2f} | Trig Avg@5 {train_eval_results['trig_macro_avg5']:.2f} | Det {train_eval_results['det_rate']:.2f} FA {train_eval_results['fa_rate']:.3f}"
            )
        print(_client_log)

    total_final_samples = sum(final_metrics["sizes"])

    def weighted_avg_final(key):
        if not final_metrics[key] or total_final_samples == 0:
            return 0.0
        return (
            sum(v * s for v, s in zip(final_metrics[key], final_metrics["sizes"]))
            / total_final_samples
        )

    print("-" * 75)
    print(
        f"Final (best weights) | Val Recon={weighted_avg_final('val_rec_loss'):.4f} | "
        f"Val AD F1={weighted_avg_final('val_ad_f1_score'):.4f} | "
        f"Val RCA Avg@5={weighted_avg_final('val_macro_avg_5'):.4f} | "
        f"Val Triggered Avg@5={weighted_avg_final('val_trig_avg_5'):.4f} | "
        f"Val Det={weighted_avg_final('val_det_rate'):.3f} FA={weighted_avg_final('val_fa_rate'):.3f}"
    )
    if _eval_train_enabled:
        print(
            f"Final (best weights) | Train AD F1={weighted_avg_final('train_ad_f1_score'):.4f} | "
            f"Train RCA Avg@5={weighted_avg_final('train_macro_avg_5'):.4f} | "
            f"Train Triggered Avg@5={weighted_avg_final('train_trig_avg_5'):.4f}"
        )
    print("-" * 75)

    # -----------------------------------------------------------
    # Post-Training: Test Evaluation (only when --test is set)
    # -----------------------------------------------------------
    if not getattr(args, "test", False):
        return

    print(f"\n{'='*75}")
    print(f"{ds_tag}TEST EVALUATION")
    print(f"{'='*75}")

    test_metrics = {
        "ids": [],
        "sizes": [],
        "test_rec_loss": [],
        "test_ad_f1": [],
        "test_ad_prec": [],
        "test_ad_rec": [],
        "test_avg_delay": [],
        "test_macro_avg_5": [],
        "test_trig_avg_5": [],
        "test_det_rate": [],
        "test_fa_rate": [],
    }

    for client in clients:
        test_results = client.evaluate(
            loader_name="test",
            log_file=log_file,
            csv_file=eval_csv,
            save_dir=out_dir,
        )
        test_metrics["ids"].append(client.id)
        test_metrics["sizes"].append(client.train_size)
        test_metrics["test_rec_loss"].append(test_results["val_rec_loss"])
        test_metrics["test_ad_f1"].append(test_results["ad_f1_score"])
        test_metrics["test_ad_prec"].append(test_results["ad_prec_score"])
        test_metrics["test_ad_rec"].append(test_results["ad_rec_score"])
        test_metrics["test_avg_delay"].append(test_results["avg_delay_steps"])
        test_metrics["test_macro_avg_5"].append(test_results["rca_macro_avg5"])
        test_metrics["test_trig_avg_5"].append(test_results["trig_macro_avg5"])
        test_metrics["test_det_rate"].append(test_results["det_rate"])
        test_metrics["test_fa_rate"].append(test_results["fa_rate"])

        _freq_s = freq_to_seconds(args.input_freq)
        _tst_delay_s = test_results["avg_delay_steps"] * _freq_s
        print(
            f"  Client {client.id} ({client.name}):\n"
            f"    Test | Recon: {test_results['val_rec_loss']:.4f} | "
            f"AD F1: {test_results['ad_f1_score']:.4f} "
            f"(Prec: {test_results['ad_prec_score']:.4f}, Rec: {test_results['ad_rec_score']:.4f}) | "
            f"Delay: {test_results['avg_delay_steps']:.1f} steps ({_tst_delay_s:.0f}s) | "
            f"RCA AC@1 {test_results['rca_acc'][0]:.2f}, Avg@5 {test_results['rca_macro_avg5']:.2f} | Trig Avg@5 {test_results['trig_macro_avg5']:.2f} | Det {test_results['det_rate']:.2f} FA {test_results['fa_rate']:.3f}"
        )

    total_test_samples = sum(test_metrics["sizes"])

    def weighted_avg_test(key):
        if not test_metrics[key] or total_test_samples == 0:
            return 0.0
        return (
            sum(v * s for v, s in zip(test_metrics[key], test_metrics["sizes"]))
            / total_test_samples
        )

    _freq_s = freq_to_seconds(args.input_freq)
    w_test_rec_loss = weighted_avg_test("test_rec_loss")
    w_test_ad_f1 = weighted_avg_test("test_ad_f1")
    w_test_ad_prec = weighted_avg_test("test_ad_prec")
    w_test_ad_rec = weighted_avg_test("test_ad_rec")
    w_test_avg_delay = weighted_avg_test("test_avg_delay")
    w_test_macro_avg_5 = weighted_avg_test("test_macro_avg_5")
    w_test_trig_avg_5 = weighted_avg_test("test_trig_avg_5")
    w_test_det_rate = weighted_avg_test("test_det_rate")
    w_test_fa_rate = weighted_avg_test("test_fa_rate")

    print("-" * 75)
    print(f"TEST Summary | Total Samples: {total_test_samples}")
    print(f"Reconstruction Loss : {w_test_rec_loss:.4f}")
    print(
        f"Anomaly Detection   : F1={w_test_ad_f1:.4f} (Prec={w_test_ad_prec:.4f}, Rec={w_test_ad_rec:.4f}) | Avg Delay={w_test_avg_delay:.1f} steps ({w_test_avg_delay * _freq_s:.0f}s)"
    )
    print(
        f"Detection           : Det Rate={w_test_det_rate:.3f} | Pre-fault FA Rate={w_test_fa_rate:.3f}"
    )
    print(
        f"RCA Avg@5           : {w_test_macro_avg_5:.4f} | Triggered Avg@5={w_test_trig_avg_5:.4f}"
    )
    print("-" * 75)

    test_log_msg = (
        f"\n{'='*70}\n"
        f"{ds_tag}TEST RESULTS (best weights)\n"
        f"  RecLoss={w_test_rec_loss:.4f}  "
        f"AD_F1={w_test_ad_f1:.4f}  "
        f"AD_Prec={w_test_ad_prec:.4f}  "
        f"AD_Rec={w_test_ad_rec:.4f}  "
        f"Det={w_test_det_rate:.4f}  "
        f"FA={w_test_fa_rate:.4f}  "
        f"Avg_Delay={w_test_avg_delay:.2f}steps ({w_test_avg_delay * _freq_s:.0f}s)  "
        f"RCA_Avg5={w_test_macro_avg_5:.4f}  "
        f"Trig_Avg5={w_test_trig_avg_5:.4f}\n"
        f"{'='*70}\n"
    )
    with open(log_file, "a") as f:
        f.write(test_log_msg)

    test_summary_df = pd.DataFrame(
        {
            "round": ["test"],
            "experiment": [ablation_config.name()],
            "test_rec_loss": [w_test_rec_loss],
            "test_ad_f1": [w_test_ad_f1],
            "test_ad_prec": [w_test_ad_prec],
            "test_ad_rec": [w_test_ad_rec],
            "test_macro_avg5": [w_test_macro_avg_5],
            "test_trig_avg5": [w_test_trig_avg_5],
            "test_det_rate": [w_test_det_rate],
            "test_fa_rate": [w_test_fa_rate],
            "test_avg_delay": [w_test_avg_delay],
            "runtime_sec": [time.perf_counter() - run_start],
            "memory_mb": [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0],
            "communication_cost_bytes": [
                _estimate_communication_cost(clients, COMMUNICATION_ROUNDS, args)
            ],
        }
    )
    test_summary_df.to_csv(
        log_csv, mode="a", header=not os.path.exists(log_csv), index=False
    )
    test_summary_df.to_csv(test_summary_csv, index=False)
