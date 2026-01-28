import pandas as pd
import os
import pickle
from datetime import datetime


def run_env(
    clients,
    server,
    COMMUNICATION_ROUNDS,
    local_epoch,
    args,
    frac=1.0,
):
    """
    Federated learning loop for FedRCA.
    Aggregates:
      1. Shared Weights (Public Encoder + Decoder)
      2. Fault Prototypes (Codebook)
    Reports:
      1. Reconstruction Loss (MSE)
      2. Anomaly Detection Metrics (Precision, Recall, F1)
    """

    # 1. Setup Logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"outputs/{args.data_group_name}/{timestamp}_seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)

    log_file = f"{out_dir}/training_log.txt"
    log_csv = f"{out_dir}/training_log.csv"
    eval_csv = f"{out_dir}/evaluation_details.csv"
    fingerprints_file = f"{out_dir}/fault_fingerprints.pkl"
    csv_file = f"{out_dir}/results.csv"
    
    with open(log_file, "w") as f:
        f.write(f"Starting FedRCA Training - {args.data_group}\n")
        f.write(f"Rounds: {COMMUNICATION_ROUNDS}, Epochs: {local_epoch}\n\n")

    # Initial Sync: Send initialized global weights to all clients
    if args.enable_fl:
        for client in clients:
            server.sync_to_client(client)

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
        # 2. Local Training & Prototype Extraction
        # -------------------------------
        client_prototypes_list = []
        if round_idx > args.recon_round:
            training_mode = "contrastive"
        else:
            training_mode = "representation"
        for client in selected_clients:
            # Train and get the updated local codebook (1 prototype per fault)

            client.local_train(local_epoch, training_mode=training_mode)

            local_codebook = client.local_clusters
            # Collect codebook for server aggregation (only if not empty)
            if local_codebook:
                client_prototypes_list.append(local_codebook)
        # -------------------------------
        # 3. Server Aggregation
        # -------------------------------
        # A. Aggregate Weights (Weighted Average)
        if args.enable_fl:
            server.aggregate_weights(selected_clients, weighted=True)

        # B. Aggregate Prototypes (Update Global Codebook)
            if client_prototypes_list:
                server.aggregate_prototypes(client_prototypes_list)
                print(
                    f"  [Server] Aggregated prototypes from {len(client_prototypes_list)} clients."
                )

        # -------------------------------
        # 4. Broadcast Updates
        # -------------------------------
        if args.enable_fl:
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
                "val_orth_loss": [],
                "ad_f1_score": [],
                "ad_prec_score": [],
                "ad_rec_score": [],
                "fd_f1_score": [],
                "fd_acc_score": [],
            }

            all_round_fingerprints = {}

            for client in clients:
                # A. Get Training Loss (from last step of local training)
                # Handle case where client wasn't selected this round (use last known)
                if len(client.train_stats["trainLosses"]) > 0:
                    train_loss = client.train_stats["trainLosses"][-1]
                else:
                    train_loss = 0.0

                eval_results = client.evaluate(
                    loader_name="val", 
                    top_k=args.top_k, 
                    eps=args.eps, 
                    baseline_samples=args.baseline_samples, 
                    fault_detection_threshold=args.fault_detection_threshold, 
                    tau=args.tau, 
                    consecutive_anomaly_steps=args.consecutive_anomaly_steps,
                    log_file=log_file, 
                    csv_file=eval_csv,
                    save_dir = out_dir
                )

                # NEW: Collect fingerprints
                client_fps = eval_results.get("fingerprints", {})
                for ftype, fp_tensor in client_fps.items():
                    all_round_fingerprints[(client.name, ftype)] = fp_tensor

                # Collect Data
                metrics["ids"].append(client.id)
                metrics["sizes"].append(client.train_size)
                metrics["train_loss"].append(train_loss)
                metrics["val_rec_loss"].append(eval_results["val_rec_loss"])
                metrics["val_orth_loss"].append(eval_results["val_orth_loss"])
                metrics["ad_f1_score"].append(eval_results["ad_f1_score"])
                metrics["ad_prec_score"].append(eval_results["ad_prec_score"])
                metrics["ad_rec_score"].append(eval_results["ad_rec_score"])
                metrics["fd_f1_score"].append(eval_results["fd_f1_score"])
                metrics["fd_acc_score"].append(eval_results["fd_acc_score"])

                print(
                    f"  Client {client.id} ({client.name}): Size {client.train_size} "
                    f"Train Loss: {train_loss:.4f} | Val Recon: {eval_results['val_rec_loss']:.4f} | "
                    f"AD F1: {eval_results['ad_f1_score']:.4f} (Prec: {eval_results['ad_prec_score']:.4f}, Rec: {eval_results['ad_rec_score']:.4f}) | "
                    # f"FD F1: {eval_results['fd_f1_score']:.4f} (Acc: {eval_results['fd_acc_score']:.4f})"
                    f"AC@1 {eval_results['rca_acc'][0]:.2}, AC@3 {eval_results['rca_acc'][1]:.2}, AC@5 {eval_results['rca_acc'][2]:.2}, Avg@5 {eval_results['rca_acc'][3]:.2} |"
                )

            total_samples = sum(metrics["sizes"])

            def weighted_avg(key):
                if not metrics[key] or total_samples == 0:
                    return 0.0
                return (
                    sum(v * s for v, s in zip(metrics[key], metrics["sizes"]))
                    / total_samples
                )

            w_train_loss = weighted_avg("train_loss")
            w_val_rec_loss = weighted_avg("val_rec_loss")
            w_val_orth_loss = weighted_avg("val_orth_loss")
            w_ad_f1 = weighted_avg("ad_f1_score")
            w_ad_prec = weighted_avg("ad_prec_score")
            w_ad_rec = weighted_avg("ad_rec_score")
            w_fd_f1 = weighted_avg("fd_f1_score")
            w_fd_acc = weighted_avg("fd_acc_score")

            print("-" * 75)
            print(f"Global Round {round_idx} Summary | Total Samples: {total_samples}")
            print(
                f"Reconstruction Loss: Train={w_train_loss:.4f} | Val={w_val_rec_loss:.4f} | Orth={w_val_orth_loss:.4f}"
            )
            print(
                f"Anomaly Detection  : F1={w_ad_f1:.4f} (Prec={w_ad_prec:.4f}, Rec={w_ad_rec:.4f})"
            )
            print(f"Fault Diagnosis    : F1={w_fd_f1:.4f} (Acc={w_fd_acc:.4f})")
            print("-" * 75)

            # ----------------------------------------------------
            # Log to File
            # ----------------------------------------------------
            log_msg = (
                f"Round {round_idx}: "
                f"TrainLoss={w_train_loss:.4f} "
                f"ValRecLoss={w_val_rec_loss:.4f} "
                f"ValOrthLoss={w_val_orth_loss:.4f} "
                f"AD_F1={w_ad_f1:.4f} "
                f"FD_F1={w_fd_f1:.4f}\n"
            )

            with open(log_file, "a") as f:
                f.write(log_msg)

            # Global summary to CSV
            summary_data = {
                "round": [round_idx],
                "train_loss": [w_train_loss],
                "val_rec_loss": [w_val_rec_loss],
                "val_orth_loss": [w_val_orth_loss],
                "ad_f1": [w_ad_f1],
                "fd_f1": [w_fd_f1]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_csv(
                log_csv, mode="a", header=not os.path.exists(log_csv), index=False
            )

            # Save rounded fingerprints
            if all_round_fingerprints:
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
