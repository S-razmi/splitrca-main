import torch
import pandas as pd
import os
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
    out_dir = f"outputs/{args.data_group}/{timestamp}_seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)

    log_file = f"{out_dir}/training_log.txt"
    csv_file = f"{out_dir}/results.csv"

    with open(log_file, "w") as f:
        f.write(f"Starting FedRCA Training - {args.data_group}\n")
        f.write(f"Rounds: {COMMUNICATION_ROUNDS}, Epochs: {local_epoch}\n\n")

    # Initial Sync: Send initialized global weights to all clients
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

        for client in selected_clients:
            # Train and get the updated local codebook (1 prototype per fault)
            client.local_train(local_epoch)

            local_codebook = client.local_clusters
            # Collect codebook for server aggregation (only if not empty)
            if local_codebook:
                client_prototypes_list.append(local_codebook)
        # -------------------------------
        # 3. Server Aggregation
        # -------------------------------
        # A. Aggregate Weights (Weighted Average)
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
        for client in selected_clients:
            # Sync Weights AND load the new Global Codebook
            server.sync_to_client(client)
            client.load_global_codebook(server.global_codebook)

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
                "val_loss": [],
                "f1": [],
                "prec": [],
                "rec": [],
            }

            for client in clients:
                # A. Get Training Loss (from last step of local training)
                # Handle case where client wasn't selected this round (use last known)
                if len(client.train_stats["trainLosses"]) > 0:
                    train_loss = client.train_stats["trainLosses"][-1]
                else:
                    train_loss = 0.0

                # B. Validation Reconstruction Loss
                # We use a simple evaluate pass on validation set
                val_total_loss, val_rec_loss, prec, rec, f1_score = client.evaluate(
                    loader_name="val"
                )

                # C. Anomaly Detection Performance (Calibration + Detection)
                # 1. Calibrate threshold on Validation Data
                # threshold = client.calibrate_threshold(
                #     loader_name="val", safety_margin=1.1
                # )

                # # 2. Detect on Test Data using that threshold
                # # This function returns (Precision, Recall, F1) tuple now?
                # # Note: Adjust client.evaluate_detection to return tuple or just F1.
                # # Assuming evaluate_detection returns just F1 based on your last request,
                # # BUT for full reporting we ideally want P/R/F1.
                # # Let's assume you updated evaluate_detection to return (p, r, f1).
                # # If not, use the F1 it returns and set p, r to 0.

                # # *Calling the detection method*
                # # To be safe based on previous code, let's assume it prints metrics and returns F1.
                # # For robust logging, I will assume we modify evaluate_detection to return (prec, rec, f1).
                # # If you strictly use the previous code that returned only f1:
                # f1_score = client.evaluate_detection(threshold, loader_name="test")
                # prec, rec = 0.0, 0.0  # Placeholder if function doesn't return them

                # Collect Data
                metrics["ids"].append(client.id)
                metrics["sizes"].append(client.train_size)
                metrics["train_loss"].append(train_loss)
                metrics["val_loss"].append(val_rec_loss)
                metrics["f1"].append(f1_score)
                metrics["prec"].append(prec)
                metrics["rec"].append(rec)

                print(
                    f"  Client {client.id} ({client.name}): "
                    f"Train Loss: {train_loss:.4f} Val Total Loss: {val_total_loss:.4f} Val Reconstruction Loss={val_rec_loss:.4f} | F1={f1_score:.4f}"
                )

            # ----------------------------------------------------
            # Calculate Weighted Averages
            # ----------------------------------------------------
            total_samples = sum(metrics["sizes"])

            # Helper for weighted avg
            def weighted_avg(values):
                return (
                    sum(v * s for v, s in zip(values, metrics["sizes"])) / total_samples
                )

            w_train_loss = weighted_avg(metrics["train_loss"])
            w_val_loss = weighted_avg(metrics["val_loss"])
            w_f1 = weighted_avg(metrics["f1"])
            w_prec = weighted_avg(metrics["prec"])
            w_rec = weighted_avg(metrics["rec"])

            print("-" * 60)
            print(f"WEIGHTED AVERAGE | Samples: {total_samples}")
            print(f"Recon Loss  : Train={w_train_loss:.4f} | Val={w_val_loss:.4f}")
            print(f"Detection   : F1={w_f1:.4f} (Prec={w_prec:.4f}, Rec={w_rec:.4f})")
            print("-" * 60)

            # ----------------------------------------------------
            # Log to File
            # ----------------------------------------------------
            log_msg = (
                f"Round {round_idx}: "
                f"TrainLoss={w_train_loss:.4f} "
                f"ValLoss={w_val_loss:.4f} "
                f"F1={w_f1:.4f}\n"
            )

            with open(log_file, "a") as f:
                f.write(log_msg)

            # Optional: Save breakdown to CSV
            df = pd.DataFrame(metrics)
            df["round"] = round_idx
            # Append to CSV (header only first time)
            df.to_csv(
                csv_file, mode="a", header=not os.path.exists(csv_file), index=False
            )
