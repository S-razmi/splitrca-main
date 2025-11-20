import pandas as pd
import os


def run_recon_fedavg(
    clients,
    server,
    COMMUNICATION_ROUNDS,
    local_epoch,
    args,
    frac=1.0,
):
    """
    Federated learning loop for dynamic-graph reconstruction with partial parameter sharing.
    Only the invariant encoder is aggregated. Variant encoder + temporal encoder + decoder stay local.
    """

    # Make output dir
    out_dir = f"outputs/{args.data_group}/seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)

    log_file = f"{out_dir}/training_log.txt"
    with open(log_file, "w") as f:
        f.write("Starting reconstruction FL\n")

    # Initial sync (only invariant encoder)
    for client in clients:
        client.download_from_server(server)

    for round_idx in range(1, COMMUNICATION_ROUNDS + 1):

        # -------------------------------
        # 1. Client selection
        # -------------------------------
        if frac >= 1.0:
            selected_clients = clients
        else:
            selected_clients = server.randomSample_clients(clients, frac)

        # -------------------------------
        # 2. Local training
        # -------------------------------
        for client in selected_clients:
            client.local_train(local_epoch)

        # -------------------------------
        # 3. Server aggregation (shared layers only)
        # -------------------------------
        server.aggregate_weights(selected_clients)

        # -------------------------------
        # 4. Push updated invariant encoder to clients
        # -------------------------------
        for client in selected_clients:
            client.download_from_server(server)

        # -------------------------------
        # 5. (Optional) Log reconstruction loss
        # -------------------------------
        if round_idx % 1 == 0:
            print(f"[Round {round_idx}] Reconstruction evaluation")

            train_losses = []
            eval_losses = []
            sizes = []

            for client in clients:
                recon_loss, _ = client.evaluate()
                eval_losses.append(recon_loss)
                train_losses.append(client.train_stats["trainLosses"][0])
                sizes.append(client.train_size)

            weighted_eval_loss = sum(l * s for l, s in zip(eval_losses, sizes)) / sum(
                sizes
            )
            weighted_train_loss = sum(l * s for l, s in zip(train_losses, sizes)) / sum(
                sizes
            )
            # --- FIXED PRINT ---
            print("Client reconstruction details:")
            for idx, client in enumerate(clients):
                print(
                    f"  - Client {client.id} | "
                    f"Dataset={client.name} | "
                    f"Size={sizes[idx]} | "
                    f"TrainLoss={train_losses[idx]:.4f} | "
                    f"EvalLoss={eval_losses[idx]:.4f}"
                )
            # --------------------
            print(
                f"Weighted reconstruction loss: Train: {weighted_train_loss:.4f} Eval: {weighted_eval_loss:.4f}"
            )

            with open(log_file, "a") as f:
                f.write(
                    f"Round {round_idx}: Train Loss: {weighted_train_loss:.4f} Eval loss={weighted_eval_loss:.4f}\n"
                )

    # # --------------------------------------
    # # Final test loss per client
    # # --------------------------------------
    # frame = pd.DataFrame()
    # for client in clients:
    #     frame.loc[client.name, "recon_loss"] = client.evaluate_reconstruction()

    # print(frame)
    # return frame
