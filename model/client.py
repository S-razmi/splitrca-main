import torch
import torch.nn.functional as F

from sklearn.metrics import precision_recall_fscore_support


class RCAClient:
    def __init__(
        self, model, client_id, client_name, train_size, dataLoader, optimizer, args
    ):
        self.model = model.to(args.device)
        self.id = client_id
        self.name = client_name
        self.train_size = train_size
        self.dataLoader = dataLoader
        self.optimizer = optimizer
        self.args = args

        self.train_stats = {
            "trainLosses": [],
            "valLosses": [],
            "testLosses": [],
        }

        # Local Codebook candidates (Fault Label -> List of projected Embeddings)
        # We accumulate these during Phase B of training
        self.local_clusters = {}

    def local_train(self, local_epoch):
        """
        Executes the Dual-Phase training:
        Phase A (Normal Data): Updates weights (Backprop).
        Phase B (Abnormal Data): Freezes weights, extracts Prototypes (Inference).
        """
        train_loader = self.dataLoader["train"]
        device = self.args.device
        self.model.train()

        for ep in range(local_epoch):
            batch_loss_rec = 0
            batch_loss_orth = 0
            batch_count = 0

            # 'sample' is a list of PyG Data objects representing ONE full time-series experiment
            for sample in train_loader:
                # 1. Move entire sequence to device (careful with VRAM)
                # If VRAM is tight, move only the window inside the loop
                seq_on_device = [g.to(device) for g in sample]

                # 2. Identify the Transition Point (t_i)
                # Find the first index where y=1 (Abnormal)
                labels = [g.y[0].item() for g in seq_on_device]
                try:
                    t_i = labels.index(1)  # Start of fault
                    # Assuming fault_type is a string attribute on the graph object
                    fault_type = seq_on_device[t_i]["fault_type"][0]
                except ValueError:
                    t_i = len(seq_on_device)  # All normal
                    fault_type = None

                # 3. Setup Sliding Window
                window_size = self.args.window_size  # e.g., 20

                # --- PHASE A: TRAIN ON NORMAL DATA (0 ... t_i) ---
                # Requirement: We need at least 'window_size' amount of normal data
                if t_i > window_size:
                    normal_seq = seq_on_device[:t_i]

                    # Slide over Normal Data
                    max_start = len(normal_seq) - window_size - 1
                    # We stop 1 step early because we need a "target" (next step)
                    # Loop Logic: Input [0..20], Target [20] (Last frame of window is reconstruction target)
                    for start_idx in range(max_start):
                        input_window = normal_seq[
                            start_idx : start_idx + window_size
                        ]  # [t, t+ws-1]
                        target_graph = normal_seq[start_idx + window_size]
                        self.optimizer.zero_grad()

                        # Forward pass
                        # model returns: reconstruction, public_embed, private_embed, attn_weights
                        recon, _, z_pub, z_priv, _ = self.model(input_window)

                        # Loss 1: Reconstruction (MSE)
                        loss_rec = F.mse_loss(recon, target_graph.x)

                        # Loss 2: Orthogonality (Privacy Preserving)
                        loss_orth = self.model.get_orthogonality_loss(z_pub, z_priv)

                        loss = (
                            self.args.lambda_rec * loss_rec
                            + self.args.lambda_orth * loss_orth
                        )

                        loss.backward()
                        self.optimizer.step()

                        batch_loss_rec += loss_rec.item()
                        batch_loss_orth += loss_orth.item()
                        batch_count += 1

                # Inside the batch/sample loop:
                # if ep == local_epoch - 1: (Only last epoch)
                if t_i < len(seq_on_device) and fault_type is not None:

                    # Safe Context Slicing
                    start_context = max(0, t_i - window_size)
                    full_context_seq = seq_on_device[start_context:]

                    self.model.eval()  # Freeze for inference
                    with torch.no_grad():
                        # We slide to cover the fault
                        # Range starts at 1 so the window contains at least 1 fault frame
                        max_slide = len(full_context_seq) - window_size

                        for i in range(1, max_slide):
                            input_window = full_context_seq[i : i + window_size]
                            target_graph = full_context_seq[i + window_size]

                            if len(input_window) != window_size:
                                continue

                            # Extract Public Fingerprint
                            # Assuming model returns: recon, fingerprint, z_pub, ...
                            recon, fingerprint, _, _, _ = self.model(input_window)
                            loss_rec = F.mse_loss(recon, target_graph.x)
                            # Accumulate Raw Embeddings
                            if fault_type not in self.local_clusters:
                                self.local_clusters[fault_type] = []

                            # Store on CPU to avoid VRAM explosion
                            self.local_clusters[fault_type].append(
                                fingerprint.detach().cpu()
                            )
                    stack = torch.vstack(self.local_clusters[fault_type])

                    # 2. Calculate Centroid (Mean): [1, Hidden_Dim]
                    # This represents the "average" behavior of this fault for this client
                    centroid = torch.mean(stack, dim=0, keepdim=True)

                    self.local_clusters[fault_type] = [centroid]

                    self.model.train()  # Switch back # Switch back for next sample

            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            avg_orth = batch_loss_orth / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec + avg_orth)

    def evaluate(self, loader_name="val", safety_margin=1.1, calibration_samples=7):
        """
        Tiny-Data Anomaly Detection (Max-Margin Method).

        Args:
            safety_margin: Multiplier for the threshold (1.1 = 10% margin above max error).
            calibration_samples: Number of windows to use for baseline (e.g., 10).
        """
        self.model.eval()
        device = self.args.device
        window_size = self.args.window_size

        loader = self.dataLoader[loader_name]

        y_true = []
        y_pred = []

        # Buffer for the first few errors
        calibration_errors = []
        threshold = None

        print(
            f"[{loader_name.upper()}] Evaluation started. Calibration: first {calibration_samples} samples."
        )

        with torch.no_grad():
            sample_count = 0
            reconstruction_losses = []
            total_losses = []
            for batch_idx, sample in enumerate(loader):
                # Move to device
                seq = [g.to(device) for g in sample]

                # Get Ground Truth (Target is at i + window_size)
                # Ensure we handle the label correctly
                seq_labels = [g.y[0].item() for g in seq]

                # Process Sequence
                if len(seq) > window_size:
                    for i in range(len(seq) - window_size):

                        input_window = seq[i : i + window_size]
                        target_graph = seq[i + window_size]

                        # 1. Forecast
                        recon, finger_print, z_pub, z_priv, _ = self.model(input_window)

                        # 2. Calculate Error
                        rec_error = F.mse_loss(recon, target_graph.x).item()
                        loss_orth = self.model.get_orthogonality_loss(z_pub, z_priv)

                        loss = (
                            self.args.lambda_rec * rec_error
                            + self.args.lambda_orth * loss_orth
                        )

                        if seq_labels[i + window_size] == 0:
                            reconstruction_losses.append(rec_error)
                            total_losses.append(loss)
                        # --- LOGIC ---
                        if threshold is None:
                            # PHASE 1: Calibration
                            calibration_errors.append(rec_error)
                            sample_count += 1

                            # Check if we have enough samples to Lock the threshold
                            if sample_count >= calibration_samples:
                                max_error = max(calibration_errors)
                                threshold = max_error * safety_margin
                                print(
                                    f"  > Threshold Locked: {threshold:.6f} (Max Error: {max_error:.6f} * {safety_margin})"
                                )
                        else:
                            # PHASE 2: Detection
                            is_anomaly = 1 if rec_error > threshold else 0

                            y_pred.append(is_anomaly)
                            y_true.append(seq_labels[i + window_size])

        # --- REPORTING ---
        if not y_true:
            print(
                "⚠️ Warning: Calibration consumed all data. No samples left for detection."
            )
            # Fallback: If dataset is too small, maybe return 0 or handle gracefully
            return 0.0

        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        rec_loss = sum(reconstruction_losses) / len(reconstruction_losses)
        t_loss = sum(total_losses) / len(total_losses)

        print(
            f"  [{loader_name.upper()}] Total Loss: {t_loss:.4f}  Reconstruction Loss: {rec_loss:.4f} Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}"
        )
        return t_loss, rec_loss, prec, rec, f1

    def get_prototypes_for_upload(self):
        """
        Aggregates the accumulated local embeddings into Centroids.
        Returns: Dict { 'cpu_overload': Tensor(1, 64), ... }
        """
        prototypes = {}
        for label, embeddings in self.local_clusters.items():
            if len(embeddings) > 0:
                # 1. Stack all embeddings for this fault: [N_samples, Batch, Hidden]
                # Note: embeddings are lists of tensors, likely shape [1, Hidden]
                stack = torch.cat(embeddings, dim=0)

                # 2. Calculate Mean (Centroid)
                centroid = torch.mean(stack, dim=0)
                prototypes[label] = centroid

        # Clear buffer after upload to prevent stale data in next round
        self.local_clusters = {}
        return prototypes

    def load_global_codebook(self, global_codebook):
        """
        Receive the updated Fault Codebook from the server.
        Used for:
        1. Evaluating classification performance (F1 Score).
        2. Determining if a new fault is 'Unknown'.
        """
        self.server_codebook = global_codebook

        # Optional: Log the update
        # print(f"Client {self.id} received codebook with {len(global_codebook)} prototypes.")

    def get_public_weights(self):
        """Extract ONLY public branch weights to send to server"""
        state_dict = self.model.state_dict()
        # Filter: Only keys containing 'pub' (Public Encoder) or 'decoder'
        # We explicitly exclude 'priv' (Private Encoder)
        public_keys = [k for k in state_dict.keys() if "pub" in k]
        return {k: state_dict[k] for k in public_keys}

    def set_public_weights(self, global_model):
        """
        Load global weights into local model.
        Crucial: uses strictly=False because global_weights is partial
        (missing private keys).
        """
        current_dict = self.model.state_dict()
        current_dict.update(global_model.state_dict())
        self.model.load_state_dict(current_dict)
