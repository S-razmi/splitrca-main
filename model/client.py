import torch
import numpy as np
import torch.nn.functional as F

from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score


class PrototypicalContrastiveLoss:
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def __call__(self, finger_print, global_codebook, label_str):
        """
        Aligns local_embedding with the global prototype for 'label_str'.
        """
        # 1. Validation: We need a codebook and the label must exist in it
        if not global_codebook or label_str not in global_codebook:
            return torch.tensor(0.0, device=finger_print.device)

        # 2. Prepare Prototypes
        # We assume global_codebook values are [1, Hidden] or [Hidden]
        # Stack them into [Num_Classes, Hidden]
        keys = list(global_codebook.keys())
        prototypes = []
        for k in keys:
            p = global_codebook[k][0].to(finger_print.device)
            if p.dim() == 2:
                p = p.squeeze(0)
            prototypes.append(p)
        prototypes = torch.stack(prototypes)

        # 3. Target Index
        target_idx = keys.index(label_str)
        target = torch.tensor([target_idx], device=finger_print.device)

        # 4. Cosine Similarity
        # Normalize local embedding and prototypes
        local_norm = F.normalize(finger_print.unsqueeze(0), p=2, dim=1)  # [1, Hidden]
        proto_norm = F.normalize(prototypes, p=2, dim=1)  # [Num_Classes, Hidden]

        # Logits: [1, Num_Classes]
        logits = torch.mm(local_norm, proto_norm.t()) / self.temperature

        # 5. Cross Entropy
        return F.cross_entropy(logits, target)


class RCAClient:
    def __init__(
        self,
        model,
        client_id,
        client_name,
        train_size,
        dataLoader,
        optimizer,
        contrastive_criterion,
        args,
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

        self.contrastive_crit = contrastive_criterion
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

                # --- PHASE B: Contrastive Learning & Extraction (Fault Data) ---
                if t_i < len(seq_on_device) and fault_type is not None:

                    # Safe Context Slicing
                    start = max(0, t_i - window_size)
                    context_seq = seq_on_device[start:]
                    max_slide = len(context_seq) - window_size

                    # We process windows to:
                    # 1. Train Contrastive Loss (Align to Global)
                    # 2. Extract Fingerprints (For next update)

                    for i in range(1, max_slide + 1):
                        input_window = context_seq[i : i + window_size]
                        if len(input_window) != window_size:
                            continue

                        self.optimizer.zero_grad()

                        # Forward
                        recon, fingerprint, z_pub, z_priv, _ = self.model(input_window)

                        # 1. Contrastive Loss (If Global Codebook exists)
                        loss_con = self.contrastive_crit(
                            fingerprint, self.local_clusters, fault_type
                        )

                        # Total Loss (You can mix with reconstruction if you want)
                        # We use a small weight for contrastive to not break reconstruction
                        loss = loss_con * self.args.lambda_con

                        if loss.item() > 0:
                            loss.backward()
                            self.optimizer.step()

                        # 2. Accumulate for Local Update (Post-Update Extraction)
                        # Ideally, we extract *after* the gradient step
                        # if ep == local_epoch - 1:
                        if fault_type not in self.local_clusters:
                            self.local_clusters[fault_type] = []
                        self.local_clusters[fault_type].append(
                            fingerprint.detach().cpu()
                        )

            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            avg_orth = batch_loss_orth / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec + avg_orth)

    def evaluate_old(self, loader_name="val", safety_margin=1.1, calibration_samples=7):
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

    def evaluate(
        self,
        loader_name="val",
        safety_margin=1.1,
        calibration_samples=7,
        fault_detection_threshold=0.5,
        external_threshold=None,
    ):
        """
        Unified Evaluation Method.

        Args:
            external_threshold (float): If provided, skips calibration and uses this value.
                                        (Use this for Test set to avoid leakage).
        """
        self.model.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]

        # 1. Prepare Codebook for Classification
        has_codebook = self.server_codebook and len(self.server_codebook) > 0
        prototypes = None
        keys = []
        if has_codebook:
            keys = list(self.server_codebook.keys())
            prototypes = torch.stack(
                [self.server_codebook[k].to(device).view(-1) for k in keys]
            )

        # 2. Initialize State
        results = {
            "y_det_true": [],
            "y_det_pred": [],  # Detection (Binary)
            "y_cls_true": [],
            "y_cls_pred": [],  # Classification (Multi-class)
            "recon_losses": [],
            "orth_losses": [],
        }

        # If threshold is None, we are in "Calibration Mode" (Blind Cold-Start)
        threshold = external_threshold
        calibration_errors = []
        sample_count = 0

        print(
            f"[{loader_name.upper()}] Eval started. Threshold: {'Calibration Mode' if threshold is None else f'{threshold:.6f}'}"
        )

        with torch.no_grad():
            for sample in loader:
                seq = [g.to(device) for g in sample]
                seq_labels = [g.y[0].item() for g in seq]

                # Get Fault String (Ground Truth for Classification)
                try:
                    t_fault = seq_labels.index(1)
                    seq_fault_str = seq[t_fault].get("fault_type", ["unknown"])[0]
                except ValueError:
                    seq_fault_str = "normal"

                if len(seq) > self.args.window_size:
                    for i in range(len(seq) - self.args.window_size):
                        input_window = seq[i : i + self.args.window_size]
                        target_graph = seq[i + self.args.window_size]
                        true_is_anomaly = seq_labels[i + self.args.window_size]

                        # --- FORWARD ---
                        recon, fingerprint, z_pub, z_priv, _ = self.model(input_window)

                        # --- LOSSES ---
                        rec_error = F.mse_loss(recon, target_graph.x).item()
                        loss_orth = self.model.get_orthogonality_loss(
                            z_pub, z_priv
                        ).item()
                        loss = (
                            self.args.lambda_rec * rec_error
                            + self.args.lambda_orth * loss_orth
                        )

                        # --- LOGIC: CALIBRATION vs DETECTION ---
                        if threshold is None:
                            # PHASE 1: Blind Calibration (Assumes stream starts Normal)
                            calibration_errors.append(rec_error)
                            sample_count += 1
                            if sample_count >= calibration_samples:
                                max_error = max(calibration_errors)
                                threshold = max_error * safety_margin
                                print(f"  > Threshold Locked: {threshold:.6f}")
                        else:
                            # PHASE 2: Detection
                            is_anomaly = 1 if rec_error > threshold else 0
                            results["y_det_pred"].append(is_anomaly)
                            results["y_det_true"].append(true_is_anomaly)

                        # Track losses for Normal data only (standard practice)
                        if true_is_anomaly == 0:
                            results["recon_losses"].append(rec_error)
                            results["orth_losses"].append(loss_orth)

                        # --- CLASSIFICATION (Fault Diagnosis) ---
                        # We only classify if it IS a fault and we HAVE a codebook
                        if true_is_anomaly == 1 and has_codebook:
                            if fingerprint.dim() == 1:
                                fingerprint = fingerprint.unsqueeze(0)

                            # Distance-based classification
                            dists = torch.cdist(fingerprint, prototypes)
                            min_dist, idx = torch.min(dists, dim=1)

                            if min_dist.item() > fault_detection_threshold:
                                pred_cls_final = "unknown"
                            else:
                                pred_cls_final = keys[idx.item()]

                            results["y_cls_true"].append(seq_fault_str)
                            results["y_cls_pred"].append(pred_cls_final)

        # --- METRICS CALCULATION ---

        # 1. Detection (Binary F1)
        if not results["y_det_true"]:
            print("  > Warning: No samples processed in Detection phase.")
            return {}

        det_prec, det_rec, det_f1, _ = precision_recall_fscore_support(
            results["y_det_true"],
            results["y_det_pred"],
            average="binary",
            zero_division=0,
        )
        avg_recon = np.mean(results["recon_losses"]) if results["recon_losses"] else 0.0
        avg_orth = np.mean(results["orth_losses"]) if results["orth_losses"] else 0.0

        # 2. Classification (Macro F1)
        cls_f1 = 0.0
        cls_acc = 0.0
        if results["y_cls_true"]:
            # Macro F1: Unweighted mean of per-class F1 scores (treats all classes equally)
            cls_f1 = f1_score(
                results["y_cls_true"],
                results["y_cls_pred"],
                average="macro",
                zero_division=0,
            )

            # Accuracy (for reference)
            cls_acc = accuracy_score(results["y_cls_true"], results["y_cls_pred"])

            # Optional: Count Unknowns
            unknown_count = results["y_cls_pred"].count("unknown")

        print(
            f"  > Detection: F1={det_f1:.4f} (P={det_prec:.4f}, R={det_rec:.4f}) | Recon={avg_recon:.4f}"
        )
        if has_codebook:
            print(
                f"  > Classification: Macro-F1={cls_f1:.4f} (Acc={cls_acc:.2%}) Unknown Faults: {unknown_count}"
            )

        # Return Dictionary for easy unpacking
        return {
            "val_rec_loss": avg_recon,
            "val_orth_loss": avg_orth,
            "ad_f1_score": det_f1,
            "ad_prec_score": det_prec,
            "ad_rec_score": det_rec,
            "fd_f1_score": cls_f1,
            "fd_acc_score": cls_acc,
        }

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

    # ------------------------------------------------------------------
    # NEW: Codebook Similarity Analysis
    # ------------------------------------------------------------------
    def analyze_codebook_similarity(self):
        """
        Reports how distinguishable the faults are in the Global Codebook.
        Returns a correlation matrix (DataFrame) or dict.
        """
        if not self.server_codebook or len(self.server_codebook) < 2:
            print(
                "  [Analysis] Codebook has insufficient prototypes for similarity check."
            )
            return

        keys = list(self.server_codebook.keys())
        print(f"\n  [Client {self.id}] Codebook Similarity Matrix (Cosine):")

        # Print Header
        header = " " * 15 + "".join([f"{k[:8]:>10}" for k in keys])
        print(header)

        # Compute Pairwise Cosine Similarity
        for k1 in keys:
            row_str = f"{k1[:12]:<15}"
            vec1 = self.server_codebook[k1].view(1, -1).to(self.args.device)

            for k2 in keys:
                vec2 = self.server_codebook[k2].view(1, -1).to(self.args.device)
                sim = F.cosine_similarity(vec1, vec2).item()

                # Visual Indicator: High sim (bad) = Red/Bold, Low sim (good) = Normal
                row_str += f"{sim:>10.4f}"

            print(row_str)
        print("-" * 60)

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
