import torch
import numpy as np
import torch.nn.functional as F
from torch_geometric.utils import dropout_edge
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score


class PrototypicalContrastiveLoss:
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def __call__(self, finger_print, codebook, label_str):
        """
        Aligns local_embedding with the global prototype for 'label_str'.
        """
        # 1. Validation: We need a codebook and the label must exist in it
        if not codebook or label_str not in codebook:
            return torch.tensor(0.0, device=finger_print.device)

        # 2. Prepare Prototypes
        # We assume global_codebook values are [1, Hidden] or [Hidden]
        # Stack them into [Num_Classes, Hidden]
        keys = list(codebook.keys())
        prototypes = []
        for k in keys:
            p = codebook[k].to(finger_print.device)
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
        self.training_mode = "representation"
        self.contrastive_crit = contrastive_criterion
        # Local Codebook candidates (Fault Label -> List of projected Embeddings)
        # We accumulate these during Phase B of training
        self.local_clusters = {}
        self.server_codebook = {}

    def local_train(self, local_epoch, training_mode="joint"):
        """
        Executes the Dual-Phase training:
        Phase A (Normal Data): Updates weights (Backprop).
        Phase B (Abnormal Data): Freezes weights, extracts Prototypes (Inference).
        """
        train_loader = self.dataLoader["train"]
        device = self.args.device
        self.model.train()
        self.training_mode = training_mode
        # 2. Freezing Logic (Stability Mechanism)
        if self.training_mode == "contrastive":
            # Freeze private decoder branches to keep encoder stable
            # Assuming standard names 'priv_gnn', 'priv_gru', 'priv_recon_head'
            for name, param in self.model.named_parameters():
                if "priv" in name or "decoder" in name:
                    param.requires_grad = False
                else:
                    # Keep shared encoder ('pub') and attention trainable
                    param.requires_grad = True
        else:
            # Unfreeze everything for representation learning
            for param in self.model.parameters():
                param.requires_grad = True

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

                # ============================================================
                # PHASE A: REPRESENTATION LEARNING (Normal Data)
                # Goal: Learn robust graph features via Denoising
                # ============================================================
                if self.training_mode in ["representation", "joint"]:
                    if t_i > window_size:
                        normal_seq = seq_on_device[:t_i]
                        max_start = len(normal_seq) - window_size - 1

                        # for start_idx in range(max_start):
                        #     input_window = normal_seq[
                        #         start_idx : start_idx + window_size
                        #     ]
                        #     target_graph = normal_seq[start_idx + window_size]
                        for id in range(window_size, len(normal_seq) - 1):
                            input_window = normal_seq[:id]
                            target_graph = normal_seq[id]
                            # --- Denoising: Create Masked Inputs (Safe Copy) ---
                            masked_window = []
                            for g in input_window:
                                g_masked = g.clone()

                                # Node Masking (Feature Dropout)
                                mask = (
                                    torch.rand_like(g.x) > self.args.feature_mask_ratio
                                )
                                g_masked.x = g.x * mask

                                # Edge Masking (Topology Dropout)
                                if g.edge_index.numel() > 0:
                                    edge_index, _ = dropout_edge(
                                        g.edge_index,
                                        p=self.args.edge_dropout,
                                        training=True,
                                    )
                                    g_masked.edge_index = edge_index

                                masked_window.append(g_masked)

                            self.optimizer.zero_grad()

                            # --- Forward ---
                            recon = self.model(masked_window)

                            # --- Loss (Recon + Orth) ---
                            # Compare prediction against CLEAN target
                            loss = F.mse_loss(recon, target_graph.x[:, :62])
                            # loss_orth = self.model.get_orthogonality_loss(z_pub, z_priv)

                            loss.backward()
                            self.optimizer.step()

                            batch_loss_rec += loss.item()
                            batch_count += 1

                # ============================================================
                # PHASE B: METRIC LEARNING (Fault Sequences)
                # Goal: Align entire fault sequence to Global Codebook
                # ============================================================
                if self.training_mode in ["contrastive", "joint"]:
                    if t_i < len(seq_on_device) and fault_type is not None:

                        # Requirement: Need Global Codebook Target
                        abnormal_seq = seq_on_device[t_i:]

                        finger_print = self.model.get_fingerprint(seq_on_device)
                        # We detach the target so we don't chase a moving target within the epoch
                        if fault_type in self.server_codebook:
                            target_prototype = self.server_codebook[fault_type].detach()

                            # 4. Contrastive Loss
                            # "Make my aggregated fingerprint look like the Global Snapshot"
                            # We create a temporary mini-codebook for the loss function
                            loss_con = self.contrastive_crit(
                                finger_print,
                                {fault_type: target_prototype},
                                fault_type,
                            )

                            loss = loss_con * self.args.lambda_con

                            if loss.item() > 0:
                                loss.backward()
                                self.optimizer.step()
                            finger_print = self.model.get_fingerprint(seq_on_device)

                        self.local_clusters[fault_type] = finger_print.detach().cpu()
            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            avg_orth = batch_loss_orth / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec + avg_orth)

    def evaluate(
        self,
        loader_name="val",
        safety_margin=1.1,
        calibration_samples=3,
        fault_detection_threshold=10,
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
        if self.training_mode == "contrastive":
            if self.args.enable_fl:
                keys = []
                keys = list(self.server_codebook.keys())
                prototypes = torch.stack(
                    [self.server_codebook[k].to(device).view(-1) for k in keys]
                )
            else:
                keys = []
                keys = list(self.local_clusters.keys())
                prototypes = torch.stack(
                    [self.local_clusters[k].to(device).view(-1) for k in keys]
                )

        # 2. Initialize State
        results = {
            "y_det_true": [],
            "y_det_pred": [],  # Detection (Binary)
            "y_cls_true": [],
            "y_cls_pred": [],  # Classification (Multi-class)
            "rca_pred": [],  # Classification (Multi-class)
            "rca_true": [],  # Classification (Multi-class)
            "recon_losses": [],
            "orth_losses": [],
        }

        # If threshold is None, we are in "Calibration Mode" (Blind Cold-Start)

        print(f"[{loader_name.upper()}] Eval started.")

        with torch.no_grad():
            for sample in loader:
                seq = [g.to(device) for g in sample]
                seq_labels = [g.y[0].item() for g in seq]
                anomaly_seq = []
                # Get Fault String (Ground Truth for Classification)
                t_fault = seq_labels.index(1)
                seq_fault_str = seq[t_fault].get("fault_type", ["unknown"])[0]
                max_start = len(seq) - self.args.window_size
                threshold = external_threshold
                calibration_errors = []
                sample_count = 0
                if len(seq) > self.args.window_size:
                    # for start_idx in range(max_start):
                    #     input_window = seq[
                    #         start_idx : start_idx + self.args.window_size
                    #     ]
                    #     target_graph = seq[start_idx + self.args.window_size]
                    #     true_is_anomaly = seq_labels[start_idx + self.args.window_size]
                    for id in range(self.args.window_size, len(seq) - 1):
                        input_window = seq[:id]
                        target_graph = seq[id]
                        true_is_anomaly = seq_labels[id]
                        # --- FORWARD ---
                        recon = self.model(input_window)

                        # --- LOSSES ---
                        loss = F.mse_loss(
                            recon, target_graph.x[:, :62], reduction="none"
                        ).cpu()

                        top_losses, top_index = torch.topk(loss, k=10, largest=True)

                        # loss = loss.mean().item()
                        # --- LOGIC: CALIBRATION vs DETECTION ---
                        if threshold is None:
                            # PHASE 1: Blind Calibration (Assumes stream starts Normal)
                            calibration_errors.append(loss)
                            sample_count += 1
                            if sample_count >= calibration_samples:
                                threshold = (
                                    torch.stack(calibration_errors)
                                    .mean(dim=2)
                                    .max(dim=0)[0]
                                ) * 1.5
                                # thre
                                # max_error = max(calibration_errors)
                                # threshold = max_error * safety_margin
                                # # print(f"  > Threshold Locked: {threshold:.6f}")
                        else:
                            # PHASE 2: Detection
                            # is_anomaly = 1 if loss > threshold else 0
                            is_anomaly = loss.mean(dim=1) > threshold
                            results["y_det_pred"].append(is_anomaly)
                            results["y_det_true"].append(true_is_anomaly)
                            # if is_anomaly == 1:
                            #     anomaly_seq.append(target_graph)

                        # Track losses for Normal data only (standard practice)
                        if true_is_anomaly == 0:
                            results["recon_losses"].append(loss)
                        else:
                            results["rca_pred"].append(top_index.cpu().tolist())
                            results["rca_true"].append(
                                target_graph["node_names"][0].index(
                                    target_graph["root_cause"][0]
                                )
                            )

                    # --- CLASSIFICATION (Fault Diagnosis) ---
                    if self.training_mode == "contrastive" and len(anomaly_seq) > 0:
                        fingerprint = self.model.get_fingerprint(seq)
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
        acc_1 = 0
        acc_3 = 0
        acc_5 = 0
        acc_10 = 0
        for id, rca in enumerate(results["rca_true"]):
            acc_1 += 1 if rca in results["rca_pred"][id][:1] else 0
            acc_3 += 1 if rca in results["rca_pred"][id][:3] else 0
            acc_5 += 1 if rca in results["rca_pred"][id][:5] else 0
            # acc_10 += 1 if rca in results["rca_pred"][id][:10] else 0
        rca_acc_1 = acc_1 / len(results["rca_true"])
        rca_acc_3 = acc_3 / len(results["rca_true"])
        rca_acc_5 = acc_5 / len(results["rca_true"])
        # rca_acc_10 = acc_10 / len(results["rca_true"])
        rca_avg = np.mean([rca_acc_1, rca_acc_3, rca_acc_5])
        # print(
        #     f"  > GAD: F1={det_f1:.4f} (P={det_prec:.4f}, R={det_rec:.4f}) | RCA ACC@3: {rca_acc:.4f} | Recon={avg_recon:.4f}"
        # )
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

            # print(
            #     f"  > Classification: Macro-F1={cls_f1:.4f} (Acc={cls_acc:.2%}) Unknown Faults: {unknown_count}"
            # )

        # Return Dictionary for easy unpacking
        return {
            "val_rec_loss": avg_recon,
            "val_orth_loss": avg_orth,
            "ad_f1_score": det_f1,
            "ad_prec_score": det_prec,
            "ad_rec_score": det_rec,
            "fd_f1_score": cls_f1,
            "fd_acc_score": cls_acc,
            "rca_acc": [rca_acc_1, rca_acc_3, rca_acc_5, rca_avg],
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
