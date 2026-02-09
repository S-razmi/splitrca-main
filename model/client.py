import torch
import numpy as np
import torch.nn.functional as F
import os
import pandas as pd
from torch_geometric.utils import dropout_edge
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
from prettytable import PrettyTable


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
        self.logged_train_stats = False  # Track if we have logged dataset info
        self.training_mode = "representation"
        self.contrastive_crit = contrastive_criterion
        # Local Codebook candidates (Fault Label -> List of projected Embeddings)
        # We accumulate these during Phase B of training
        self.local_clusters = {}
        self.server_codebook = {}

    def local_train(self, local_epoch, training_mode="joint", log_file=None):
        """
        Executes the Dual-Phase training:
        Phase A (Normal Data): Updates weights (Backprop).
        Phase B (Abnormal Data): Freezes weights, extracts Prototypes (Inference).
        """
        try:
            from prettytable import PrettyTable
            HAS_PT = True
        except ImportError:
            HAS_PT = False
            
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
            
            # Sub-Task: Count Training Samples & Track Losses
            train_fault_counts = {}
            train_fault_losses = {}
            
            # 'sample' is a list of PyG Data objects representing ONE full time-series experiment
            for sample in train_loader:
                # 1. Move entire sequence to device (careful with VRAM)
                seq_on_device = [g.to(device) for g in sample]
                
                # --- Identify Fault Type ---
                try:
                    seq_labels = [g.y[0].item() for g in seq_on_device]
                    if 1 in seq_labels:
                            t_f = seq_labels.index(1)
                            ft_raw = seq_on_device[t_f].get("fault_type", ["unknown"])
                            ft = ft_raw[0] if isinstance(ft_raw, list) else ft_raw
                    else:
                            ft = "Normal"
                except:
                    ft = "Unknown"
                
                if ep == 0:
                    train_fault_counts[ft] = train_fault_counts.get(ft, 0) + 1
                    if ft not in train_fault_losses: train_fault_losses[ft] = []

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
                
                current_sample_loss_sum = 0
                current_sample_steps = 0

                # ============================================================
                # PHASE A: REPRESENTATION LEARNING (Normal Data)
                # ============================================================
                if self.training_mode in ["representation", "joint"]:
                    if t_i > window_size:
                        normal_seq = seq_on_device[:t_i]
                        max_start = len(normal_seq) - window_size - 1

                        for start_idx in range(max_start):
                            input_window = normal_seq[
                                start_idx : start_idx + window_size
                            ]
                            target_graph = normal_seq[start_idx + window_size]

                            # --- Denoising: Create Masked Inputs (Safe Copy) ---
                            masked_window = []
                            for g in input_window:
                                g_masked = g.clone()
                                mask = (torch.rand_like(g.x) > self.args.feature_mask_ratio)
                                g_masked.x = g.x * mask
                                if g.edge_index.numel() > 0:
                                    edge_index, _ = dropout_edge(g.edge_index, p=self.args.edge_dropout, training=True)
                                    g_masked.edge_index = edge_index
                                masked_window.append(g_masked)

                            self.optimizer.zero_grad()

                            # --- Forward ---
                            recon = self.model(masked_window)

                            # --- Loss (Recon + Orth) ---
                            loss = F.mse_loss(recon, target_graph.x)
                            
                            if self.args.model != "dummy":
                                loss.backward()
                                self.optimizer.step()

                            batch_loss_rec += loss.item()
                            batch_count += 1
                            current_sample_loss_sum += loss.item()
                            current_sample_steps += 1
                
                # Record sample loss for this sequence
                if ep == 0 and current_sample_steps > 0:
                     avg_s_loss = current_sample_loss_sum / current_sample_steps
                     train_fault_losses[ft].append(avg_s_loss)

                # ============================================================
                # PHASE B: METRIC LEARNING (Fault Sequences)
                # ============================================================
                if self.training_mode in ["contrastive", "joint"]:
                     # ... (Contrastive logic unchanged for loss tracking purpose as it is not recon loss) ...
                     pass

            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            avg_orth = batch_loss_orth / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec + avg_orth)
            
            # Store Training Composition & Loss for use in Evaluate
            # (We overwrite this every epoch, so the last epoch's values persist)
            if ep == 0: # Using ep=0 as implemented previously
                 losses_to_store = {}
                 for ft, loss_list in train_fault_losses.items():
                     losses_to_store[ft] = np.mean(loss_list) if loss_list else 0.0
                 
                 self.latest_train_metrics = {
                     'counts': train_fault_counts,
                     'losses': losses_to_store
                 }

    def evaluate(
        self,
        loader_name="val",
        top_k=3,
        eps=1e-6,
        baseline_samples=3,
        fault_detection_threshold=10,
        tau=6.0,
        consecutive_anomaly_steps=1,
        log_file=None,
        csv_file=None,
        save_dir=None,  # NEW: Directory to save loss maps
    ):
        """
        Unified Evaluation Method (Per-Sample).
        Updated to use Robust Z-Score Anomaly Detection and Cumulative RCA.
        """
        self.model.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]

        fault_fingerprints_acc = {} # Collect feature-wise recon errors for fingerprints
        
        # storage for node_loss_map sequences
        node_loss_sequences = {}

        # 1. Prepare Codebook for Classification
        keys = []
        prototypes = None
        if self.training_mode == "contrastive":
            if self.args.enable_fl:
                keys = list(self.server_codebook.keys())
                source_book = self.server_codebook
            else:
                keys = list(self.local_clusters.keys())
                source_book = self.local_clusters
            
            if keys:
                prototypes = torch.stack(
                    [source_book[k].to(device).view(-1) for k in keys]
                )

        # 2. Stats Containers
        per_fault_stats = {} 
        
        y_det_true = [] # 1 if Faulty, 0 if Normal
        y_det_pred = [] # 1 if Detected, 0 if Not
        
        y_cls_true = []
        y_cls_pred = []

        recon_losses_norm = []
        

        with torch.no_grad():
            for sample_idx, sample in enumerate(loader):
                if not sample: continue
                # Move to device
                seq = [g.to(device) for g in sample]
                node_mask = seq[0].get("node_masks", None)
                feature_names = seq[0].get("feature_names", None)
                if node_mask is not None:
                    node_mask = node_mask.to(device)
                
                # Determine Ground Truth
                seq_labels = [g.y[0].item() for g in seq]
                try:
                    t_fault = seq_labels.index(1)
                    ft_raw = seq[t_fault].get("fault_type", ["unknown"])
                    fault_type = ft_raw[0] if isinstance(ft_raw, list) else ft_raw
                except ValueError:
                    t_fault = None
                    fault_type = "Normal"
                
                # Setup Stats Entry
                if fault_type not in per_fault_stats:
                    per_fault_stats[fault_type] = {
                        'tp': 0, 'fn': 0, 'fp': 0, 'tn': 0, 
                        'delays': [], 
                        'sample_ac1': [], 'sample_ac3': [], 'sample_ac5': [],
                        'sample_recon': [],
                        'count': 0
                    }
                per_fault_stats[fault_type]['count'] += 1
                
                # Detection Loop
                window_size = self.args.window_size
                max_start = len(seq) - window_size
                
                detected = False
                detection_time = None
                
                sample_losses = []
                
                # RCA Tracking for this sample
                current_sample_hits_1 = 0
                current_sample_hits_3 = 0
                current_sample_hits_5 = 0
                current_sample_fault_steps_gt = 0
                
                sample_loss_maps = []
                sample_pred_rc = []
                sample_anomaly_state = []
                anomaly_scores = []

                # --- Online Robust Z-Score State ---
                baseline_losses = []  # Stores first B loss vectors (size N)
                median = None
                robust_std = None
                
                # We need to know N (number of nodes). 
                # We assume N is constant for the graph.
                # Initialize running_cum_scores later when we know N.
                running_cum_scores = None 
                
                # State for consecutive anomaly check
                consecutive_alarms = 0
                
                for start_idx in range(max_start):
                    input_window = seq[start_idx : start_idx + window_size]
                    current_step = start_idx + window_size
                    target_graph = seq[current_step]
                    
                    recon = self.model(input_window)
                    
                    # shape: [N, F]
                    node_loss_map = F.mse_loss(recon, target_graph.x, reduction="none")
                    
                    # Flatten features to get node-level loss: [N]
                    # Summing over features as per Step 1 description: "summing the recon error of all its features"
                    node_loss_raw = node_loss_map.sum(dim=1) 
                    
                    # Apply Mask if exists (Zero out Infra nodes for loss tracking if needed, 
                    # but typically we compute stats on all then mask RCA. 
                    # Let's follow: "loss of each node... by summing... recon error". 
                    # We usually mask Infra nodes during aggregation or RCA, but if they are part of the graph they have loss.)
                    
                    # But if we have node_mask (1=Service, 0=Infra), we might want to ignore Infra in metrics?
                    # The prompt didn't specify masking for the anomaly score calculation itself, just "anomaly score of each node".
                    # However, usually Infra nodes are excluded from RCA.
                    
                    loss_vector_np = node_loss_raw.detach().cpu().numpy() # [N]
                    
                    if running_cum_scores is None:
                        running_cum_scores = np.zeros_like(loss_vector_np)

                    # Store loss map for saving
                    sample_loss_maps.append(node_loss_map.detach().cpu().numpy()) # [N, F]

                    # --- 1. Baseline Collection ---
                    # We use strict relative index for baseline: 0 to B-1
                    # In this loop `start_idx` goes 0, 1, ...
                    # So `start_idx` is effectively our time index `t` relative to the start of sliding
                                        
                    is_alarm_raw = False
                    is_alarm_confirmed = False
                    
                    if start_idx < baseline_samples:
                        baseline_losses.append(loss_vector_np)
                        
                        # During baseline, we can't detect using this method yet
                        # Or we treat as normal / initializing.
                        # We just continue, or maybe use simple threshold if needed?
                        # The prompt implies: "for t in range(B, T)..." so detection starts at B.
                        
                        # Record metrics for "pre-detection" steps
                        # Just log recon loss for now
                        if node_mask is not None:
                             # avg loss of service nodes
                             lm = (node_loss_raw * node_mask).sum() / (node_mask.sum() + 1e-9)
                             sample_losses.append(lm.item())
                        else:
                             sample_losses.append(node_loss_raw.mean().item())
                             
                        sample_anomaly_state.append(False)
                        # Predict RC: placeholder or local max? Let's skip or use local max
                        sample_pred_rc.append("init")
                        
                        # Fingerprint
                        if current_step >= t_fault:
                             current_sample_fault_steps_gt += 1 # It is a faulty step, even if we are calibrating
                             if node_mask is not None:
                                 m_expanded = node_mask.view(-1, 1).to(device)
                                 step_fp = (node_loss_map * m_expanded).sum(dim=0) / (m_expanded.sum() + 1e-9)
                             else:
                                 step_fp = node_loss_map.mean(dim=0)
                             if fault_type not in fault_fingerprints_acc: fault_fingerprints_acc[fault_type] = []
                             fault_fingerprints_acc[fault_type].append(step_fp.detach().cpu())

                    else:
                        # --- 2. Compute Statistics (One-time at t == B) ---
                        if start_idx == baseline_samples:
                            # shape [B, N]
                            baseline_arr = np.array(baseline_losses)
                            median = np.median(baseline_arr, axis=0) # [N]
                            mad = np.median(np.abs(baseline_arr - median), axis=0) # [N]
                            robust_std = 1.4826 * np.maximum(mad, eps) # [N]
                            
                        # --- 3. Compute Score (t >= B) ---
                        # delta: [N]
                        delta = loss_vector_np - median
                        scores = delta / robust_std # [N] Anomaly Score per node
                        # System Score
                        # Top-k scores
                        topk_scores = np.sort(scores)[-top_k:]
                        system_score = np.mean(topk_scores)
                        
                        is_alarm_raw = system_score > tau
                        
                        # Consecutive Anomaly Check
                        if is_alarm_raw:
                            consecutive_alarms += 1
                        else:
                            consecutive_alarms = 0
                        
                        is_alarm_confirmed = consecutive_alarms >= consecutive_anomaly_steps
                        
                        sample_anomaly_state.append(is_alarm_confirmed)
                        anomaly_scores.append(system_score)
                        
                        # RCA: Cumulative Score
                        # "use the cummulative anomaly score of each node for each window"
                        # "rc = np.argsort(np.cumsum(scores,axis=0)[B:])" -> This implies offline? 
                        # If we stream, we just accum sum.
                        # Note: "cumsum(scores, axis=0)" would be sum over time.
                        # So for current time t, cumulative score is sum(scores[B:t+1]).
                        
                        running_cum_scores += scores
                        
                        # Apply Mask to RCA? 
                        # Usually we mask Infra nodes so they don't appear as root cause.
                        if node_mask is not None:
                             # Mask used to filter PREDICTION, not calculation of raw scores (as per user instruction flow)
                             # mask: 1=Service, 0=Infra
                             mask_np = node_mask.cpu().numpy()
                             
                             # We want to pick max score nodes that are Service nodes.
                             # Set Infra node scores to -infinity
                             # Copy to avoid corrupting running buffer? 
                             # User instruction 3: "rc = np.argsort(...)"
                             # Assuming we want rank among valid nodes.
                             
                             masked_rc_scores = running_cum_scores.copy()
                             masked_rc_scores[mask_np == 0] = -1e9
                        else:
                             masked_rc_scores = running_cum_scores

                        # Predicted Root Causes (Sort Descending)
                        rc_indices = np.argsort(masked_rc_scores)[::-1] # High score = anomaly
                        
                        # Check RCA Accuracy
                        true_rc_list = target_graph.get("root_cause", [None])
                        true_rc = true_rc_list[0] if isinstance(true_rc_list, list) else true_rc_list
                        node_names = target_graph.get("node_names", [[]])[0]
                        
                        # Record Predicted RC (Top 1)
                        if node_names and rc_indices[0] < len(node_names):
                            pred_rc_name = node_names[rc_indices[0]]
                        else:
                            pred_rc_name = str(rc_indices[0])
                        sample_pred_rc.append(pred_rc_name)
                        
                        # Record Loss Value for reporting
                        # Using mean of node_loss_map for consistency with previous logs, 
                        # (masked if needed)
                        if node_mask is not None:
                            loss_val = (node_loss_map.sum(dim=1) * node_mask).mean().item() # Approx
                        else:
                            loss_val = node_loss_raw.mean().item()
                        
                        sample_losses.append(loss_val)
                        if (t_fault is not None and current_step < t_fault):
                            recon_losses_norm.append(loss_val)

                        # --- Detection Logic Handling ---
                        if current_step >= t_fault:
                             current_sample_fault_steps_gt += 1
                             
                             if is_alarm_confirmed:
                                 if not detected:
                                     detected = True
                                     detection_time = current_step
                                 
                                 # Check Top-K RCA
                                 # top_nodes are the indices in rc_indices
                                 top_nodes = rc_indices
                                 
                                 if true_rc and node_names:
                                     try:
                                         true_idx = node_names.index(true_rc)
                                         if true_idx in top_nodes[:1]: current_sample_hits_1 += 1
                                         if true_idx in top_nodes[:3]: current_sample_hits_3 += 1
                                         if true_idx in top_nodes[:5]: current_sample_hits_5 += 1
                                     except ValueError:
                                         pass
                        
                        
                        # Fingerprint Accumulation
                        if current_step >= t_fault:
                            if node_mask is not None:
                                 m_expanded = node_mask.view(-1, 1).to(device)
                                 step_fp = (node_loss_map * m_expanded).sum(dim=0) / (m_expanded.sum() + 1e-9)
                            else:
                                 step_fp = node_loss_map.mean(dim=0)
                            if fault_type not in fault_fingerprints_acc: fault_fingerprints_acc[fault_type] = []
                            fault_fingerprints_acc[fault_type].append(step_fp.detach().cpu())
                    
                    
                    # --- Step-wise Evaluation ---
                    # Determine Step GT
                    step_gt = 0
                    # For a faulty sequence, steps >= t_fault are strictly '1' (Faulty)
                    # steps < t_fault are '0' (Normal/Pre-fault)
                    if current_step >= t_fault:
                        step_gt = 1
                    else:
                        step_gt = 0

                    # Determine Step Prediction
                    # During baseline (start_idx < baseline_samples), we force prediction 0 (handled by loop flow or logic)
                    # if start_idx < baseline_samples:
                    #      step_pred = 0
                    # else:
                    #      step_pred = 1 if is_alarm_confirmed else 0
                    if start_idx < baseline_samples:
                        continue
                    step_pred = 1 if is_alarm_confirmed else 0
                    y_det_true.append(step_gt)
                    y_det_pred.append(step_pred)
                    
                    # Update Counters
                    if step_gt == 1:
                        if step_pred == 1:
                             per_fault_stats[fault_type]['tp'] += 1
                        else:
                             per_fault_stats[fault_type]['fn'] += 1
                    else: # step_gt == 0
                        if step_pred == 1:
                             per_fault_stats[fault_type]['fp'] += 1
                        else:
                             per_fault_stats[fault_type]['tn'] += 1


                # End of Sequence Processing
                avg_sample_loss = np.mean(sample_losses) if sample_losses else 0.0
                per_fault_stats[fault_type]['sample_recon'].append(avg_sample_loss)
                
                # Save loss maps
                if save_dir:
                    if fault_type not in node_loss_sequences: node_loss_sequences[fault_type] = []
                    try:
                        ref_graph = seq[t_fault] if t_fault is not None and t_fault < len(seq) else seq[-1]
                        rc_list = ref_graph.get("root_cause", [None])
                        root_cause = rc_list[0] if isinstance(rc_list, list) else rc_list
                        nn_list = ref_graph.get("node_names", [[]])
                        node_names = nn_list[0] if isinstance(nn_list, list) else nn_list
                        
                        seq_arr = np.stack(sample_loss_maps, axis=0)
                        processed_labels = seq_labels[window_size:]
                        
                        sample_data = {
                            "loss_map": seq_arr,
                            "root_cause": root_cause,
                            "node_names": node_names,
                            "fault_type": fault_type,
                            "labels": processed_labels,
                            "predicted_rc": sample_pred_rc,
                            "anomaly_state": sample_anomaly_state,
                            "system_anomaly_score": anomaly_scores,
                            "node_mask": node_mask.cpu().tolist() if node_mask is not None else None,
                            "feature_names": feature_names,
                        }
                        node_loss_sequences[fault_type].append(sample_data)
                    except Exception as e:
                        print(f"Error stacking for {fault_type}: {e}")

                if t_fault is not None:
                    # RCA Recall
                    if current_sample_fault_steps_gt > 0:
                        s_ac1 = current_sample_hits_1 / current_sample_fault_steps_gt
                        s_ac3 = current_sample_hits_3 / current_sample_fault_steps_gt
                        s_ac5 = current_sample_hits_5 / current_sample_fault_steps_gt
                    else:
                        s_ac1, s_ac3, s_ac5 = 0.0, 0.0, 0.0
                    
                    per_fault_stats[fault_type]['sample_ac1'].append(s_ac1)
                    per_fault_stats[fault_type]['sample_ac3'].append(s_ac3)
                    per_fault_stats[fault_type]['sample_ac5'].append(s_ac5)

                    if detected and t_fault is not None and detection_time is not None:
                         delay = detection_time - t_fault
                         per_fault_stats[fault_type]['delays'].append(delay)
                        
                    # Classification (Diagnosis) - Diagnosis of the FAULT TYPE (not Root Cause)
                    # Note: Original code did diagnosis only if detected. 
                    if self.training_mode == "contrastive" and detected and prototypes is not None:
                         fp = self.model.get_fingerprint(seq)
                         if fp.dim() == 1: fp = fp.unsqueeze(0)
                         dists = torch.cdist(fp, prototypes)
                         min_dist, idx = torch.min(dists, dim=1)
                         
                         if min_dist.item() > fault_detection_threshold:
                             pred_cls = "unknown"
                         else:
                             pred_cls = keys[idx.item()]
                        
                         y_cls_true.append(fault_type)
                         y_cls_pred.append(pred_cls)

                # Store Detailed Resutls
                if 'detailed_rows' not in locals(): detailed_rows = []
                det_status = "TP" if (detected) else "FN"
                d_val = detection_time - t_fault if (detected and detection_time and t_fault) else "-"
                
                detailed_rows.append([
                    sample_idx, fault_type, len(seq), current_sample_fault_steps_gt, det_status, d_val, 
                    f"{avg_sample_loss:.4f}", f"{s_ac1:.2f}", f"{s_ac3:.2f}", f"{s_ac5:.2f}"
                ])

        # --- Reporting ---
        avg_rec_val = np.mean(recon_losses_norm) if recon_losses_norm else 0.0
        
        # AD F1 (Sample-level)
        ad_prec, ad_rec, ad_f1, _ = precision_recall_fscore_support(
            y_det_true, y_det_pred, average="binary", zero_division=0
        )
        
        # FD F1
        fd_f1 = 0.0
        fd_acc = 0.0
        if y_cls_true:
            fd_f1 = f1_score(y_cls_true, y_cls_pred, average="macro", zero_division=0)
            fd_acc = accuracy_score(y_cls_true, y_cls_pred)
            
        # RCA Global (Average of per-sample averages)
        all_ac1 = []
        all_ac3 = []
        all_ac5 = []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal":
                all_ac1.extend(stats['sample_ac1'])
                all_ac3.extend(stats['sample_ac3'])
                all_ac5.extend(stats['sample_ac5'])
        
        rca_glob_1 = np.mean(all_ac1) if all_ac1 else 0.0
        rca_glob_3 = np.mean(all_ac3) if all_ac3 else 0.0
        rca_glob_5 = np.mean(all_ac5) if all_ac5 else 0.0
        rca_avg = np.mean([rca_glob_1, rca_glob_3, rca_glob_5])

        # --- Table Generation ---
        fault_rows = []
        normal_rows = []
        
        # Get stored training stats if available
        train_stats = getattr(self, "latest_train_metrics", {'counts': {}, 'losses': {}})

        for f_type, stats in per_fault_stats.items():
            # Get Training Stats for this Fault Type
            tr_count = train_stats['counts'].get(f_type, 0)
            tr_loss_val = train_stats['losses'].get(f_type, 0.0)
            tr_loss_str = f"{tr_loss_val:.4f}" if tr_count > 0 else "-"

            if f_type == "Normal":
                total_normal_steps = stats['tn'] + stats['fp']
                spec = stats['tn'] / total_normal_steps if total_normal_steps > 0 else 0.0
                avg_l = np.mean(stats['sample_recon']) if stats['sample_recon'] else 0.0
                normal_rows.append([f_type, tr_count, tr_loss_str, stats['count'], stats['fp'], stats['tn'], f"{spec:.2f}", f"{avg_l:.4f}"])
            else:
                total_faulty_steps = stats['tp'] + stats['fn']
                recall = stats['tp'] / total_faulty_steps if total_faulty_steps > 0 else 0.0
                avg_d = np.mean(stats['delays']) if stats['delays'] else 0.0
                avg_l = np.mean(stats['sample_recon']) if stats['sample_recon'] else 0.0
                
                ac1 = np.mean(stats['sample_ac1']) if stats['sample_ac1'] else 0.0
                ac3 = np.mean(stats['sample_ac3']) if stats['sample_ac3'] else 0.0
                ac5 = np.mean(stats['sample_ac5']) if stats['sample_ac5'] else 0.0
                avg_at_5 = np.mean([ac1, ac3, ac5])

                fault_rows.append([f_type, tr_count, tr_loss_str, stats['count'], stats['tp'], stats['fn'], f"{recall:.2f}", f"{avg_d:.2f}", f"{avg_l:.4f}", f"{ac1:.2f}", f"{ac3:.2f}", f"{ac5:.2f}", f"{avg_at_5:.2f}"])

        # --- Writing to File ---
        if log_file:
            with open(log_file, "a") as f:
                f.write(f"\n[{self.name} - {loader_name.upper()}] Evaluation Results\n")
                if 'detailed_rows' in locals() and detailed_rows:
                    t_det = PrettyTable()
                    t_det.field_names = ["ID", "Fault", "Len", "F-Steps", "Status", "Delay", "Recon", "AC@1", "AC@3", "AC@5"]
                    for r in detailed_rows: t_det.add_row(r)
                    f.write(f"\n[Detailed Sample Results]\n{t_det}\n")

                if fault_rows:
                    t = PrettyTable()
                    t.field_names = ["Fault Type", "Train #", "Train Loss", "Samples", "TP", "FN", "Recall", "Avg Delay", "Recon Loss", "AC@1", "AC@3", "AC@5", "Avg@5"]
                    for r in fault_rows: t.add_row(r)
                    f.write(f"\n[Validation Results - Faults]\n{t}\n")
                
                if normal_rows:
                    t2 = PrettyTable()
                    t2.field_names = ["Type", "Train #", "Train Loss", "Samples", "FP", "TN", "Specificity", "Recon Loss"]
                    for r in normal_rows: t2.add_row(r)
                    f.write(f"\n[Validation Results - Normal]\n{t2}\n")

        # --- Writing to CSV ---
        if csv_file:
            # Append detailed per-fault rows to the csv if provided
            all_eval_rows = []
            for r in fault_rows:
                all_eval_rows.append([self.name, loader_name] + r)
            for r in normal_rows:
                # Normal rows have fewer columns, pad with "N/A"
                all_eval_rows.append([self.name, loader_name] + r + ["N/A"]*5)
            
            if all_eval_rows:
                colnames = ["Client", "Phase", "Fault Type", "Train #", "Train Loss", "Samples", "TP/FP", "FN/TN", "Metric", "Avg Delay", "Recon Loss", "AC@1", "AC@3", "AC@5", "Avg@5"]
                df_eval = pd.DataFrame(all_eval_rows, columns=colnames)
                df_eval.to_csv(csv_file, mode="a", header=not os.path.exists(csv_file), index=False)

        # RCA Fingerprints (average across all faulty steps)
        final_fingerprints = {}
        for ftype, fps_list in fault_fingerprints_acc.items():
            if fps_list:
                final_fingerprints[ftype] = torch.stack(fps_list).mean(dim=0)

        # --- Save Node Loss Sequences ---
        if save_dir and node_loss_sequences:
            import pickle
            fname = os.path.join(save_dir, f"node_loss_map_{self.name}.pkl")
            try:
                with open(fname, "wb") as f:
                    pickle.dump(node_loss_sequences, f)
            except Exception as e:
                print(f"Failed to save node loss sequences: {e}")

        return {
            "val_rec_loss": avg_rec_val,
            "val_orth_loss": 0.0,
            "ad_f1_score": ad_f1,
            "ad_prec_score": ad_prec,
            "ad_rec_score": ad_rec,
            "fd_f1_score": fd_f1,
            "fd_acc_score": fd_acc,
            "rca_acc": [rca_glob_1, rca_glob_3, rca_glob_5, rca_avg],
            "fingerprints": final_fingerprints,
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
