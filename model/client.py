import torch
import numpy as np
import torch.nn.functional as F
import os
import pandas as pd
from typing import List
from torch_geometric.utils import dropout_edge
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score
from prettytable import PrettyTable

class RCAClient:
    def __init__(
        self,
        node_models: List,      # List[NodeLocalModel | NodeDummyModel], one per node
        client_id,
        client_name,
        train_size,
        dataLoader,
        node_optimizers: List,  # List[Optimizer], one per node
        args,
    ):
        self.node_models = {name:m.to(args.device) for name, m in node_models.items()}
        self.node_optimizers = node_optimizers
        self.id = client_id
        self.name = client_name
        self.train_size = train_size
        self.dataLoader = dataLoader
        self.args = args

        self.train_stats = {
            "trainLosses": [],
            "valLosses": [],
            "testLosses": [],
        }
        self.logged_train_stats = False  # Track if we have logged dataset info

    def local_train(self, local_epoch):
        """
        Per-node training:
        For each sliding window step, each NodeLocalModel is trained independently
        on only its own node's feature slice.
        Phase A (Normal Data): Backprop updates.
        """
        train_loader = self.dataLoader["train"]
        device = self.args.device
        num_nodes = len(self.node_models)

        for m in self.node_models.values():
            m.train()

        for ep in range(local_epoch):
            batch_loss_rec = 0
            batch_count = 0

            train_fault_counts = {}
            train_fault_losses = {}

            for sample in train_loader:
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
                except Exception:
                    ft = "Unknown"

                if ep == 0:
                    train_fault_counts[ft] = train_fault_counts.get(ft, 0) + 1
                    if ft not in train_fault_losses:
                        train_fault_losses[ft] = []

                # Identify the Transition Point (t_i)
                labels = [g.y[0].item() for g in seq_on_device]
                try:
                    t_i = labels.index(1)
                except ValueError:
                    t_i = len(seq_on_device)  # All normal

                window_size = self.args.window_size
                current_sample_loss_sum = 0
                current_sample_steps = 0

                # ============================================================
                # PHASE A: REPRESENTATION LEARNING on Normal Data
                # ============================================================
                if t_i > window_size:
                    normal_seq = seq_on_device[:t_i]
                    max_start = len(normal_seq) - window_size - 1

                    for start_idx in range(max_start):
                        input_window = normal_seq[start_idx : start_idx + window_size]
                        target_graph = normal_seq[start_idx + window_size]

                        step_loss = 0.0
                        trained_nodes = 0

                        # Read node masks (1=service, 0=infra) from first graph in sequence
                        node_info = input_window[0].get("node_info", None)

                        # --- Train each SERVICE node model independently ---
                        for node_name in self.node_models:
                            node_model = self.node_models[node_name]
                            node_opt = self.node_optimizers[node_name]
                            node_idx = node_info[node_name][0][0] 
                            # Slice this node's features across the window
                            node_window = [g.x[node_idx] for g in input_window]  # list of [F]
                            node_target = target_graph.x[node_idx]               # [F]

                            node_opt.zero_grad()
                            pred = node_model(node_window)                        # [F]
                            loss = F.mse_loss(pred, node_target)

                            if self.args.model != "per_node_dummy":
                                loss.backward()
                                node_opt.step()

                            step_loss += loss.item()
                            trained_nodes += 1

                        avg_node_loss = step_loss / max(1, trained_nodes)
                        batch_loss_rec += avg_node_loss
                        batch_count += 1
                        current_sample_loss_sum += avg_node_loss
                        current_sample_steps += 1

                if ep == 0 and current_sample_steps > 0:
                    avg_s_loss = current_sample_loss_sum / current_sample_steps
                    train_fault_losses[ft].append(avg_s_loss)

            # End of Epoch Stats
            avg_rec = batch_loss_rec / max(1, batch_count)
            self.train_stats["trainLosses"].append(avg_rec)

            losses_to_store = {}
            for ft, loss_list in train_fault_losses.items():
                losses_to_store[ft] = np.mean(loss_list) if loss_list else 0.0

            self.latest_train_metrics = {
                "counts": train_fault_counts,
                "losses": losses_to_store,
            }

    def evaluate(
        self,
        loader_name="val",
        top_k=3,
        baseline_samples=3,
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
        for m in self.node_models.values():
            m.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]

        fault_fingerprints_acc = {} # Collect feature-wise recon errors for fingerprints
        
        # storage for node_loss_map sequences
        node_loss_sequences = {}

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
                    node_mask = torch.tensor(node_mask[0]).to(device)
                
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
                sample_preds = []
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
                
                num_nodes = len(self.node_models)

                for start_idx in range(max_start):
                    current_step = start_idx + window_size

                    input_window = seq[start_idx : current_step]
                    target_graph = seq[current_step]
                    node_info = input_window[0].get("node_info", None)

                    # --- Per-node inference; stack back to [N, F] ---
                    # Infra nodes (mask=0) get identity prediction → zero loss,
                    # so they don't pollute anomaly scores or RCA ranking.
                    # _masks_attr = seq[start_idx].get("node_masks", None)
                    # if _masks_attr is not None:
                        # _inf_mask =_masks_attr[0]
                    # else:
                        # _inf_mask = [1] * len(self.node_models)

                    node_loss_raw = []
                    node_recons = []
                    for node_name, node_model in self.node_models.items():
                        node_idx = node_info[node_name][0][0]
                        node_window = [g.x[node_idx] for g in input_window]  # list of [F]
                        recon = node_model(node_window)
                        node_recons.append(recon)
                        node_loss_raw.append(F.mse_loss(recon, target_graph.x[node_idx], reduction="none"))
                                  # [F]
                    node_loss_raw = torch.stack(node_loss_raw, dim=0)                    # [N, F]
                    node_recons = torch.stack(node_recons, dim=0)                    # [N, F]

                    # shape: [N, F]  — identical to the original centralized output

                    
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
                    sample_loss_maps.append(loss_vector_np) # [N, F]
                    sample_preds.append(node_recons.detach().cpu().numpy())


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

                        continue

                    # --- 2. Compute Statistics (One-time at t == B) ---
                    # if start_idx == baseline_samples:
                    #     # shape [B, N]
                    #     baseline_arr = np.array(baseline_losses)
                    #     median = np.median(baseline_arr, axis=0) # [N]
                    #     mad = np.median(np.abs(baseline_arr - median), axis=0) # [N]
                    #     robust_std = 1.4826 * np.maximum(mad, eps) # [N]
                        
                    # --- 3. Compute Score (t >= B) ---
                    # delta: [N]
                    # delta = loss_vector_np - median
                    # scores = delta / robust_std # [N] Anomaly Score per node
                    scores = loss_vector_np
                    # System Score
                    # Top-k scores
                    topk_scores = np.sort(scores.mean(axis=1))[-top_k:]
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
                    rc_indices = np.argsort(masked_rc_scores.sum(axis=1))[::-1] # High score = anomaly
                    
                    # Check RCA Accuracy
                    true_rc_list = target_graph.get("root_cause", [None])
                    true_rc = true_rc_list[0] if isinstance(true_rc_list, list) else true_rc_list
                    node_names = [name for name,value in target_graph['node_info'].items() if value[0][1] == 1]
                    
                    # Record Predicted RC (Top 1)
                    if node_names and rc_indices[0] < len(node_names):
                        pred_rc_name = node_names[rc_indices[0]]
                    else:
                        pred_rc_name = str(rc_indices[0])
                    sample_pred_rc.append(pred_rc_name)
                    

                    loss_val = node_loss_raw.mean().item()
                    
                    if (t_fault is not None and current_step < t_fault):
                        recon_losses_norm.append(loss_val)
                    sample_losses.append(loss_val)

                    # Update final RC indices for this step (will keep the last one after loop)
                    final_rc_indices = rc_indices
                    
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
                    
                    
                    # # Fingerprint Accumulation
                    # if current_step >= t_fault:
                    #     if node_mask is not None:
                    #          m_expanded = node_mask.view(-1, 1).to(device)
                    #          step_fp = (node_loss_map * m_expanded).sum(dim=0) / (m_expanded.sum() + 1e-9)
                    #     else:
                    #          step_fp = node_loss_map.mean(dim=0)
                    #     if fault_type not in fault_fingerprints_acc: fault_fingerprints_acc[fault_type] = []
                    #     fault_fingerprints_acc[fault_type].append(step_fp.detach().cpu())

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
                        seq_arr = np.stack(sample_loss_maps, axis=0)
                        pred_arr = np.stack(sample_preds, axis=0)
                        input_arr = np.stack([g.x.detach().cpu().numpy() for g in seq], axis=0)
                        processed_labels = seq_labels[window_size:]
                        
                        sample_data = {
                            "loss_map": seq_arr,
                            "predictions": pred_arr,
                            "original_input": input_arr,
                            "run": sample[0]['run'],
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


                y_det_true.append(1)
                # RCA Recall - BASED ON LAST STEP ONLY
                # We check if the LAST STEP was a faulty step. If so, we evaluate RCA on the final_rc_indices.
                # If the sequence ended before fault, or 
                # if the loop finished, final_rc_indices holds the last prediction.
                
                s_ac1, s_ac3, s_ac5 = 0.0, 0.0, 0.0

                # Check if we have a valid last prediction and if the last step was indeed part of the fault window
                # (Strictly speaking, if it's a fault sequence, we want to know if we diagnosed it by the end)
                
                if final_rc_indices is not None and true_rc and node_names:
                    try:
                            true_idx = node_names.index(true_rc)
                            # Check rank in LAST step's prediction
                            if true_idx in final_rc_indices[:1]: s_ac1 = 1.0
                            if true_idx in final_rc_indices[:3]: s_ac3 = 1.0
                            if true_idx in final_rc_indices[:5]: s_ac5 = 1.0
                    except ValueError:
                            pass
                
                per_fault_stats[fault_type]['sample_ac1'].append(s_ac1)
                per_fault_stats[fault_type]['sample_ac3'].append(s_ac3)
                per_fault_stats[fault_type]['sample_ac5'].append(s_ac5)

                if detected:
                    y_det_pred.append(1)
                    per_fault_stats[fault_type]['tp'] += 1
                    if detection_time is not None and t_fault is not None:
                        delay = detection_time - t_fault
                        per_fault_stats[fault_type]['delays'].append(delay)
                else:
                    y_det_pred.append(0)
                    per_fault_stats[fault_type]['fn'] += 1
                    
                # Store Detailed Resutls
                if 'detailed_rows' not in locals(): detailed_rows = []
                det_status = "TP" if (detected) else "FN"
                d_val = detection_time - t_fault if (detected and detection_time and t_fault) else "-"
                
                detailed_rows.append([
                    sample_idx, fault_type, sample[0]['run'], sample[0]['root_cause'],len(seq), current_sample_fault_steps_gt, det_status, d_val, 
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
                    t_det.field_names = ["ID", "Fault", "Run", "Root Cause", "Len", "F-Steps", "Status", "Delay", "Recon", "AC@1", "AC@3", "AC@5"]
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
        """
        Return a list of per-node state dicts (all weights — per-node models
        have no private/public split, so we share everything if FL is enabled).
        """
        return [m.state_dict() for m in self.node_models]

    def set_public_weights(self, global_state_dicts):
        """
        Load per-node state dicts received from the server.
        global_state_dicts: list of state_dicts, one per node.
        """
        for m, sd in zip(self.node_models, global_state_dicts):
            m.load_state_dict(sd)
