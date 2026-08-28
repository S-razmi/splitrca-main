import random
import torch
import numpy as np
import torch.nn.functional as F
import os
import pandas as pd
from typing import List
from sklearn.metrics import precision_recall_fscore_support
from prettytable import PrettyTable

from model.ablation import AblationConfig
from model.graph import build_graph_and_rank, build_microservice_graph, pagerank
from model.rca import rank_root_causes as _rca_rank

# ---------------------------------------------------------------------------
# Golden-signal feature categorisation — explicit per-feature lookup
# ---------------------------------------------------------------------------
# Features are grouped by golden signal.  Any name not listed here falls
# into "other" and is excluded from scoring.
# _FEATURE_CATEGORY: dict = {
#     # ---- Latency -----------------------------------------------------------
#     "istio-latency-50": "latency",
#     "istio-latency-90": "latency",
#     "istio-latency-95": "latency",
#     "istio-latency-99": "latency",
#     "latency-50": "latency",
#     "latency-90": "latency",
#     "trace-lat-mean": "latency",
#     "trace-lat-cv": "latency",
#     "trace-lat-p95": "latency",
#     "trace-lat-p99": "latency",
#     "trace-in-edge-p95": "latency",
#     "trace-in-edge-cv": "latency",
#     "trace-out-edge-p95": "latency",
#     "trace-out-edge-cv": "latency",
#     "trace-cp-ratio": "latency",
#     "trace-cp-contribution": "latency",
#     # ---- Errors ------------------------------------------------------------
#     "container-network-transmit-packets-dropped-total": "errors",
#     "container-network-receive-packets-dropped-total": "errors",
#     "container-network-transmit-errors-total": "errors",
#     "container-network-receive-errors-total": "errors",
#     "node-network-transmit-errs-total": "errors",
#     "node-network-receive-errs-total": "errors",
#     "node-network-transmit-drop-total": "errors",
#     "node-network-receive-drop-total": "errors",
#     "istio-error-total": "errors",
#     "container-memory-failures-total": "errors",
#     "template_entropy": "errors",
#     "num_templates": "errors",
#     "error": "errors",
#     # ---- Traffic -----------------------------------------------------------
#     "trace": "traffic",
#     "trace-reqcount": "traffic",
#     "trace-in-edge-reqcount": "traffic",
#     "trace-out-edge-reqcount": "traffic",
#     "istio-request-total": "traffic",
#     "istio-bytes-50": "traffic",
#     "istio-bytes-90": "traffic",
#     "istio-bytes-95": "traffic",
#     "istio-bytes-99": "traffic",
#     "container-network-receive-bytes-total": "traffic",
#     "container-network-transmit-bytes-total": "traffic",
#     "container-network-receive-packets-total": "traffic",
#     "container-network-transmit-packets-total": "traffic",
#     "container-fs-reads-total": "traffic",
#     "container-fs-writes-total": "traffic",
#     "container-fs-reads-bytes-total": "traffic",
#     "container-fs-writes-bytes-total": "traffic",
#     "node-disk-reads-completed-total": "traffic",
#     "node-disk-writes-completed-total": "traffic",
#     "node-disk-read-bytes-total": "traffic",
#     "node-disk-written-bytes-total": "traffic",
#     "node-network-receive-packets-total": "traffic",
#     "node-network-transmit-packets-total": "traffic",
#     "diskio": "traffic",
#     "workload": "traffic",
#     "log_volume": "traffic",
#     # ---- Saturation --------------------------------------------------------
#     "node-cpu-seconds-total": "saturation",
#     "container-cpu-user-seconds-total": "saturation",
#     "container-cpu-system-seconds-total": "saturation",
#     "container-cpu-usage-seconds-total": "saturation",
#     "container-spec-cpu-quota": "saturation",
#     "container-memory-swap": "saturation",
#     "container-memory-working-set-bytes": "saturation",
#     "container-memory-max-usage-bytes": "saturation",
#     "container-memory-cache": "saturation",
#     "container-memory-rss": "saturation",
#     "container-memory-mapped-file": "saturation",
#     "container-memory-usage-bytes": "saturation",
#     "container-spec-memory-limit-bytes": "saturation",
#     "node-memory-active-bytes": "saturation",
#     "node-memory-inactive-bytes": "saturation",
#     "container-sockets": "saturation",
#     "container-blkio-device-usage-total": "saturation",
#     "cpu": "saturation",
#     "mem": "saturation",
#     "socket": "saturation",
# }


# def categorize_features(feature_names: list) -> dict:
#     """Return {category: [feature_indices]} for the four golden signals plus other.

#     Lookup is against the explicit _FEATURE_CATEGORY table; unknown features
#     go to "other" and are excluded from anomaly scoring.
#     """
#     result: dict = {
#         "latency": [],
#         "errors": [],
#         "traffic": [],
#         "saturation": [],
#         "other": [],
#     }
#     for i, name in enumerate(feature_names):
#         cat = _FEATURE_CATEGORY.get(name, "other")
#         result[cat].append(i)
#     return result


class RCAClient:
    def __init__(
        self,
        node_models: List,  # List[NodeLocalModel | NodeDummyModel], one per node
        client_id,
        client_name,
        train_size,
        dataLoader,
        node_optimizers: List,  # List[Optimizer], one per node
        node_registry: List,  # Ordered list of ALL service node names in the training set
        args,
        split_report: str = None,
        node_feature_indices: dict = None,  # {node_name: [feat_idx, ...]} — per-node available features
    ):
        self.node_models = {name: m.to(args.device) for name, m in node_models.items()}
        self.node_optimizers = node_optimizers
        self.node_registry = (
            node_registry  # stable global ordering; index i == registry[i]
        )
        self.id = client_id
        self.name = client_name
        self.train_size = train_size
        self.dataLoader = dataLoader
        self.args = args
        self.split_report = split_report  # human-readable train/val/test sample table
        # Per-node feature indices: only the features available for each node are used.
        # Empty dict means all features are used for every node (backward-compat fallback).
        self.node_feature_indices = node_feature_indices or {}

        self.train_stats = {
            "trainLosses": [],
            "valLosses": [],
            "testLosses": [],
        }
        self.logged_train_stats = False  # Track if we have logged dataset info
        self.feature_category_indices = None  # set lazily from first feature_names seen

    def train(self, local_epoch):
        """
        Per-node training:
        For each sliding window step, each NodeLocalModel is trained independently
        on only its own node's feature slice.
        Phase A (Normal Data): Backprop updates.
        """
        train_loader = self.dataLoader["train"]
        device = self.args.device
        # num_nodes = len(self.node_models)

        for m in self.node_models.values():
            m.train()

        for ep in range(2):
            batch_loss_rec = 0
            batch_count = 0

            train_fault_counts = {}
            train_fault_losses = {}

            for sample in train_loader:
                sample = sample[0]
                x = sample.x.to(device)
                # --- Identify Fault Type ---
                try:
                    t_f = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
                except:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )
                ft = sample.fault_type

                if ep == 0:
                    train_fault_counts[ft] = train_fault_counts.get(ft, 0) + 1
                    if ft not in train_fault_losses:
                        train_fault_losses[ft] = []

                window_size = self.args.window_size
                current_sample_loss_sum = 0
                current_sample_steps = 0

                # ============================================================
                # PHASE A: REPRESENTATION LEARNING on Normal Data
                # ============================================================
                normal_seq = x[: t_f - 10]
                input_windows = normal_seq.unfold(0, window_size, 1).permute(
                    [0, 3, 1, 2]
                )

                # max_start = (
                #     len(normal_seq) - window_size
                # )  # same boundary as evaluate()

                # Read node masks (1=service, 0=infra) from first graph in sequence
                node_info = sample.node_info

                total_loss = 0.0
                trained_nodes = 0

                # --- Train each SERVICE node model independently ---
                # Skip nodes absent from this sample's node_info (don't penalise them)

                for node_name in self.node_models:
                    if node_name not in node_info:
                        continue  # node not present in this sample → skip
                    node_model = self.node_models[node_name]
                    node_opt = self.node_optimizers[node_name]
                    node_idx = node_info[node_name][0]
                    feat_idx = self.node_feature_indices.get(node_name)
                    # Slice this node's features across the window
                    node_opt.zero_grad()
                    mu, cov = node_model(
                        input_windows[:, :, node_idx, feat_idx]
                    )  # [f_n] or [F]
                    dist = torch.distributions.MultivariateNormal(
                        loc=mu[:-1], covariance_matrix=cov[:-1]
                    )

                    nll = -dist.log_prob(normal_seq[window_size:, node_idx, feat_idx])

                    loss = nll.mean()

                    # # if self.args.model != "dummy":
                    # loss.backward()
                    loss.backward()

                    # Check gradients BEFORE optimizer update
                    for name, p in node_model.named_parameters():
                        if p.grad is not None:
                            if not torch.isfinite(p.grad).all():
                                print(f"INVALID GRADIENT: {node_name}.{name}")
                                print(
                                    "grad min:",
                                    p.grad.nan_to_num().min().item(),
                                    "grad max:",
                                    p.grad.nan_to_num().max().item(),
                                )
                                raise RuntimeError("Gradient became NaN/Inf")

                    # Check gradient magnitude
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        node_model.parameters(), max_norm=5.0
                    )

                    # print(f"{node_name}: grad norm = {grad_norm.item()}")

                    node_opt.step()

                    # Check parameters AFTER optimizer update
                    for name, p in node_model.named_parameters():
                        if not torch.isfinite(p).all():
                            print(f"PARAMETER CORRUPTED: {node_name}.{name}")
                            raise RuntimeError("Parameter became NaN/Inf")

                    # node_opt.step()

                    total_loss += loss.item()
                    trained_nodes += 1

                avg_node_loss = total_loss / max(1, trained_nodes)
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

    def calibrate(self, loader_name="val", num_samples=50):
        """
        Build a per-node calibration set of normal-period NLL values.

        Runs the trained node models (eval mode, no grad) over `num_samples`
        randomly selected sequences of `loader_name`, keeping only the
        pre-fault (normal) portion of each sequence's per-step NLL. The
        concatenated result is stored as self.calibration_set: [C, N]
        (N = len(node_registry)), consumed later by calibrate_values() in
        evaluate().
        """
        for m in self.node_models.values():
            m.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]
        window_size = self.args.window_size
        num_registry = len(self.node_registry)

        dataset_size = len(loader.dataset)
        rng = random.Random(self.args.seed)
        selected = set(rng.sample(range(dataset_size), min(num_samples, dataset_size)))

        calib_chunks = []
        with torch.no_grad():
            for sample_idx, sample in enumerate(loader):
                if sample_idx not in selected:
                    continue
                if not sample:
                    continue
                sample = sample[0]
                seq = sample.x.to(device)
                try:
                    t_fault = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
                except IndexError:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )

                input_window = seq.unfold(0, window_size, 1).permute([0, 3, 1, 2])
                node_info = sample.node_info

                per_step_nll = torch.zeros(
                    (seq.shape[0] - window_size, num_registry)
                ).to(device)

                for reg_idx, node_name in enumerate(self.node_registry):
                    if node_name not in node_info:
                        continue  # node not present in this sample → leave as zero
                    local_idx, _ = node_info[node_name]
                    node_model = self.node_models[node_name]
                    feat_idx = self.node_feature_indices[node_name]
                    mu, cov = node_model(input_window[:, :, local_idx, feat_idx])
                    dist = torch.distributions.MultivariateNormal(
                        loc=mu[:-1], covariance_matrix=cov[:-1]
                    )
                    nll = -dist.log_prob(seq[window_size:, local_idx, feat_idx])
                    per_step_nll[:, reg_idx] = nll

                per_step_nll = per_step_nll.cpu()
                pre_fault_steps = max(0, t_fault - window_size)
                calib_chunks.append(per_step_nll[:pre_fault_steps])

        if not calib_chunks:
            raise RuntimeError(
                f"calibrate(): no usable samples found in loader '{loader_name}'"
            )

        self.calibration_set = torch.cat(calib_chunks, dim=0)

    def evaluate(
        self,
        loader_name="val",
        ad_window=10,
        entropy_drop_thresh=0.4,
        mean_elev_thresh=2.0,
        std_elev_thresh=2.0,
        rca_lookback=0,
        ablation_config=None,
        percentile_q=95.0,
        log_file=None,
        csv_file=None,
        save_dir=None,
        use_gt_anomaly=False,
    ):
        """
        Unified Evaluation Method (Per-Sample).
        Uses golden-signal anomaly detection: entropy collapse + mean/std elevation
        per signal; alarm fires when >= signal_vote_threshold (AblationConfig) of 4 signals trigger.
        """
        for m in self.node_models.values():
            m.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]
        ablation_config = ablation_config or AblationConfig.from_args(self.args)
        _one_scalar = ablation_config.num_probe_channels == 1
        save_pickles = bool(getattr(self.args, "save_pickles", False))
        node_loss_sequences = {} if save_pickles and save_dir else None

        # 2. Stats Containers
        per_fault_stats = {}

        y_det_true = []  # per-timestep ground-truth: 1 if step is faulty, 0 if normal
        y_det_pred = []  # per-timestep prediction:   1 if alarm confirmed, 0 otherwise

        normal_nll = []
        node_nll_norm: dict = {name: [] for name in self.node_registry}

        with torch.no_grad():
            for sample_idx, sample in enumerate(loader):
                if not sample:
                    continue
                # Move to device
                sample = sample[0]
                seq = sample.x.to(device)
                feature_names = sample.feature_names
                seq_labels = sample.y
                try:
                    t_fault = (sample.y == 1).nonzero(as_tuple=True)[0][0].item()
                except:
                    raise RuntimeError(
                        f"No injection point for the sample {sample.root_cause, sample.fault_type, sample.run}"
                    )
                fault_type = sample.fault_type

                # Setup Stats Entry
                if fault_type not in per_fault_stats:
                    per_fault_stats[fault_type] = {
                        "tp": 0,
                        "fn": 0,
                        "fp": 0,
                        "tn": 0,
                        "delays": [],
                        "rca_ac1": [],
                        "rca_ac3": [],
                        "rca_ac5": [],
                        "rca_avg5": [],
                        "rca_entropy": [],
                        "sample_nll": [],
                        "count": 0,
                    }
                per_fault_stats[fault_type]["count"] += 1

                # Detection Loop
                window_size = self.args.window_size
                # max_start = len(seq) - window_size

                detected = False
                detection_time = None

                # --- Signal-based Anomaly Detection State ---
                input_window = seq.unfold(0, window_size, 1).permute([0, 3, 1, 2])
                node_info = sample.node_info
                num_registry = len(self.node_registry)

                # --- Per-node inference using the stable global registry ---
                feat_mask = torch.zeros(
                    (num_registry, seq.shape[2]), dtype=sample.node_feature_mask.dtype
                )
                mu_h = torch.zeros(
                    (seq.shape[0] - window_size, num_registry, seq.shape[2])
                ).to(device)
                std_h = torch.zeros(
                    (seq.shape[0] - window_size, num_registry, seq.shape[2])
                ).to(device)
                per_step_nll = torch.zeros(
                    (seq.shape[0] - window_size, num_registry)
                ).to(device)
                per_sample_loss = 0
                for reg_idx, node_name in enumerate(self.node_registry):
                    if node_name not in node_info:
                        # Node absent from this sample → left as zero recon/loss
                        continue
                    local_idx, _ = node_info[node_name]
                    feat_mask[reg_idx] = sample.node_feature_mask[local_idx]

                    node_model = self.node_models[node_name]
                    feat_idx = self.node_feature_indices[node_name]
                    mu, cov = node_model(
                        input_window[:, :, local_idx, feat_idx]
                    )  # [T, f_n]
                    dist = torch.distributions.MultivariateNormal(
                        loc=mu[:-1], covariance_matrix=cov[:-1]
                    )

                    nll = -dist.log_prob(seq[window_size:, local_idx, feat_idx])

                    loss = nll.mean()
                    per_sample_loss += loss.item()

                    mu_h[:, reg_idx, feat_idx] = mu[:-1]

                    std_h[:, reg_idx, feat_idx] = dist.stddev
                    per_step_nll[:, reg_idx] = nll

                per_step_nll = per_step_nll.cpu()

                calibrated_nll_hist = calibrate_values(
                    per_step_nll, self.calibration_set
                )
                num_steps = per_step_nll.shape[0]

                _pre_fault_steps = max(0, t_fault - window_size)
                normal_nll = per_step_nll[:_pre_fault_steps]

                for reg_idx, _nn in enumerate(self.node_registry):
                    if _nn not in node_info:
                        continue
                    node_nll_norm[_nn] = per_step_nll[:_pre_fault_steps, reg_idx]

                # TODO: check the per_set_nll find the earliest anomaly (either by comparing to )
                anomaly = find_anomalies(calibrated_nll_hist, thresh=0.95)

                # TODO: write rca function (pagerank using historical anomaly score)
                N = len(self.node_registry)
                adj = torch.ones(N, N) - torch.eye(N)
                root_cause = find_root_cause(calibrated_nll_hist, 0.85, adj)
                # TODO: take the output and report it

                # End of Sequence Processing
                avg_sample_nll = per_step_nll.mean()
                per_fault_stats[fault_type]["sample_nll"].append(avg_sample_nll)

                # --- RCA: rank root causes via the configured method ---
                _rca_ac1 = _rca_ac3 = _rca_ac5 = 0.0
                _rca_entropy = 0.0
                _rca_sample_data = None

                root_cause = sample.root_cause

                try:
                    processed_labels = seq_labels[window_size:]
                    _node_anomaly_scores = None
                    if (
                        running_cum_scores is not None
                        and self.feature_category_indices is not None
                    ):
                        _node_anomaly_scores = {}
                        for _ni, _nn in enumerate(node_names):
                            _node_anomaly_scores[_nn] = {
                                _cat: (
                                    float(running_cum_scores[_ni, _idx].mean())
                                    if _idx
                                    else None
                                )
                                for _cat, _idx in self.feature_category_indices.items()
                            }
                    # Trim loss_map to [trigger - rca_lookback, end) for RCA scoring.
                    # When use_gt_anomaly is set, trim from the ground-truth fault time.
                    _rca_ref_time = (
                        t_fault
                        if (use_gt_anomaly and t_fault is not None)
                        else detection_time
                    )
                    if _rca_ref_time is not None:
                        _det_buf_idx = _rca_ref_time - window_size
                        _rca_start = max(0, _det_buf_idx - rca_lookback)
                        _rca_loss_map = np.stack(sample_loss_maps[_rca_start:], axis=0)
                    else:
                        _rca_loss_map = np.stack(sample_loss_maps, axis=0)
                    _rca_sample_data = {
                        "loss_map": _rca_loss_map,
                        "run": sample.run,
                        "dataset": self.name,
                        "client": self.name,
                        "root_cause": root_cause,
                        "node_names": node_names,
                        "fault_type": fault_type,
                        "labels": processed_labels,
                        "predicted_rc": sample_pred_rc,
                        "anomaly_state": sample_anomaly_state,
                        "anomaly_scores": _node_anomaly_scores,
                        "feature_categories": self.feature_category_indices,
                        "node_info": node_info,
                        "feature_names": feature_names,
                        "scalar_mean_history": (list(mean_hist) if _one_scalar else []),
                        "scalar_std_history": (list(std_hist) if _one_scalar else []),
                        "scalar_entropy_history": (
                            list(scalar_entropy_hist) if _one_scalar else []
                        ),
                    }
                    rca_result = _rca_rank(_rca_sample_data, ablation_config)
                    rca_ranked = rca_result["ranked_nodes"]
                    _rca_ac1 = 1.0 if root_cause in rca_ranked[:1] else 0.0
                    _rca_ac3 = 1.0 if root_cause in rca_ranked[:3] else 0.0
                    _rca_ac5 = 1.0 if root_cause in rca_ranked[:5] else 0.0
                    entropy_vals = rca_result.get("entropy", {})
                    if entropy_vals:
                        _rca_entropy = float(np.mean(list(entropy_vals.values())))
                except Exception:
                    pass
                per_fault_stats[fault_type]["rca_ac1"].append(_rca_ac1)
                per_fault_stats[fault_type]["rca_ac3"].append(_rca_ac3)
                per_fault_stats[fault_type]["rca_ac5"].append(_rca_ac5)
                per_fault_stats[fault_type]["rca_avg5"].append(
                    np.mean([_rca_ac1, _rca_ac3, _rca_ac5])
                )
                per_fault_stats[fault_type]["rca_entropy"].append(_rca_entropy)

                if node_loss_sequences is not None and _rca_sample_data is not None:
                    if fault_type not in node_loss_sequences:
                        node_loss_sequences[fault_type] = []
                    try:
                        seq_arr = np.stack(sample_loss_maps, axis=0)
                        pred_arr = np.stack(sample_preds, axis=0)
                        input_arr = np.stack(
                            [g.x.detach().cpu().numpy() for g in seq], axis=0
                        )
                        norm_input_arr = np.stack(
                            [g.x.detach().cpu().numpy() for g in seq[window_size:]],
                            axis=0,
                        )
                        orig_input_arr = np.stack(
                            [
                                (g.x_orig if hasattr(g, "x_orig") else g.x)
                                .detach()
                                .cpu()
                                .numpy()
                                for g in seq[window_size:]
                            ],
                            axis=0,
                        )
                        sample_data = {
                            **_rca_sample_data,
                            "predictions": pred_arr,
                            "full_seq_input": input_arr,
                            "normalized_input": norm_input_arr,
                            "original_input": orig_input_arr,
                            "loss_map": seq_arr,
                        }
                        node_loss_sequences[fault_type].append(sample_data)
                    except Exception as e:
                        print(f"Error stacking for {fault_type}: {e}")

                # Per-sample TP/FN for the table (detection = at least one confirmed alarm in fault window)
                if detected:
                    delay = (
                        detection_time - t_fault
                    )  # steps from fault injection to first alarm
                    per_fault_stats[fault_type]["delays"].append(delay)
                else:
                    per_fault_stats[fault_type]["delays"].append(len(seq))

                # Store Detailed Resutls
                if "detailed_rows" not in locals():
                    detailed_rows = []
                det_status = "TP" if (detected) else "FN"
                d_val = (
                    detection_time - t_fault
                    if (detected and detection_time is not None and t_fault is not None)
                    else "-"
                )

                detailed_rows.append(
                    [
                        sample_idx,
                        fault_type,
                        sample.run,
                        sample.root_cause,
                        len(seq),
                        current_sample_fault_steps_gt,
                        det_status,
                        d_val,
                        f"{avg_sample_nll:.4f}",
                        f"{_rca_ac1:.2f}",
                        f"{_rca_ac3:.2f}",
                        f"{_rca_ac5:.2f}",
                    ]
                )

        # --- Reporting ---
        (
            avg_rec_val,
            ad_f1,
            ad_prec,
            ad_rec,
            avg_delay_steps,
            rca_glob_1,
            rca_glob_3,
            rca_glob_5,
            rca_avg,
            rca_macro_avg,
        ) = generate_global_statistics(
            normal_nll, y_det_true, y_det_pred, per_fault_stats
        )
        # --- Table Generation ---

        # Get stored training stats if available
        train_stats = getattr(
            self, "latest_train_metrics", {"counts": {}, "losses": {}}
        )
        normal_rows, fault_rows = generate_report_table(per_fault_stats, train_stats)
        # --- Writing to File ---
        if log_file:
            write_log(
                self.name, log_file, loader_name, detailed_rows, fault_rows, normal_rows
            )

        # --- Writing to CSV ---
        if csv_file:
            # Append detailed per-fault rows to the csv if provided
            write_csv_file(self.name, csv_file, loader_name, fault_rows, normal_rows)

        if node_loss_sequences:
            save_node_loss_map(self.name, loader_name, save_dir, node_loss_sequences)

        per_node_val_recon = {
            name: float(np.mean(losses)) if losses else float("inf")
            for name, losses in node_nll_norm.items()
        }

        return {
            "val_rec_loss": avg_rec_val,
            "ad_f1_score": ad_f1,
            "ad_prec_score": ad_prec,
            "ad_rec_score": ad_rec,
            "avg_delay_steps": avg_delay_steps,
            "rca_acc": [rca_glob_1, rca_glob_3, rca_glob_5, rca_avg],
            "rca_macro_avg5": rca_macro_avg,
            "per_node_val_recon": per_node_val_recon,
        }

    def get_public_weights(self):
        """
        Return {node_name: state_dict} for all per-node models.
        Server uses this to aggregate across clients node by node.
        """
        return {name: model.state_dict() for name, model in self.node_models.items()}

    def set_public_weights(self, aggregated_weights: dict):
        """
        Load averaged weights from the server.
        aggregated_weights: {node_name: state_dict}
        Only nodes present in both the registry and aggregated_weights are updated.
        """
        for name, sd in aggregated_weights.items():
            if name in self.node_models:
                self.node_models[name].load_state_dict(sd)


def write_log(name, log_file, loader_name, detailed_rows, fault_rows, normal_rows):
    with open(log_file, "a") as f:
        f.write(f"\n[{name} - {loader_name.upper()}] Evaluation Results\n")
        if detailed_rows:
            t_det = PrettyTable()
            t_det.field_names = [
                "ID",
                "Fault",
                "Run",
                "Root Cause",
                "Len",
                "F-Steps",
                "Status",
                "Delay",
                "Recon",
                "AC@1",
                "AC@3",
                "AC@5",
            ]
            for r in detailed_rows:
                t_det.add_row(r)
            f.write(f"\n[Detailed Sample Results]\n{t_det}\n")

        if fault_rows:
            t = PrettyTable()
            t.field_names = [
                "Fault Type",
                "Train #",
                "Train Loss",
                "Samples",
                "TP",
                "FN",
                "FP",
                "TN",
                "MCC",
                "Avg Delay",
                "Recon Loss",
                "AC@1",
                "AC@3",
                "AC@5",
                "Avg@5",
                "RCA Entropy",
            ]
            for r in fault_rows:
                t.add_row(r)
            f.write(f"\n[Validation Results - Faults]\n{t}\n")

        if normal_rows:
            t2 = PrettyTable()
            t2.field_names = [
                "Type",
                "Train #",
                "Train Loss",
                "Samples",
                "TP",
                "FN",
                "FP",
                "TN",
                "MCC",
                "Recon Loss",
            ]
            for r in normal_rows:
                t2.add_row(r)
            f.write(f"\n[Validation Results - Normal]\n{t2}\n")


def write_csv_file(name, csv_file, loader_name, fault_rows, normal_rows):
    colnames = [
        "Client",
        "Phase",
        "Fault Type",
        "Train #",
        "Train Loss",
        "Samples",
        "TP",
        "FN",
        "FP",
        "TN",
        "MCC",
        "Avg Delay",
        "Recon Loss",
        "AC@1",
        "AC@3",
        "AC@5",
        "Avg@5",
        "RCA Entropy",
    ]
    all_eval_rows = []
    for r in fault_rows:
        all_eval_rows.append([name, loader_name] + r)
    for r in normal_rows:
        # Normal rows have fewer columns, pad the metric columns not defined for normal samples.
        all_eval_rows.append(
            [name, loader_name] + r + ["N/A"] * (len(colnames) - 2 - len(r))
        )

    if all_eval_rows:
        df_eval = pd.DataFrame(all_eval_rows, columns=colnames)
        df_eval.to_csv(
            csv_file, mode="a", header=not os.path.exists(csv_file), index=False
        )


def save_node_loss_map(name, loader_name, save_dir, node_loss_sequences):
    import pickle

    fname = os.path.join(save_dir, f"node_loss_map_{name}_{loader_name}.pkl")
    try:
        with open(fname, "wb") as f:
            pickle.dump(node_loss_sequences, f)
    except Exception as e:
        print(f"Failed to save node loss sequences: {e}")


def generate_report_table(per_fault_stats, train_stats):
    fault_rows = []
    normal_rows = []
    for f_type, stats in per_fault_stats.items():
        # Get Training Stats for this Fault Type
        tr_count = train_stats["counts"].get(f_type, 0)
        tr_loss_val = train_stats["losses"].get(f_type, 0.0)
        tr_loss_str = f"{tr_loss_val:.4f}" if tr_count > 0 else "-"

        if f_type == "Normal":
            _tp = stats["tp"]
            _fn = stats["fn"]
            _fp = stats["fp"]
            _tn = stats["tn"]
            _mcc_d = (_tp + _fp) * (_tp + _fn) * (_tn + _fp) * (_tn + _fn)
            _mcc = (_tp * _tn - _fp * _fn) / (_mcc_d**0.5) if _mcc_d > 0 else 0.0
            avg_l = np.mean(stats["sample_nll"]) if stats["sample_nll"] else 0.0
            normal_rows.append(
                [
                    f_type,
                    tr_count,
                    tr_loss_str,
                    stats["count"],
                    _tp,
                    _fn,
                    _fp,
                    _tn,
                    f"{_mcc:.3f}",
                    f"{avg_l:.4f}",
                ]
            )
        else:
            _tp = stats["tp"]
            _fn = stats["fn"]
            _fp = stats["fp"]
            _tn = stats["tn"]
            _mcc_d = (_tp + _fp) * (_tp + _fn) * (_tn + _fp) * (_tn + _fn)
            _mcc = (_tp * _tn - _fp * _fn) / (_mcc_d**0.5) if _mcc_d > 0 else 0.0
            avg_d = (
                np.mean([abs(d) for d in stats["delays"]]) if stats["delays"] else 0.0
            )
            avg_l = np.mean(stats["sample_nll"]) if stats["sample_nll"] else 0.0

            ac1 = np.mean(stats["rca_ac1"]) if stats["rca_ac1"] else 0.0
            ac3 = np.mean(stats["rca_ac3"]) if stats["rca_ac3"] else 0.0
            ac5 = np.mean(stats["rca_ac5"]) if stats["rca_ac5"] else 0.0
            avg_at_5 = np.mean([ac1, ac3, ac5])
            rca_entropy = np.mean(stats["rca_entropy"]) if stats["rca_entropy"] else 0.0

            fault_rows.append(
                [
                    f_type,
                    tr_count,
                    tr_loss_str,
                    stats["count"],
                    _tp,
                    _fn,
                    _fp,
                    _tn,
                    f"{_mcc:.3f}",
                    f"{avg_d:.2f}",
                    f"{avg_l:.4f}",
                    f"{ac1:.2f}",
                    f"{ac3:.2f}",
                    f"{ac5:.2f}",
                    f"{avg_at_5:.2f}",
                    f"{rca_entropy:.4f}",
                ]
            )
    return normal_rows, fault_rows


def generate_global_statistics(
    recon_losses_norm, y_det_true, y_det_pred, per_fault_stats
):
    avg_rec_val = np.mean(recon_losses_norm) if recon_losses_norm else 0.0

    # ----- AD Metrics: per-timestep precision / recall / F1 -----
    if y_det_true and any(v > 0 for v in y_det_true):
        ad_prec, ad_rec, ad_f1, _ = precision_recall_fscore_support(
            y_det_true, y_det_pred, average="binary", zero_division=0
        )
    else:
        ad_prec = ad_rec = ad_f1 = 0.0

    # RCA Global (average of per-sample scores from the active RCA method)
    all_ac1, all_ac3, all_ac5 = [], [], []
    fault_avg5_list = []
    for f_type, stats in per_fault_stats.items():
        if f_type != "Normal" and stats["rca_ac1"]:
            all_ac1.extend(stats["rca_ac1"])
            all_ac3.extend(stats["rca_ac3"])
            all_ac5.extend(stats["rca_ac5"])
            fault_avg5_list.append(
                np.mean(
                    [
                        np.mean(stats["rca_ac1"]),
                        np.mean(stats["rca_ac3"]),
                        np.mean(stats["rca_ac5"]),
                    ]
                )
            )

    rca_glob_1 = np.mean(all_ac1) if all_ac1 else 0.0
    rca_glob_3 = np.mean(all_ac3) if all_ac3 else 0.0
    rca_glob_5 = np.mean(all_ac5) if all_ac5 else 0.0
    rca_avg = np.mean([rca_glob_1, rca_glob_3, rca_glob_5])
    rca_macro_avg = np.mean(fault_avg5_list) if fault_avg5_list else 0.0

    all_delays = []
    for f_type, stats in per_fault_stats.items():
        if f_type != "Normal":
            all_delays.extend(stats["delays"])
    avg_delay_steps = (
        float(np.mean([abs(d) for d in all_delays])) if all_delays else 0.0
    )
    return (
        avg_rec_val,
        ad_f1,
        ad_prec,
        ad_rec,
        avg_delay_steps,
        rca_glob_1,
        rca_glob_3,
        rca_glob_5,
        rca_avg,
        rca_macro_avg,
    )


def rolling_median(x, window=5):
    """
    x: [T, N]
    returns: [T, N]
    """
    pad = window // 2

    # [T, N] -> [T + 2*pad, N]
    x_padded = F.pad(x.T.unsqueeze(0), (pad, pad), mode="replicate").squeeze(0).T

    # Create rolling windows
    # [T, N] -> [T, N, window]
    windows = x_padded.unfold(dimension=0, size=window, step=1)

    # Median over temporal window
    return windows.median(dim=-1).values


import torch
import torch.nn.functional as F


def rolling_mean(x, window=5):
    """
    x: [T, N]
    returns: [T, N]
    """
    # [T, N] -> [1, N, T]
    x = x.T.unsqueeze(0)

    # Replicate padding so output has the same length
    pad = window // 2
    x = F.pad(x, (pad, pad), mode="replicate")

    # Average over time
    x = F.avg_pool1d(x, kernel_size=window, stride=1)

    # [1, N, T] -> [T, N]
    return x.squeeze(0).T


def ema(x, alpha=0.2):
    """
    x: [T, N]
    """
    result = torch.empty_like(x)
    result[0] = x[0]

    for t in range(1, x.shape[0]):
        result[t] = alpha * x[t] + (1 - alpha) * result[t - 1]

    return result


def calibrate_values(per_step_nll, calibration_set):
    """ "
    per_step_nll is the set of nll values for all nodes and time steps
    calibartion set is a [C,N] C is the set of nll values for normal calibration set, N is number of nodes


    """
    per_step_nll = rolling_mean(per_step_nll, window=50)
    sorted_calibration, _ = torch.sort(calibration_set, dim=0)
    ranks = torch.stack(
        [
            torch.searchsorted(sorted_calibration[:, node], per_step_nll[:, node])
            for node in range(per_step_nll.shape[1])
        ]
    )
    C = calibration_set.shape[0]
    calibrated_values = ranks.float().T / C

    return calibrated_values


def find_anomalies(calibrated_nll_hist, thresh):
    """
    finds the anomalies based on the calibrated anomaly probability trajectory of all nodes, first anomaly is the anomaly onset
    calibrated_nll_hist [T,N], set of calibrated values of nlls
    thresh: float, threshold for triggering anomaly


    returns: list of anomaly onsets, along with their corresponding node
    """
    T, N = calibrated_nll_hist.shape

    # Boolean anomaly matrix
    # [T, N]
    is_anomaly = calibrated_nll_hist >= thresh

    anomaly_onsets = []

    for node in range(N):

        # Find time steps at which this node is anomalous
        anomaly_times = torch.where(is_anomaly[:, node])[0]

        if len(anomaly_times) == 0:
            continue

        # First anomalous time step = anomaly onset
        onset = anomaly_times[0].item()

        anomaly_onsets.append((onset, node))

    # Sort by onset time
    anomaly_onsets.sort(key=lambda x: x[0])

    return anomaly_onsets


def find_root_cause(calibrated_nll_hist, alpha, graph):
    """
    calibrated_nll_hist [T,N], set of calibrated values of nlls
    alpha: float, pagerank dump factor
    graph: [N,N] matrix, adjacency matrix of dependancy graph, if not available assume fully connected


    returns: sorted list of nodes based on theri probability of root cause along with the value

    """
    T, N = calibrated_nll_hist.shape

    # ---------------------------------------------------------
    # Build graph
    # ---------------------------------------------------------

    if graph is None:
        graph = torch.ones(
            N,
            N,
            dtype=calibrated_nll_hist.dtype,
            device=calibrated_nll_hist.device,
        )

        # No self-links
        graph.fill_diagonal_(0)

    else:
        if graph.shape != (N, N):
            raise ValueError(f"graph must have shape [{N}, {N}], " f"got {graph.shape}")

        graph = graph.to(
            device=calibrated_nll_hist.device,
            dtype=calibrated_nll_hist.dtype,
        )

    # ---------------------------------------------------------
    # Construct transition matrix
    # ---------------------------------------------------------

    row_sum = graph.sum(dim=1, keepdim=True)

    transition = torch.where(
        row_sum > 0,
        graph / row_sum,
        torch.ones_like(graph) / N,
    )

    # ---------------------------------------------------------
    # Historical PageRank
    # ---------------------------------------------------------

    historical_pagerank = torch.zeros_like(calibrated_nll_hist)

    for t in range(T):

        # Anomaly scores at this particular time step
        scores = calibrated_nll_hist[t]

        # -----------------------------------------------------
        # Personalization vector
        # -----------------------------------------------------
        #
        # Convert anomaly scores into a probability distribution.
        #
        score_sum = scores.sum()

        if score_sum > 0:
            personalization = scores / score_sum
        else:
            personalization = torch.ones_like(scores) / N

        # -----------------------------------------------------
        # Initialize PageRank
        # -----------------------------------------------------

        pagerank = personalization.clone()

        # -----------------------------------------------------
        # Power iteration
        # -----------------------------------------------------

        for _ in range(100):

            new_pagerank = (
                alpha * transition.T @ pagerank + (1 - alpha) * personalization
            )

            if torch.max(torch.abs(new_pagerank - pagerank)) < 1e-8:
                pagerank = new_pagerank
                break

            pagerank = new_pagerank

        # Store historical PageRank
        historical_pagerank[t] = pagerank / pagerank.sum()

    # ---------------------------------------------------------
    # Aggregate historical PageRank
    # ---------------------------------------------------------
    #
    # Average PageRank over time gives the overall root-cause
    # ranking across the entire observation period.
    #

    historical_score = historical_pagerank.mean(dim=0)

    # Sort nodes by historical PageRank
    probabilities, nodes = torch.sort(
        historical_score,
        descending=True,
    )

    root_causes = [
        (node.item(), probability.item())
        for node, probability in zip(nodes, probabilities)
    ]

    return root_causes, historical_pagerank
