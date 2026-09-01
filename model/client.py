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


# =============================================================================
# RECONSTRUCTION METHODS
# =============================================================================
#
# A reconstruction method turns one node model's raw forward() output into:
#   - a scalar training loss
#   - a per-timestep anomaly score (used by calibrate_values/find_anomalies/
#     find_root_cause exactly the same way regardless of method)
#   - the predicted value trajectory ("mu")
#   - any extra per-timestep diagnostics worth persisting to the node-loss-map
#     (e.g. predictive std for a probabilistic method). Methods that don't
#     produce extra diagnostics simply declare no extra_field_names.
#
# This is what lets RCAClient train/calibrate/evaluate stay identical for
# every model family — only the method used to turn model output into
# loss/score changes.


class ReconstructionMethod:
    extra_field_names: tuple = ()

    def compute(self, raw_output, target):
        """
        raw_output: whatever node_model(window) returned for one node,
                    covering ALL windows in the input sequence.
        target: [T, F] ground-truth next-step values (T == num_windows - 1).
        Returns:
            loss:  scalar tensor used for backprop
            score: [T] per-timestep anomaly score
            mu:    [T, F] predicted values
            extra: dict[str, Tensor[T, F]] additional per-timestep diagnostics,
                   keyed by the names in `extra_field_names`
        """
        raise NotImplementedError


class ProbabilisticMethod(ReconstructionMethod):
    """problstm: the node model predicts a per-timestep Gaussian (mu, cov).
    Loss and anomaly score are both the Gaussian NLL; the predictive std is
    persisted as an extra diagnostic."""

    extra_field_names = ("std_h",)

    def compute(self, raw_output, target):
        mu_full, cov_full = raw_output
        mu, cov = mu_full[:-1], cov_full[:-1]
        dist = torch.distributions.MultivariateNormal(loc=mu, covariance_matrix=cov)
        nll = -dist.log_prob(target)
        return nll.mean(), nll, mu, {"std_h": dist.stddev}


class DeterministicMethod(ReconstructionMethod):
    """lstm / gru / tcn: the node model predicts the next-step feature vector
    directly (one [B, F] tensor per window, B-1 of which have a target — see
    each model's forward() docstring in model/models.py). The anomaly score
    is the per-timestep MSE. The training loss is Huber (smooth L1) instead
    of raw MSE: unlike ProbabilisticMethod, where a large residual is
    tempered by the (clamped) predicted variance, a plain squared error has
    no such bound — one outlier window can spike the loss and blow the
    gradient up. Huber caps that growth to linear beyond delta=1.0 while
    staying identical to MSE near zero, without changing what's reported."""

    def compute(self, raw_output, target):
        mu = raw_output[:-1]
        se = (mu - target) ** 2
        per_step = se.mean(dim=-1)
        loss = F.smooth_l1_loss(mu, target)
        return loss, per_step, mu, {}


_RECON_METHODS = {
    "problstm": ProbabilisticMethod,
    "lstm": DeterministicMethod,
    "gru": DeterministicMethod,
    "tcn": DeterministicMethod,
}


def get_recon_method(model_name):
    if model_name not in _RECON_METHODS:
        raise ValueError(
            f"No reconstruction method registered for model '{model_name}'. "
            f"RCAClient currently supports: {sorted(_RECON_METHODS)}."
        )
    return _RECON_METHODS[model_name]()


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
        node_schedulers: dict = None,  # {node_name: LRScheduler} — optional, stepped once per local epoch
    ):
        self.node_models = {name: m.to(args.device) for name, m in node_models.items()}
        self.node_optimizers = node_optimizers
        self.node_schedulers = node_schedulers or {}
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
        self.recon_method = get_recon_method(args.model)

        self.train_stats = {
            "trainLosses": [],
            "valLosses": [],
            "testLosses": [],
        }
        self.logged_train_stats = False  # Track if we have logged dataset info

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

        for ep in range(local_epoch):
            batch_loss_rec = 0
            batch_count = 0

            train_fault_counts = {}
            train_fault_losses = {}
            node_epoch_loss_sum = {name: 0.0 for name in self.node_models}
            node_epoch_loss_count = {name: 0 for name in self.node_models}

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
                    feat_idx = self.node_feature_indices[node_name]
                    # Slice this node's features across the window
                    node_opt.zero_grad()
                    raw_output = node_model(input_windows[:, :, node_idx, feat_idx])
                    loss, _, _, _ = self.recon_method.compute(
                        raw_output, normal_seq[window_size:, node_idx, feat_idx]
                    )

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
                    node_epoch_loss_sum[node_name] += loss.item()
                    node_epoch_loss_count[node_name] += 1

                avg_node_loss = total_loss / max(1, trained_nodes)
                batch_loss_rec += avg_node_loss
                batch_count += 1
                current_sample_loss_sum += avg_node_loss
                current_sample_steps += 1

            if ep == 0 and current_sample_steps > 0:
                avg_s_loss = current_sample_loss_sum / current_sample_steps
                train_fault_losses[ft].append(avg_s_loss)

            # --- Learning-rate adaptation: one step per node per local epoch ---
            for node_name, scheduler in self.node_schedulers.items():
                if node_epoch_loss_count[node_name] > 0:
                    node_avg_loss = (
                        node_epoch_loss_sum[node_name]
                        / node_epoch_loss_count[node_name]
                    )
                    scheduler.step(node_avg_loss)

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
                    raw_output = node_model(input_window[:, :, local_idx, feat_idx])
                    _, score, _, _ = self.recon_method.compute(
                        raw_output, seq[window_size:, local_idx, feat_idx]
                    )
                    per_step_nll[:, reg_idx] = score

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
        Per-node probabilistic anomaly detection (calibrate/find_anomalies) and
        root-cause ranking (find_root_cause) over the calibrated NLL trajectory.
        """
        for m in self.node_models.values():
            m.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]
        save_pickles = bool(getattr(self.args, "save_pickles", False))
        sample_diag_data = {} if save_pickles and save_dir else None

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

                input_window = seq.unfold(0, window_size, 1).permute([0, 3, 1, 2])
                node_info = sample.node_info
                num_registry = len(self.node_registry)

                # --- Per-node inference using the stable global registry ---
                mu_h = torch.zeros(
                    (seq.shape[0] - window_size, num_registry, seq.shape[2])
                ).to(device)
                extra_h = {
                    key: torch.zeros(
                        (seq.shape[0] - window_size, num_registry, seq.shape[2])
                    ).to(device)
                    for key in self.recon_method.extra_field_names
                }
                per_step_nll = torch.zeros(
                    (seq.shape[0] - window_size, num_registry)
                ).to(device)
                for reg_idx, node_name in enumerate(self.node_registry):
                    if node_name not in node_info:
                        # Node absent from this sample → left as zero recon/loss
                        continue
                    local_idx, _ = node_info[node_name]

                    node_model = self.node_models[node_name]
                    feat_idx = self.node_feature_indices[node_name]
                    raw_output = node_model(
                        input_window[:, :, local_idx, feat_idx]
                    )  # [T, f_n]
                    _, score, mu, extra = self.recon_method.compute(
                        raw_output, seq[window_size:, local_idx, feat_idx]
                    )

                    mu_h[:, reg_idx, feat_idx] = mu
                    for key, val in extra.items():
                        extra_h[key][:, reg_idx, feat_idx] = val
                    per_step_nll[:, reg_idx] = score

                per_step_nll = per_step_nll.cpu()

                calibrated_nll_hist = calibrate_values(
                    per_step_nll, self.calibration_set
                )

                _pre_fault_steps = max(0, t_fault - window_size)
                normal_nll.append(per_step_nll[:_pre_fault_steps])

                for reg_idx, _nn in enumerate(self.node_registry):
                    if _nn not in node_info:
                        continue
                    node_nll_norm[_nn].append(per_step_nll[:_pre_fault_steps, reg_idx])

                # --- Anomaly detection: earliest onset across all nodes ---
                anomaly = find_anomalies(calibrated_nll_hist, thresh=0.95)
                detected = len(anomaly) > 0
                detection_time = anomaly[0][0] + window_size if detected else None

                # --- Root cause: pagerank over the calibrated anomaly trajectory ---
                N = len(self.node_registry)
                adj = torch.ones(N, N) - torch.eye(N)
                _rca_ref_time = t_fault if use_gt_anomaly else detection_time
                if _rca_ref_time is not None:
                    _rca_start = max(0, _rca_ref_time - window_size - rca_lookback)
                    _rca_input = calibrated_nll_hist[_rca_start:]
                else:
                    _rca_input = calibrated_nll_hist

                _rca_ac1 = _rca_ac3 = _rca_ac5 = 0.0
                rc_ranking = None
                ranked_names = []
                if _rca_input.shape[0] > 0:
                    rc_ranking, _ = find_root_cause(_rca_input, 0.85, adj)
                    ranked_names = [self.node_registry[idx] for idx, _ in rc_ranking]
                    root_cause = sample.root_cause
                    _rca_ac1 = 1.0 if root_cause in ranked_names[:1] else 0.0
                    _rca_ac3 = 1.0 if root_cause in ranked_names[:3] else 0.0
                    _rca_ac5 = 1.0 if root_cause in ranked_names[:5] else 0.0

                # End of Sequence Processing
                avg_sample_nll = per_step_nll.mean()
                per_fault_stats[fault_type]["sample_nll"].append(avg_sample_nll)
                per_fault_stats[fault_type]["rca_ac1"].append(_rca_ac1)
                per_fault_stats[fault_type]["rca_ac3"].append(_rca_ac3)
                per_fault_stats[fault_type]["rca_ac5"].append(_rca_ac5)
                per_fault_stats[fault_type]["rca_avg5"].append(
                    np.mean([_rca_ac1, _rca_ac3, _rca_ac5])
                )
                per_fault_stats[fault_type]["rca_entropy"].append(0.0)

                # --- Per-timestep detection labels for precision/recall/F1 ---
                processed_labels = (seq_labels[window_size:] == 1).long().tolist()
                y_det_true.extend(processed_labels)
                if detected:
                    onset = anomaly[0][0]
                    y_det_pred.extend(
                        [0] * onset + [1] * (len(processed_labels) - onset)
                    )
                else:
                    y_det_pred.extend([0] * len(processed_labels))

                current_sample_fault_steps_gt = int(sum(processed_labels))

                if sample_diag_data is not None:
                    if fault_type not in sample_diag_data:
                        sample_diag_data[fault_type] = []
                    rc_probs = (
                        np.array([p for _, p in rc_ranking], dtype=np.float32)
                        if rc_ranking is not None
                        else np.array([], dtype=np.float32)
                    )
                    diag_entry = {
                        "sample_idx": sample_idx,
                        "run": sample.run,
                        "root_cause": sample.root_cause,
                        "fault_type": fault_type,
                        "t_fault": t_fault,
                        "detection_time": detection_time,
                        "node_names": list(self.node_registry),
                        "feature_names": feature_names,
                        "input_data": seq.detach().cpu().numpy(),
                        "node_info": node_info,
                        "mu_h": mu_h.detach().cpu().numpy(),
                        "per_step_nll": per_step_nll.numpy(),
                        "calibrated_nll_hist": calibrated_nll_hist.numpy(),
                        "labels": np.array(processed_labels, dtype=np.int8),
                        "rc_ranking_order": ranked_names,
                        "rc_ranking_probs": rc_probs,
                        "ac1": _rca_ac1,
                        "ac3": _rca_ac3,
                        "ac5": _rca_ac5,
                    }
                    # Extra per-method diagnostics (e.g. std_h for problstm) —
                    # methods that don't produce any leave extra_h empty.
                    for key, val in extra_h.items():
                        diag_entry[key] = val.detach().cpu().numpy()
                    sample_diag_data[fault_type].append(diag_entry)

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
                d_val = detection_time - t_fault if detected else "-"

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
        normal_nll_flat = (
            torch.cat([t for t in normal_nll if t.numel() > 0]).numpy()
            if any(t.numel() > 0 for t in normal_nll)
            else np.array([])
        )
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
            normal_nll_flat, y_det_true, y_det_pred, per_fault_stats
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

        if sample_diag_data:
            save_node_loss_map(
                self.name,
                loader_name,
                save_dir,
                sample_diag_data,
                node_registry=self.node_registry,
                node_feature_indices=self.node_feature_indices,
            )

        per_node_val_loss = {
            name: (
                float(torch.cat([t for t in losses if t.numel() > 0]).mean())
                if any(t.numel() > 0 for t in losses)
                else float("inf")
            )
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
            "per_node_val_loss": per_node_val_loss,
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


def save_node_loss_map(
    name,
    loader_name,
    save_dir,
    node_loss_sequences,
    node_registry=None,
    node_feature_indices=None,
):
    """Write the per-sample reporting data (mu_h, std_h, per_step_nll,
    calibrated_nll_hist, RCA ranking, ...) to a single HDF5 file, grouped
    /{fault_type}/{sample_idx}/. Arrays are stored as datasets; everything
    else (run id, ground truth, ranking order, ...) as JSON-encoded attrs.

    Two index spaces coexist in this file and are NOT interchangeable:
      - registry index (0..len(node_registry)-1): axis 1 of mu_h/std_h/
        per_step_nll/calibrated_nll_hist. Position of a node in the sorted,
        SERVICE-nodes-only `node_registry` (this is the "node_names" attr
        already written per sample, and is also written once at the file
        root below for direct lookup without opening a sample group).
      - local/graph index (node_info[name][0]): axis 1 of input_data. Indexes
        into THIS SAMPLE's full node list (service + infra nodes), which is
        why it disagrees with the registry index and has a different length.

    `node_feature_indices` ({node_name: [feat_idx, ...]}) records, per node,
    which columns of `feature_names` that node's model was actually trained
    on / predicts — i.e. the feature axis of its raw (un-padded) forward()
    output, in order. mu_h/std_h are already padded out to the full
    feature_names width (see RCAClient.evaluate), so mu_h[:, reg_idx,
    feat_idx] for feat_idx in this list gives the real prediction; any other
    feature index for that node was never predicted (stays zero) because it
    wasn't part of that node's training feature set.
    """
    import json

    import h5py

    # Fixed base array datasets, always present regardless of reconstruction method.
    _BASE_ARRAY_KEYS = (
        "mu_h",
        "input_data",
        "per_step_nll",
        "calibrated_nll_hist",
    )
    _META_KEYS = {
        "sample_idx",
        "run",
        "root_cause",
        "fault_type",
        "t_fault",
        "detection_time",
        "node_names",
        "feature_names",
        "node_info",
        "rc_ranking_order",
        "ac1",
        "ac3",
        "ac5",
        "labels",
        "rc_ranking_probs",
    }

    fname = os.path.join(save_dir, f"node_loss_map_{name}_{loader_name}.h5")
    with h5py.File(fname, "w") as f:
        # File-level lookup tables (constant across every sample/fault_type
        # in this file — stored once here instead of duplicated per sample).
        if node_registry is not None:
            f.attrs["node_registry"] = json.dumps(list(node_registry))
        if node_feature_indices is not None:
            f.attrs["node_feature_indices"] = json.dumps(
                {k: list(v) for k, v in node_feature_indices.items()}
            )

        for fault_type, samples in node_loss_sequences.items():
            fault_group = f.create_group(fault_type)
            for sample_data in samples:
                grp = fault_group.create_group(str(sample_data["sample_idx"]))
                for key in _BASE_ARRAY_KEYS:
                    grp.create_dataset(
                        key, data=sample_data[key], compression="gzip"
                    )
                # Extra per-method diagnostics (e.g. std_h for problstm) —
                # any array key beyond the fixed base set is persisted here.
                for key, value in sample_data.items():
                    if key in _BASE_ARRAY_KEYS or key in _META_KEYS:
                        continue
                    grp.create_dataset(key, data=value, compression="gzip")
                grp.create_dataset("labels", data=sample_data["labels"])
                grp.create_dataset(
                    "rc_ranking_probs", data=sample_data["rc_ranking_probs"]
                )

                grp.attrs["run"] = sample_data["run"]
                grp.attrs["root_cause"] = sample_data["root_cause"]
                grp.attrs["fault_type"] = sample_data["fault_type"]
                grp.attrs["t_fault"] = sample_data["t_fault"]
                grp.attrs["detection_time"] = (
                    sample_data["detection_time"]
                    if sample_data["detection_time"] is not None
                    else -1
                )
                grp.attrs["node_names"] = json.dumps(sample_data["node_names"])
                grp.attrs["feature_names"] = json.dumps(sample_data["feature_names"])
                grp.attrs["node_info"] = json.dumps(sample_data["node_info"])
                grp.attrs["rc_ranking_order"] = json.dumps(
                    sample_data["rc_ranking_order"]
                )
                grp.attrs["ac1"] = sample_data["ac1"]
                grp.attrs["ac3"] = sample_data["ac3"]
                grp.attrs["ac5"] = sample_data["ac5"]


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
    avg_rec_val = (
        float(np.mean(recon_losses_norm)) if len(recon_losses_norm) > 0 else 0.0
    )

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
