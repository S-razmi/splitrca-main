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
from model.golden_signal_rca import rank_root_causes as gs_rank_root_causes

# ---------------------------------------------------------------------------
# Golden-signal feature categorisation — explicit per-feature lookup
# ---------------------------------------------------------------------------
# Features are grouped by golden signal.  Any name not listed here falls
# into "other" and is excluded from scoring.
_FEATURE_CATEGORY: dict = {
    # ---- Latency -----------------------------------------------------------
    "istio-latency-50": "latency",
    "istio-latency-90": "latency",
    "istio-latency-95": "latency",
    "istio-latency-99": "latency",
    "latency-50": "latency",
    "latency-90": "latency",
    "trace-lat-mean": "latency",
    "trace-lat-cv": "latency",
    "trace-lat-p95": "latency",
    "trace-lat-p99": "latency",
    "trace-in-edge-p95": "latency",
    "trace-in-edge-cv": "latency",
    "trace-out-edge-p95": "latency",
    "trace-out-edge-cv": "latency",
    "trace-cp-ratio": "latency",
    "trace-cp-contribution": "latency",
    # ---- Errors ------------------------------------------------------------
    "container-network-transmit-packets-dropped-total": "errors",
    "container-network-receive-packets-dropped-total": "errors",
    "container-network-transmit-errors-total": "errors",
    "container-network-receive-errors-total": "errors",
    "node-network-transmit-errs-total": "errors",
    "node-network-receive-errs-total": "errors",
    "node-network-transmit-drop-total": "errors",
    "node-network-receive-drop-total": "errors",
    "istio-error-total": "errors",
    "container-memory-failures-total": "errors",
    "template_entropy": "errors",
    "num_templates": "errors",
    "error": "errors",
    # ---- Traffic -----------------------------------------------------------
    "trace": "traffic",
    "trace-reqcount": "traffic",
    "trace-in-edge-reqcount": "traffic",
    "trace-out-edge-reqcount": "traffic",
    "istio-request-total": "traffic",
    "istio-bytes-50": "traffic",
    "istio-bytes-90": "traffic",
    "istio-bytes-95": "traffic",
    "istio-bytes-99": "traffic",
    "container-network-receive-bytes-total": "traffic",
    "container-network-transmit-bytes-total": "traffic",
    "container-network-receive-packets-total": "traffic",
    "container-network-transmit-packets-total": "traffic",
    "container-fs-reads-total": "traffic",
    "container-fs-writes-total": "traffic",
    "container-fs-reads-bytes-total": "traffic",
    "container-fs-writes-bytes-total": "traffic",
    "node-disk-reads-completed-total": "traffic",
    "node-disk-writes-completed-total": "traffic",
    "node-disk-read-bytes-total": "traffic",
    "node-disk-written-bytes-total": "traffic",
    "node-network-receive-packets-total": "traffic",
    "node-network-transmit-packets-total": "traffic",
    "diskio": "traffic",
    "workload": "traffic",
    "log_volume": "traffic",
    # ---- Saturation --------------------------------------------------------
    "node-cpu-seconds-total": "saturation",
    "container-cpu-user-seconds-total": "saturation",
    "container-cpu-system-seconds-total": "saturation",
    "container-cpu-usage-seconds-total": "saturation",
    "container-spec-cpu-quota": "saturation",
    "container-memory-swap": "saturation",
    "container-memory-working-set-bytes": "saturation",
    "container-memory-max-usage-bytes": "saturation",
    "container-memory-cache": "saturation",
    "container-memory-rss": "saturation",
    "container-memory-mapped-file": "saturation",
    "container-memory-usage-bytes": "saturation",
    "container-spec-memory-limit-bytes": "saturation",
    "node-memory-active-bytes": "saturation",
    "node-memory-inactive-bytes": "saturation",
    "container-sockets": "saturation",
    "container-blkio-device-usage-total": "saturation",
    "cpu": "saturation",
    "mem": "saturation",
    "socket": "saturation",
}


def categorize_features(feature_names: list) -> dict:
    """Return {category: [feature_indices]} for the four golden signals plus other.

    Lookup is against the explicit _FEATURE_CATEGORY table; unknown features
    go to "other" and are excluded from anomaly scoring.
    """
    result: dict = {
        "latency": [],
        "errors": [],
        "traffic": [],
        "saturation": [],
        "other": [],
    }
    for i, name in enumerate(feature_names):
        cat = _FEATURE_CATEGORY.get(name, "other")
        result[cat].append(i)
    return result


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

    def local_train(self, local_epoch):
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
                    max_start = (
                        len(normal_seq) - window_size
                    )  # same boundary as evaluate()

                    for start_idx in range(max_start):
                        input_window = normal_seq[start_idx : start_idx + window_size]
                        target_graph = normal_seq[start_idx + window_size]

                        step_loss = 0.0
                        trained_nodes = 0

                        # Read node masks (1=service, 0=infra) from first graph in sequence
                        node_info = input_window[0].get("node_info", None)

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
                            if feat_idx is not None:
                                node_window = [g.x[node_idx][feat_idx] for g in input_window]  # list of [f_n]
                                node_target = target_graph.x[node_idx][feat_idx]  # [f_n]
                            else:
                                node_window = [g.x[node_idx] for g in input_window]  # list of [F]
                                node_target = target_graph.x[node_idx]  # [F]

                            node_opt.zero_grad()
                            pred = node_model(node_window)  # [f_n] or [F]
                            loss = F.mse_loss(pred, node_target)

                            if self.args.model != "dummy":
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
        ad_window=10,
        entropy_drop_thresh=0.4,
        mean_elev_thresh=2.0,
        std_elev_thresh=2.0,
        rca_lookback=0,
        pagerank_alpha=0.85,
        use_pagerank=True,
        ablation_config=None,
        percentile_q=95.0,
        log_file=None,
        csv_file=None,
        save_dir=None,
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

        recon_losses_norm = []
        node_recon_losses_norm: dict = {name: [] for name in self.node_registry}

        with torch.no_grad():
            for sample_idx, sample in enumerate(loader):
                if not sample:
                    continue
                # Move to device
                seq = [g.to(device) for g in sample]
                feature_names = seq[0].get("feature_names", None)
                if self.feature_category_indices is None and feature_names is not None:
                    self.feature_category_indices = categorize_features(feature_names)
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
                        "tp": 0,
                        "fn": 0,
                        "fp": 0,
                        "tn": 0,
                        "delays": [],
                        "sample_ac1": [],
                        "sample_ac3": [],
                        "sample_ac5": [],
                        "gs_ac1": [],
                        "gs_ac3": [],
                        "gs_ac5": [],
                        "gs_avg5": [],
                        "gs_entropy": [],
                        "sample_recon": [],
                        "count": 0,
                    }
                per_fault_stats[fault_type]["count"] += 1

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
                final_rc_indices = None

                # --- Signal-based Anomaly Detection State ---
                _AD_SIGNALS = ["latency", "errors", "traffic", "saturation"]
                sig_mean_hist = {s: [] for s in _AD_SIGNALS}
                sig_std_hist = {s: [] for s in _AD_SIGNALS}
                sig_entropy_hist = {s: [] for s in _AD_SIGNALS}
                sig_raw_flag_hist = {s: [] for s in _AD_SIGNALS}
                sig_final_flag_hist = {s: [] for s in _AD_SIGNALS}
                scalar_mean_hist: list = []
                scalar_std_hist: list = []
                scalar_entropy_hist: list = []
                scalar_raw_flag_hist: list = []
                scalar_final_flag_hist: list = []

                running_cum_scores = None
                pre_alarm_buffer = []
                rca_started = False
                has_alarmed = False

                for start_idx in range(max_start):
                    current_step = start_idx + window_size

                    input_window = seq[start_idx:current_step]
                    target_graph = seq[current_step]
                    node_info = input_window[0].get("node_info", None)

                    # --- Per-node inference using the stable global registry ---
                    # Nodes absent from this sample's node_info get zero loss rows
                    # so they are neutral for anomaly scoring and RCA ranking.
                    # Index i in node_loss_raw maps to self.node_registry[i].
                    # When per-node feature indices are set, each node is run on its own
                    # available features; losses/recons are zero-padded back to [F] so
                    # the downstream scoring code requires no changes.
                    num_features = target_graph.x.size(1)
                    node_loss_raw = []
                    node_recons = []
                    for node_name in self.node_registry:
                        node_model = self.node_models[node_name]
                        if node_name not in node_info:
                            # Node absent from this sample → zero loss, zero recon
                            zero = torch.zeros(num_features, device=device)
                            node_recons.append(zero)
                            node_loss_raw.append(zero)
                            continue
                        node_idx = node_info[node_name][0]
                        feat_idx = self.node_feature_indices.get(node_name)
                        if feat_idx is not None:
                            node_window = [g.x[node_idx][feat_idx] for g in input_window]  # list of [f_n]
                            recon = node_model(node_window)  # [f_n]
                            feat_loss = F.mse_loss(recon, target_graph.x[node_idx][feat_idx], reduction="none")  # [f_n]
                            # Zero-pad back to full [F] so downstream scoring is unchanged
                            full_recon = torch.zeros(num_features, device=device)
                            full_recon[feat_idx] = recon
                            full_loss = torch.zeros(num_features, device=device)
                            full_loss[feat_idx] = feat_loss
                        else:
                            node_window = [g.x[node_idx] for g in input_window]  # list of [F]
                            recon = node_model(node_window)  # [F]
                            full_recon = recon
                            full_loss = F.mse_loss(recon, target_graph.x[node_idx], reduction="none")  # [F]
                        node_recons.append(full_recon)
                        node_loss_raw.append(full_loss)
                    node_loss_raw = torch.stack(node_loss_raw, dim=0)  # [N_registry, F]
                    node_recons = torch.stack(node_recons, dim=0)  # [N_registry, F]

                    # shape: [N, F]  — identical to the original centralized output

                    loss_vector_np = node_loss_raw.detach().cpu().numpy()  # [N, F]

                    if running_cum_scores is None:
                        running_cum_scores = np.zeros_like(loss_vector_np)

                    # Store loss map for saving
                    sample_loss_maps.append(loss_vector_np)  # [N, F]
                    sample_preds.append(node_recons.detach().cpu().numpy())

                    is_alarm_confirmed = False
                    loss_val = node_loss_raw.mean().item()

                    if t_fault is not None and current_step < t_fault:
                        recon_losses_norm.append(loss_val)
                        _per_node_step_loss = loss_vector_np.mean(axis=1)  # [N_registry]
                        for _ni, _nn in enumerate(self.node_registry):
                            node_recon_losses_norm[_nn].append(float(_per_node_step_loss[_ni]))
                    sample_losses.append(loss_val)

                    scores = loss_vector_np

                    # --- Compute mean / std / entropy for AD ---
                    if _one_scalar:
                        _node_scalar = loss_vector_np.mean(axis=1)  # [N]
                        _m = float(_node_scalar.mean())
                        _s = float(_node_scalar.std())
                        _dist = _node_scalar / (_node_scalar.sum() + 1e-10)
                        _dist = np.clip(_dist, 1e-10, None)
                        _H = float(-np.sum(_dist * np.log(_dist)))
                        scalar_mean_hist.append(_m)
                        scalar_std_hist.append(_s)
                        scalar_entropy_hist.append(_H)
                    else:
                        _fci = self.feature_category_indices or {}
                        for _sig in _AD_SIGNALS:
                            _fidx = _fci.get(_sig, [])
                            if _fidx:
                                _node_sig_loss = loss_vector_np[:, _fidx].mean(
                                    axis=1
                                )  # [N]
                                _m = float(_node_sig_loss.mean())
                                _s = float(_node_sig_loss.std())
                                _dist = _node_sig_loss / (_node_sig_loss.sum() + 1e-10)
                                _dist = np.clip(_dist, 1e-10, None)
                                _H = float(-np.sum(_dist * np.log(_dist)))
                            else:
                                _m, _s, _H = 0.0, 0.0, 0.0
                            sig_mean_hist[_sig].append(_m)
                            sig_std_hist[_sig].append(_s)
                            sig_entropy_hist[_sig].append(_H)

                    _t = start_idx
                    if _t < ad_window:
                        if _one_scalar:
                            scalar_raw_flag_hist.append(0)
                            scalar_final_flag_hist.append(0)
                        else:
                            for _sig in _AD_SIGNALS:
                                sig_raw_flag_hist[_sig].append(0)
                                sig_final_flag_hist[_sig].append(0)
                        sample_anomaly_state.append(False)
                        sample_pred_rc.append("init")
                        continue

                    # --- Evaluate signal(s) against rolling window ---
                    _active_signals = 0
                    if _one_scalar:
                        _H_prior = scalar_entropy_hist[_t - ad_window : _t]
                        _H_cur = scalar_entropy_hist[_t]
                        _H_max = max(_H_prior) if _H_prior else 0.0
                        _flag_H = 0
                        if ablation_config.use_entropy_trigger:
                            _d_H = (_H_max - _H_cur) / (_H_max + 1e-10)
                            if _d_H > entropy_drop_thresh:
                                _flag_H = 1

                        _L_prior = scalar_mean_hist[_t - ad_window : _t]
                        _L_cur = scalar_mean_hist[_t]
                        _L_min = min(_L_prior) if _L_prior else 0.0
                        _flag_L = 0
                        if ablation_config.use_mean_trigger:
                            _e_L = (_L_cur - _L_min) / (_L_min + 1e-10)
                            if _e_L > mean_elev_thresh:
                                _flag_L = 1

                        _S_prior = scalar_std_hist[_t - ad_window : _t]
                        _S_cur = scalar_std_hist[_t]
                        _S_min = min(_S_prior) if _S_prior else 0.0
                        _flag_S = 0
                        if ablation_config.use_std_trigger:
                            _e_S = (_S_cur - _S_min) / (_S_min + 1e-10)
                            if _e_S > std_elev_thresh:
                                _flag_S = 1

                        _raw = int(
                            (_flag_H + _flag_L + _flag_S)
                            >= ablation_config.per_signal_trigger_threshold
                        )
                        scalar_raw_flag_hist.append(_raw)
                        scalar_final_flag_hist.append(_raw)
                        _active_signals = _raw
                        _vote_window = ablation_config.signal_vote_window
                        is_alarm_raw = bool(any(scalar_final_flag_hist[-_vote_window:]))
                    else:
                        for _sig in _AD_SIGNALS:
                            if not ablation_config.enabled_signals.get(_sig, False):
                                sig_raw_flag_hist[_sig].append(0)
                                sig_final_flag_hist[_sig].append(0)
                                continue

                            _H_prior = sig_entropy_hist[_sig][_t - ad_window : _t]
                            _H_cur = sig_entropy_hist[_sig][_t]
                            _H_max = max(_H_prior)
                            _flag_H = 0
                            if ablation_config.use_entropy_trigger:
                                _d_H = (_H_max - _H_cur) / (_H_max + 1e-10)
                                if _d_H > entropy_drop_thresh:
                                    _flag_H = 1

                            _L_prior = sig_mean_hist[_sig][_t - ad_window : _t]
                            _L_cur = sig_mean_hist[_sig][_t]
                            _L_min = min(_L_prior)
                            _flag_L = 0
                            if ablation_config.use_mean_trigger:
                                _e_L = (_L_cur - _L_min) / (_L_min + 1e-10)
                                if _e_L > mean_elev_thresh:
                                    _flag_L = 1

                            _S_prior = sig_std_hist[_sig][_t - ad_window : _t]
                            _S_cur = sig_std_hist[_sig][_t]
                            _S_min = min(_S_prior)
                            _flag_S = 0
                            if ablation_config.use_std_trigger:
                                _e_S = (_S_cur - _S_min) / (_S_min + 1e-10)
                                if _e_S > std_elev_thresh:
                                    _flag_S = 1

                            if ablation_config.ad_mode == "percentile":
                                _prior = sig_mean_hist[_sig][_t - ad_window : _t]
                                _raw = int(_L_cur > np.percentile(_prior, percentile_q))
                            else:
                                _raw = int(
                                    (_flag_H + _flag_L + _flag_S)
                                    >= ablation_config.per_signal_trigger_threshold
                                )
                            sig_raw_flag_hist[_sig].append(_raw)
                            sig_final_flag_hist[_sig].append(_raw)

                            if _raw:
                                _active_signals += 1

                        _vote_window = ablation_config.signal_vote_window
                        _active_signals_windowed = sum(
                            any(sig_final_flag_hist[_sig][-_vote_window:])
                            for _sig in _AD_SIGNALS
                            if ablation_config.enabled_signals.get(_sig, False)
                        )
                        is_alarm_raw = (
                            _active_signals_windowed
                            >= ablation_config.signal_vote_threshold
                        )

                    if not has_alarmed:
                        is_alarm_confirmed = is_alarm_raw
                        if is_alarm_confirmed:
                            has_alarmed = True
                    else:
                        is_alarm_confirmed = True

                    sample_anomaly_state.append(is_alarm_confirmed)
                    anomaly_scores.append(float(_active_signals))

                    # RCA: Cumulative Score — only accumulate AFTER the first
                    # confirmed anomaly alarm, optionally replaying rca_lookback
                    # steps that happened just before the alarm.
                    if not rca_started:
                        # Buffer every pre-alarm step so we can replay later
                        pre_alarm_buffer.append((start_idx, scores))

                        if is_alarm_confirmed:
                            # First alarm: replay the look-back window, then this step
                            rca_started = True
                            running_cum_scores = np.zeros_like(scores)
                            # Determine the index in the buffer from which to start
                            alarm_buf_idx = (
                                len(pre_alarm_buffer) - 1
                            )  # index of current step
                            lookback_buf_start = max(0, alarm_buf_idx - rca_lookback)
                            for _, past_scores in pre_alarm_buffer[lookback_buf_start:]:
                                running_cum_scores += past_scores
                    else:
                        running_cum_scores += scores

                    # Predicted Root Causes (Sort Descending)
                    # rc_indices are positions in self.node_registry (the stable global ordering)
                    # If no alarm has fired yet, running_cum_scores is None — fall back to the
                    # last step's raw scores so we still have a valid ranking.
                    _cum = (
                        running_cum_scores if running_cum_scores is not None else scores
                    )

                    # Per-node anomaly score: single scalar mean (one_scalar) or max-signal
                    anomaly_scores_max = _cum.mean(axis=1)  # [N]

                    if use_pagerank and len(self.node_registry) > 0:
                        try:
                            A, _ = build_microservice_graph(
                                self.name, self.node_registry
                            )
                            ranking = pagerank(
                                W=A,
                                anomaly_scores=anomaly_scores_max,
                                alpha=pagerank_alpha,
                            )
                            rc_indices = np.argsort(ranking)[::-1]
                        except Exception as e:
                            print(
                                f"PageRank ranking failed: {e}. Falling back to default ranking."
                            )
                            rc_indices = np.argsort(anomaly_scores_max)[::-1]
                    else:
                        rc_indices = np.argsort(anomaly_scores_max)[
                            ::-1
                        ]  # high score = anomaly

                    # Check RCA Accuracy — use stable registry for name lookup
                    true_rc_list = target_graph.get("root_cause", [None])
                    true_rc = (
                        true_rc_list[0]
                        if isinstance(true_rc_list, list)
                        else true_rc_list
                    )
                    node_names = (
                        self.node_registry
                    )  # stable list; index i == node_registry[i]

                    # Record Predicted RC (Top 1)
                    if node_names and rc_indices[0] < len(node_names):
                        pred_rc_name = node_names[rc_indices[0]]
                    else:
                        pred_rc_name = str(rc_indices[0])
                    sample_pred_rc.append(pred_rc_name)

                    # Update final RC indices for this step (will keep the last one after loop)
                    final_rc_indices = rc_indices

                    # --- Per-timestep AD labelling ---
                    ts_gt = (
                        1 if (t_fault is not None and current_step >= t_fault) else 0
                    )
                    ts_pred = 1 if is_alarm_confirmed else 0
                    y_det_true.append(ts_gt)
                    y_det_pred.append(ts_pred)

                    # Capture first alarm step regardless of t_fault (signed delay; abs taken when averaging)
                    if is_alarm_confirmed and detection_time is None:
                        detection_time = current_step

                    if t_fault is not None and current_step >= t_fault:
                        current_sample_fault_steps_gt += 1

                        if is_alarm_confirmed:
                            if not detected:
                                detected = True

                            # Check Top-K RCA
                            # top_nodes are the indices in rc_indices
                            top_nodes = rc_indices

                            if true_rc and node_names:
                                try:
                                    true_idx = node_names.index(true_rc)
                                    if true_idx in top_nodes[:1]:
                                        current_sample_hits_1 += 1
                                    if true_idx in top_nodes[:3]:
                                        current_sample_hits_3 += 1
                                    if true_idx in top_nodes[:5]:
                                        current_sample_hits_5 += 1
                                except ValueError:
                                    pass

                    # --- Per-step TP/FN/FP/TN for the table ---
                    if ts_gt == 1:
                        if ts_pred == 1:
                            per_fault_stats[fault_type]["tp"] += 1
                        else:
                            per_fault_stats[fault_type]["fn"] += 1
                    else:
                        if ts_pred == 1:
                            per_fault_stats[fault_type]["fp"] += 1
                        else:
                            per_fault_stats[fault_type]["tn"] += 1

                # End of Sequence Processing
                avg_sample_loss = np.mean(sample_losses) if sample_losses else 0.0
                per_fault_stats[fault_type]["sample_recon"].append(avg_sample_loss)

                # --- Golden-signal RCA (always computed, regardless of save_dir) ---
                _gs_ac1 = _gs_ac3 = _gs_ac5 = 0.0
                _gs_entropy = 0.0
                _gs_sample_data = None
                ref_graph = (
                    seq[t_fault]
                    if t_fault is not None and t_fault < len(seq)
                    else seq[-1]
                )
                rc_list = ref_graph.get("root_cause", [None])
                root_cause = rc_list[0] if isinstance(rc_list, list) else rc_list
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
                                # if _cat in _CATEGORY_WEIGHTS
                            }
                    # Trim loss_map to [detection - rca_lookback, end) so GS RCA
                    # only scores the post-detection (plus lookback) window.
                    if detection_time is not None:
                        _det_buf_idx = detection_time - window_size
                        _gs_start = max(0, _det_buf_idx - rca_lookback)
                        _gs_loss_map = np.stack(sample_loss_maps[_gs_start:], axis=0)
                    else:
                        _gs_loss_map = np.stack(sample_loss_maps, axis=0)
                    _gs_sample_data = {
                        "loss_map": _gs_loss_map,
                        "run": sample[0].run,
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
                        "signal_mean_history": {
                            s: list(sig_mean_hist[s]) for s in _AD_SIGNALS
                        },
                        "signal_std_history": {
                            s: list(sig_std_hist[s]) for s in _AD_SIGNALS
                        },
                        "signal_entropy_history": {
                            s: list(sig_entropy_hist[s]) for s in _AD_SIGNALS
                        },
                        "signal_raw_flags": {
                            s: list(sig_raw_flag_hist[s]) for s in _AD_SIGNALS
                        },
                        "signal_final_flags": {
                            s: list(sig_final_flag_hist[s]) for s in _AD_SIGNALS
                        },
                        "scalar_mean_history": (
                            list(scalar_mean_hist) if _one_scalar else []
                        ),
                        "scalar_std_history": (
                            list(scalar_std_hist) if _one_scalar else []
                        ),
                        "scalar_entropy_history": (
                            list(scalar_entropy_hist) if _one_scalar else []
                        ),
                    }
                    gs_result = gs_rank_root_causes(_gs_sample_data, ablation_config)
                    gs_ranked = gs_result["ranked_nodes"]
                    _gs_ac1 = 1.0 if root_cause in gs_ranked[:1] else 0.0
                    _gs_ac3 = 1.0 if root_cause in gs_ranked[:3] else 0.0
                    _gs_ac5 = 1.0 if root_cause in gs_ranked[:5] else 0.0
                    _gs_entropy = float(np.mean(list(gs_result["entropy"].values())))
                except Exception:
                    _gs_entropy = 0.0
                    pass
                per_fault_stats[fault_type]["gs_ac1"].append(_gs_ac1)
                per_fault_stats[fault_type]["gs_ac3"].append(_gs_ac3)
                per_fault_stats[fault_type]["gs_ac5"].append(_gs_ac5)
                per_fault_stats[fault_type]["gs_avg5"].append(
                    np.mean([_gs_ac1, _gs_ac3, _gs_ac5])
                )
                per_fault_stats[fault_type]["gs_entropy"].append(_gs_entropy)

                if node_loss_sequences is not None and _gs_sample_data is not None:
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
                            **_gs_sample_data,
                            "predictions": pred_arr,
                            "full_seq_input": input_arr,
                            "normalized_input": norm_input_arr,
                            "original_input": orig_input_arr,
                            "loss_map": seq_arr,
                        }
                        node_loss_sequences[fault_type].append(sample_data)
                    except Exception as e:
                        print(f"Error stacking for {fault_type}: {e}")

                s_ac1, s_ac3, s_ac5 = 0.0, 0.0, 0.0

                # RCA: evaluate on the last step's cumulative ranking
                if final_rc_indices is not None and true_rc and node_names:
                    try:
                        true_idx = node_names.index(true_rc)
                        if true_idx in final_rc_indices[:1]:
                            s_ac1 = 1.0
                        if true_idx in final_rc_indices[:3]:
                            s_ac3 = 1.0
                        if true_idx in final_rc_indices[:5]:
                            s_ac5 = 1.0
                    except ValueError:
                        pass

                per_fault_stats[fault_type]["sample_ac1"].append(s_ac1)
                per_fault_stats[fault_type]["sample_ac3"].append(s_ac3)
                per_fault_stats[fault_type]["sample_ac5"].append(s_ac5)

                # Per-sample TP/FN for the table (detection = at least one confirmed alarm in fault window)
                if detected:
                    # per_fault_stats[fault_type]['tp'] += 1  # DEPRECATED: now step-based
                    if detection_time is not None and t_fault is not None:
                        delay = (
                            detection_time - t_fault
                        )  # steps from fault injection to first alarm
                        per_fault_stats[fault_type]["delays"].append(delay)
                else:
                    # per_fault_stats[fault_type]['fn'] += 1  # DEPRECATED: now step-based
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
                        sample[0].run,
                        sample[0].root_cause,
                        len(seq),
                        current_sample_fault_steps_gt,
                        det_status,
                        d_val,
                        f"{avg_sample_loss:.4f}",
                        f"{s_ac1:.2f}",
                        f"{s_ac3:.2f}",
                        f"{s_ac5:.2f}",
                        f"{_gs_ac1:.2f}",
                        f"{_gs_ac3:.2f}",
                        f"{_gs_ac5:.2f}",
                    ]
                )

        # --- Reporting ---
        avg_rec_val = np.mean(recon_losses_norm) if recon_losses_norm else 0.0

        # ----- AD Metrics: per-timestep precision / recall / F1 -----
        if y_det_true and any(v > 0 for v in y_det_true):
            ad_prec, ad_rec, ad_f1, _ = precision_recall_fscore_support(
                y_det_true, y_det_pred, average="binary", zero_division=0
            )
        else:
            ad_prec = ad_rec = ad_f1 = 0.0

        # RCA Global (Average of per-sample averages)
        all_ac1 = []
        all_ac3 = []
        all_ac5 = []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal":
                all_ac1.extend(stats["sample_ac1"])
                all_ac3.extend(stats["sample_ac3"])
                all_ac5.extend(stats["sample_ac5"])

        rca_glob_1 = np.mean(all_ac1) if all_ac1 else 0.0
        rca_glob_3 = np.mean(all_ac3) if all_ac3 else 0.0
        rca_glob_5 = np.mean(all_ac5) if all_ac5 else 0.0
        rca_avg = np.mean([rca_glob_1, rca_glob_3, rca_glob_5])

        # Macro Avg@5: simple average of per-fault-type Avg@5 values
        fault_avg5_list = []
        gs_fault_avg5_list = []
        all_gs1, all_gs3, all_gs5 = [], [], []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal" and stats["sample_ac1"]:
                ft_ac1 = np.mean(stats["sample_ac1"])
                ft_ac3 = np.mean(stats["sample_ac3"])
                ft_ac5 = np.mean(stats["sample_ac5"])
                fault_avg5_list.append(np.mean([ft_ac1, ft_ac3, ft_ac5]))
            if f_type != "Normal" and stats["gs_ac1"]:
                all_gs1.extend(stats["gs_ac1"])
                all_gs3.extend(stats["gs_ac3"])
                all_gs5.extend(stats["gs_ac5"])
                gs_fault_avg5_list.append(
                    np.mean(
                        [
                            np.mean(stats["gs_ac1"]),
                            np.mean(stats["gs_ac3"]),
                            np.mean(stats["gs_ac5"]),
                        ]
                    )
                )
        rca_macro_avg = np.mean(fault_avg5_list) if fault_avg5_list else 0.0
        gs_glob_1 = np.mean(all_gs1) if all_gs1 else 0.0
        gs_glob_3 = np.mean(all_gs3) if all_gs3 else 0.0
        gs_glob_5 = np.mean(all_gs5) if all_gs5 else 0.0
        gs_avg = np.mean([gs_glob_1, gs_glob_3, gs_glob_5])
        gs_macro_avg = np.mean(gs_fault_avg5_list) if gs_fault_avg5_list else 0.0

        all_delays = []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal":
                all_delays.extend(stats["delays"])
        avg_delay_steps = (
            float(np.mean([abs(d) for d in all_delays])) if all_delays else 0.0
        )

        # --- Table Generation ---
        fault_rows = []
        normal_rows = []

        # Get stored training stats if available
        train_stats = getattr(
            self, "latest_train_metrics", {"counts": {}, "losses": {}}
        )

        for f_type, stats in per_fault_stats.items():
            # Get Training Stats for this Fault Type
            tr_count = train_stats["counts"].get(f_type, 0)
            tr_loss_val = train_stats["losses"].get(f_type, 0.0)
            tr_loss_str = f"{tr_loss_val:.4f}" if tr_count > 0 else "-"

            if f_type == "Normal":
                total_steps = stats["tp"] + stats["fn"] + stats["fp"] + stats["tn"]
                tp_r = stats["tp"] / total_steps if total_steps > 0 else 0.0
                fn_r = stats["fn"] / total_steps if total_steps > 0 else 0.0
                fp_r = stats["fp"] / total_steps if total_steps > 0 else 0.0
                tn_r = stats["tn"] / total_steps if total_steps > 0 else 0.0
                avg_l = np.mean(stats["sample_recon"]) if stats["sample_recon"] else 0.0
                normal_rows.append(
                    [
                        f_type,
                        tr_count,
                        tr_loss_str,
                        stats["count"],
                        f"{tp_r:.3f}",
                        f"{fn_r:.3f}",
                        f"{fp_r:.3f}",
                        f"{tn_r:.3f}",
                        f"{avg_l:.4f}",
                    ]
                )
            else:
                total_steps = stats["tp"] + stats["fn"] + stats["fp"] + stats["tn"]
                tp_r = stats["tp"] / total_steps if total_steps > 0 else 0.0
                fn_r = stats["fn"] / total_steps if total_steps > 0 else 0.0
                fp_r = stats["fp"] / total_steps if total_steps > 0 else 0.0
                tn_r = stats["tn"] / total_steps if total_steps > 0 else 0.0
                avg_d = (
                    np.mean([abs(d) for d in stats["delays"]])
                    if stats["delays"]
                    else 0.0
                )
                avg_l = np.mean(stats["sample_recon"]) if stats["sample_recon"] else 0.0

                ac1 = np.mean(stats["sample_ac1"]) if stats["sample_ac1"] else 0.0
                ac3 = np.mean(stats["sample_ac3"]) if stats["sample_ac3"] else 0.0
                ac5 = np.mean(stats["sample_ac5"]) if stats["sample_ac5"] else 0.0
                avg_at_5 = np.mean([ac1, ac3, ac5])

                gs1 = np.mean(stats["gs_ac1"]) if stats["gs_ac1"] else 0.0
                gs3 = np.mean(stats["gs_ac3"]) if stats["gs_ac3"] else 0.0
                gs5 = np.mean(stats["gs_ac5"]) if stats["gs_ac5"] else 0.0
                gs_avg5 = np.mean([gs1, gs3, gs5])
                gs_entropy = (
                    np.mean(stats["gs_entropy"]) if stats["gs_entropy"] else 0.0
                )

                fault_rows.append(
                    [
                        f_type,
                        tr_count,
                        tr_loss_str,
                        stats["count"],
                        f"{tp_r:.3f}",
                        f"{fn_r:.3f}",
                        f"{fp_r:.3f}",
                        f"{tn_r:.3f}",
                        f"{avg_d:.2f}",
                        f"{avg_l:.4f}",
                        f"{ac1:.2f}",
                        f"{ac3:.2f}",
                        f"{ac5:.2f}",
                        f"{avg_at_5:.2f}",
                        f"{gs1:.2f}",
                        f"{gs3:.2f}",
                        f"{gs5:.2f}",
                        f"{gs_avg5:.2f}",
                        f"{gs_entropy:.4f}",
                    ]
                )

        # --- Writing to File ---
        if log_file:
            with open(log_file, "a") as f:
                f.write(f"\n[{self.name} - {loader_name.upper()}] Evaluation Results\n")
                if "detailed_rows" in locals() and detailed_rows:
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
                        "GS@1",
                        "GS@3",
                        "GS@5",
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
                        "TP/Total",
                        "FN/Total",
                        "FP/Total",
                        "TN/Total",
                        "Avg Delay",
                        "Recon Loss",
                        "AC@1",
                        "AC@3",
                        "AC@5",
                        "Avg@5",
                        "GS@1",
                        "GS@3",
                        "GS@5",
                        "GS Avg@5",
                        "GS Entropy",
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
                        "TP/Total",
                        "FN/Total",
                        "FP/Total",
                        "TN/Total",
                        "Recon Loss",
                    ]
                    for r in normal_rows:
                        t2.add_row(r)
                    f.write(f"\n[Validation Results - Normal]\n{t2}\n")

        # --- Writing to CSV ---
        if csv_file:
            # Append detailed per-fault rows to the csv if provided
            colnames = [
                "Client",
                "Phase",
                "Fault Type",
                "Train #",
                "Train Loss",
                "Samples",
                "TP/Total",
                "FN/Total",
                "FP/Total",
                "TN/Total",
                "Avg Delay",
                "Recon Loss",
                "AC@1",
                "AC@3",
                "AC@5",
                "Avg@5",
                "GS@1",
                "GS@3",
                "GS@5",
                "GS Avg@5",
                "GS Entropy",
            ]
            all_eval_rows = []
            for r in fault_rows:
                all_eval_rows.append([self.name, loader_name] + r)
            for r in normal_rows:
                # Normal rows have fewer columns, pad the metric columns not defined for normal samples.
                all_eval_rows.append(
                    [self.name, loader_name]
                    + r
                    + ["N/A"] * (len(colnames) - 2 - len(r))
                )

            if all_eval_rows:
                df_eval = pd.DataFrame(all_eval_rows, columns=colnames)
                df_eval.to_csv(
                    csv_file, mode="a", header=not os.path.exists(csv_file), index=False
                )

        if node_loss_sequences:
            import pickle

            fname = os.path.join(
                save_dir, f"node_loss_map_{self.name}_{loader_name}.pkl"
            )
            try:
                with open(fname, "wb") as f:
                    pickle.dump(node_loss_sequences, f)
            except Exception as e:
                print(f"Failed to save node loss sequences: {e}")

        per_node_val_recon = {
            name: float(np.mean(losses)) if losses else float("inf")
            for name, losses in node_recon_losses_norm.items()
        }

        return {
            "val_rec_loss": avg_rec_val,
            "ad_f1_score": ad_f1,
            "ad_prec_score": ad_prec,
            "ad_rec_score": ad_rec,
            "avg_delay_steps": avg_delay_steps,
            "rca_acc": [rca_glob_1, rca_glob_3, rca_glob_5, rca_avg],
            "rca_macro_avg5": rca_macro_avg,
            "gs_rca_acc": [gs_glob_1, gs_glob_3, gs_glob_5, gs_avg],
            "gs_rca_macro_avg5": gs_macro_avg,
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
