import math
import re
import torch
import numpy as np
import torch.nn.functional as F
import os
import pandas as pd
from pathlib import Path
from typing import List
from sklearn.metrics import precision_recall_fscore_support
from prettytable import PrettyTable

from model.ablation import AblationConfig
from model.scoring import (
    zscore_hist,
    detect,
    first_true,
    rank_nodes,
    feature_topk_zscore,
    step_alarms,
)
from utils.utils import freq_to_seconds

# =============================================================================
# RECONSTRUCTION METHODS
# =============================================================================
#
# A reconstruction method turns one node model's raw forward() output into:
#   - a scalar training loss
#   - a per-timestep anomaly score (standardised per run in evaluate() via
#     model/scoring.py exactly the same way regardless of method)
#   - the predicted value trajectory ("mu")
#   - any extra per-timestep diagnostics worth persisting to the node-loss-map
#     (e.g. predictive std for a probabilistic method). Methods that don't
#     produce extra diagnostics simply declare no extra_field_names.
#
# This is what lets RCAClient train/evaluate stay identical for
# every model family — only the method used to turn model output into
# loss/score changes.


class ReconstructionMethod:
    extra_field_names: tuple = ()

    def __init__(self, horizon: int = 1):
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = horizon

    def _stack_horizon(self, target):
        """[T, F] -> [T - horizon + 1, horizon, F]: for every step t, the
        `horizon` ground-truth values starting at t."""
        return target.unfold(0, self.horizon, 1).permute(0, 2, 1)

    def compute(self, raw_output, target):
        """
        raw_output: whatever node_model(window) returned for one node,
                    covering ALL windows in the input sequence. Each window's
                    prediction covers `self.horizon` future steps.
        target: [T, F] ground-truth next-step values (T == num_windows - 1),
                the same 1-step-shifted slice used before horizon support —
                this method reshapes it into overlapping horizon-length
                windows internally via `_stack_horizon`.
        Returns:
            loss:  scalar tensor used for backprop, averaged over the horizon
            score: [T - horizon + 1] per-window anomaly score, averaged over
                   the horizon (and feature) dims so the scoring in
                   evaluate() is unaffected by horizon
            mu:    [T - horizon + 1, F] the next-step (h=0) prediction slice
                   — kept single-step so it still aligns 1:1 with the real
                   time axis for diagnostics/plotting (mu_h, plot_node_prediction)
            extra: dict[str, Tensor[T - horizon + 1, F]] additional
                   per-timestep diagnostics (also the h=0 slice), keyed by
                   the names in `extra_field_names`
        """
        raise NotImplementedError


class ProbabilisticMethod(ReconstructionMethod):
    """problstm: the node model predicts a per-timestep Gaussian (mu, cov)
    for each of the next `horizon` steps. Loss and anomaly score are both
    the Gaussian NLL, averaged over the horizon; the predictive std is
    persisted as an extra diagnostic (h=0 slice)."""

    extra_field_names = ("std_h",)

    def compute(self, raw_output, target):
        mu_full, cov_full = raw_output  # [W, horizon, F], [W, horizon, F, F]
        valid = target.shape[0] - self.horizon + 1
        mu, cov = mu_full[:valid], cov_full[:valid]
        target_h = self._stack_horizon(target)  # [valid, horizon, F]
        dist = torch.distributions.MultivariateNormal(loc=mu, covariance_matrix=cov)
        nll = -dist.log_prob(target_h)  # [valid, horizon]
        per_step = nll.mean(dim=-1)  # [valid] — averaged over horizon
        return nll.mean(), per_step, mu[:, 0, :], {"std_h": dist.stddev[:, 0, :]}


class DeterministicMethod(ReconstructionMethod):
    """lstm / gru / tcn: the node model predicts the next `horizon` feature
    vectors directly (one [B, horizon, F] tensor per window — see each
    model's forward() docstring in model/models.py). The anomaly score is
    the per-window MSE averaged over the horizon. The training loss is Huber
    (smooth L1) instead of raw MSE: unlike ProbabilisticMethod, where a large
    residual is tempered by the (clamped) predicted variance, a plain
    squared error has no such bound — one outlier window can spike the loss
    and blow the gradient up. Huber caps that growth to linear beyond
    delta=1.0 while staying identical to MSE near zero, without changing
    what's reported."""

    def compute(self, raw_output, target):
        valid = target.shape[0] - self.horizon + 1
        mu = raw_output[:valid]  # [valid, horizon, F]
        target_h = self._stack_horizon(target)  # [valid, horizon, F]
        se = (mu - target_h) ** 2
        per_step = se.mean(dim=(-2, -1))  # [valid] — averaged over horizon + feature
        loss = F.smooth_l1_loss(mu, target_h)
        return loss, per_step, mu[:, 0, :], {}


_RECON_METHODS = {
    "problstm": ProbabilisticMethod,
    "lstm": DeterministicMethod,
    "gru": DeterministicMethod,
    "tcn": DeterministicMethod,
    "transformer": DeterministicMethod,
}


def get_recon_method(model_name, horizon: int = 1):
    if model_name not in _RECON_METHODS:
        raise ValueError(
            f"No reconstruction method registered for model '{model_name}'. "
            f"RCAClient currently supports: {sorted(_RECON_METHODS)}."
        )
    return _RECON_METHODS[model_name](horizon)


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
        self.recon_method = get_recon_method(args.model, args.horizon)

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

        # Filled during the first local epoch only (see `if ep == 0` below);
        # kept outside the epoch loop so the last epoch does not wipe them.
        train_fault_counts = {}
        train_fault_losses = {}

        for ep in range(local_epoch):
            batch_loss_rec = 0
            batch_count = 0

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
                    if not feat_idx:
                        continue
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

    # ------------------------------------------------------------------
    # Inference (model only) — no detection, no RCA
    # ------------------------------------------------------------------
    def infer(self, loader_name="val"):
        """Run every node model over every sample of `loader_name` and yield
        one record per sample with the forecasts and per-step errors.

        This is the only place the models are executed at evaluation time.
        Nothing here depends on the scoring parameters (warm-up, thresholds,
        RCA window), so callers that only need the reconstruction error —
        model selection, hyper-parameter tuning — consume this directly via
        reconstruction_loss() and skip the scoring entirely.

        Record keys:
            sample_idx, sample, seq (on device), t_fault, onset_gt (index
            into the evaluable axis), node_info, present [N] bool,
            per_step_nll [T, N] (cpu), mu_h [T, N, F], extra_h {name: [T, N, F]}
        """
        for m in self.node_models.values():
            m.eval()
        device = self.args.device
        loader = self.dataLoader[loader_name]
        window_size = self.args.window_size
        num_registry = len(self.node_registry)

        with torch.no_grad():
            for sample_idx, sample in enumerate(loader):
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
                usable_len = seq.shape[0] - window_size - self.recon_method.horizon + 1

                mu_h = torch.zeros((usable_len, num_registry, seq.shape[2])).to(device)
                extra_h = {
                    key: torch.zeros((usable_len, num_registry, seq.shape[2])).to(
                        device
                    )
                    for key in self.recon_method.extra_field_names
                }
                per_step_nll = torch.zeros((usable_len, num_registry)).to(device)
                present = torch.zeros(num_registry, dtype=torch.bool)
                for reg_idx, node_name in enumerate(self.node_registry):
                    if node_name not in node_info:
                        continue  # absent from this run → zero error, masked by `present`
                    local_idx, _ = node_info[node_name]
                    node_model = self.node_models[node_name]
                    feat_idx = self.node_feature_indices[node_name]
                    if not feat_idx:
                        continue  # no available signal in this run's fitted feature axis
                    present[reg_idx] = True
                    raw_output = node_model(input_window[:, :, local_idx, feat_idx])
                    _, score, mu, extra = self.recon_method.compute(
                        raw_output, seq[window_size:, local_idx, feat_idx]
                    )
                    mu_h[:, reg_idx, feat_idx] = mu
                    for key, val in extra.items():
                        extra_h[key][:, reg_idx, feat_idx] = val
                    per_step_nll[:, reg_idx] = score

                yield {
                    "sample_idx": sample_idx,
                    "sample": sample,
                    "seq": seq,
                    "t_fault": t_fault,
                    "onset_gt": t_fault - window_size,
                    "node_info": node_info,
                    "present": present,
                    "per_step_nll": per_step_nll.cpu(),
                    "mu_h": mu_h,
                    "extra_h": extra_h,
                }

    def reconstruction_loss(self, loader_name="val", eval_from_step=None):
        """Pre-fault reconstruction error only — no detection, no RCA.

        eval_from_step: optional ABSOLUTE step index (into the raw sequence)
            from which the error is averaged, so that configurations with
            different window sizes are scored on the same stretch of every
            run rather than on whatever the window happened to leave. None
            averages over every evaluable pre-fault step.

        Returns {"val_rec_loss": float, "per_node_val_loss": {node: float}}
        where val_rec_loss is the mean per-step error over all present nodes
        and the selected pre-fault steps of every sample, and
        per_node_val_loss the same restricted to each node (inf for nodes
        never present).
        """
        window_size = self.args.window_size
        normal_parts = []
        node_parts: dict = {name: [] for name in self.node_registry}
        for rec in self.infer(loader_name):
            start = 0
            if eval_from_step is not None:
                start = max(0, int(eval_from_step) - window_size)
                if start >= rec["onset_gt"]:
                    raise ValueError(
                        f"eval_from_step={eval_from_step} leaves no pre-fault steps for "
                        f"{rec['sample'].root_cause}/{rec['sample'].fault_type}/"
                        f"{rec['sample'].run} (fault at {rec['t_fault']})"
                    )
            p = rec["per_step_nll"][start : rec["onset_gt"]]
            present = rec["present"]
            normal_parts.append(p[:, present].flatten())
            for reg_idx, name in enumerate(self.node_registry):
                if present[reg_idx]:
                    node_parts[name].append(p[:, reg_idx])
        if not normal_parts:
            raise RuntimeError(
                f"reconstruction_loss(): no samples in loader '{loader_name}'"
            )
        flat = torch.cat(normal_parts)
        return {
            "val_rec_loss": float(flat.mean()) if flat.numel() else 0.0,
            "per_node_val_loss": {
                name: (float(torch.cat(parts).mean()) if parts else float("inf"))
                for name, parts in node_parts.items()
            },
        }

    # ------------------------------------------------------------------
    # Full evaluation: inference + detection + RCA + reporting
    # ------------------------------------------------------------------
    def _trace_blame_config(self):
        """Configuration for exact-window, one-pass trace propagation."""
        from model.simple_trace_blame import SimpleTraceBlameConfig

        return SimpleTraceBlameConfig(
            window_steps=int(self.args.rca_window),
            propagation_share=float(self.args.tb_propagation_share),
            common_mode_min_edges=int(self.args.tb_min_edges_common_mode),
        )

    def _trace_blame_edge_summaries(self, sample, t_fault, onsets):
        """Read one raw trace and summarize all requested RCA onsets."""
        from pathlib import Path

        from preprocess.trace_edges import (
            build_window_edge_summaries,
            build_window_edge_summaries_from_parquet,
            read_inject_time,
        )

        if not onsets:
            raise ValueError("onsets must contain at least one RCA onset")
        window_size = int(self.args.window_size)
        horizon = int(self.args.horizon)
        step_offset = window_size + horizon - 1
        # Onsets are step indices; the edge tables are indexed in seconds
        # relative to injection.
        step_sec = freq_to_seconds(self.args.input_freq)
        onset_offsets = [
            int((int(onset) + step_offset - int(t_fault)) * step_sec) for onset in onsets
        ]
        window_sec = int(self.args.rca_window) * step_sec
        if self.name in {"AIOPS-2020", "GAIA", "RCABENCH-AA"}:
            by_offset = build_window_edge_summaries_from_parquet(
                edge_parquet=Path(sample.artifact_dir) / "trace_edges.parquet",
                onset_offsets_sec=onset_offsets,
                window_sec=window_sec,
                known_nodes=set(self.node_registry),
            )
        elif re.fullmatch(r"RE\d+-(TT|OB|SS)", self.name):
            case = f"{sample.root_cause}_{sample.fault_type}"
            case_dir = Path(self.args.datapath) / self.name / case / str(sample.run)
            by_offset = build_window_edge_summaries(
                trace_csv=case_dir / "traces.csv",
                inject_time=read_inject_time(case_dir),
                onset_offsets_sec=onset_offsets,
                window_sec=window_sec,
                known_nodes=set(self.node_registry),
            )
        else:
            raise ValueError(
                f"No trace-edge source is registered for dataset {self.name!r}"
            )
        return {
            int(onset): by_offset[offset]
            for onset, offset in zip(onsets, onset_offsets)
        }

    def _rank_nodes_trace_blame(self, z_raw, onset, present, edges):
        """Drop-in replacement using directly computed exact-window traces.

        Returns the same (order, probs, scores) triple, so every caller and every
        downstream metric stays unchanged.
        """
        from model.simple_trace_blame import rank_by_simple_trace_blame

        cfg = self._trace_blame_config()
        out = rank_by_simple_trace_blame(
            node_names=list(self.node_registry),
            z=z_raw.detach().cpu().numpy(),
            present=present.detach().cpu().numpy(),
            edge_stats=edges,
            onset_index=int(onset),
            rule=self.args.tb_rule,
            cfg=cfg,
        )
        idx_of = {n: i for i, n in enumerate(self.node_registry)}
        order = torch.tensor([idx_of[n] for n in out["ranked_nodes"]], dtype=torch.long)
        probs = torch.tensor(out["probabilities"], dtype=torch.float32)
        scores = torch.tensor(
            [out["scores"][n] for n in self.node_registry], dtype=torch.float32
        )
        return order, probs, scores

    def _rank_nodes_simple_pagerank(self, z_raw, onset, present, sample):
        """Rank with static-topology personalized PageRank for ablation."""
        from model.simple_pagerank import SimplePageRankConfig, rank_by_simple_pagerank

        cfg = SimplePageRankConfig(alpha=float(self.args.pagerank_alpha))
        topology_path = None
        if self.name in {"AIOPS-2020", "GAIA", "RCABENCH-AA"}:
            topology_path = Path(sample.artifact_dir).parents[1] / "topology_edges.csv"
        out = rank_by_simple_pagerank(
            node_names=list(self.node_registry),
            z=z_raw.detach().cpu().numpy(),
            present=present.detach().cpu().numpy(),
            onset_index=int(onset),
            window_steps=int(self.args.rca_window),
            dataset=self.name,
            cfg=cfg,
            topology_path=topology_path,
        )
        idx_of = {name: i for i, name in enumerate(self.node_registry)}
        order = torch.tensor(
            [idx_of[name] for name in out["ranked_nodes"]], dtype=torch.long
        )
        probs = torch.tensor(out["probabilities"], dtype=torch.float32)
        scores = torch.tensor(
            [out["scores"][name] for name in self.node_registry], dtype=torch.float32
        )
        return order, probs, scores

    def _registry_feature_error(self, seq, mu_h, node_info, present, usable_len):
        """Per-feature squared next-step error [T, N_registry, F] and the
        [N_registry, F] mask of features each node's model predicts."""
        window_size = int(self.args.window_size)
        num_features = seq.shape[2]
        feature_err = torch.zeros(
            (usable_len, len(self.node_registry), num_features), dtype=mu_h.dtype
        )
        feature_mask = torch.zeros(
            (len(self.node_registry), num_features), dtype=torch.bool
        )
        for reg_idx, node_name in enumerate(self.node_registry):
            if not present[reg_idx]:
                continue
            local_idx = node_info[node_name][0]
            feat_idx = self.node_feature_indices[node_name]
            target = seq[window_size : window_size + usable_len, local_idx, feat_idx]
            err = (mu_h[:, reg_idx, feat_idx] - target) ** 2
            feature_err[:, reg_idx, feat_idx] = err.detach().cpu()
            feature_mask[reg_idx, feat_idx] = True
        return feature_err, feature_mask

    def _rca_node_scores(self, z_raw, feature_err, feature_mask, present, onset):
        """[T, N] node evidence consumed by every ranker for an RCA onset."""
        if self.args.rca_score == "node_mean":
            return z_raw
        return feature_topk_zscore(
            feature_err,
            ref_end=int(onset),
            feature_mask=feature_mask,
            present=present,
            topk=int(self.args.rca_feature_topk),
            std_floor=float(self.args.rca_feature_std_floor),
        )

    def evaluate(
        self,
        loader_name="val",
        log_file=None,
        csv_file=None,
        save_dir=None,
    ):
        """
        Per-sample evaluation on top of infer().

        The per-step forecast error [T, N] is standardised per node against
        the run's own first `warmup_steps` steps (model/scoring.py).
          * Per-step prediction: after warm-up, each step is 1 iff at least
            node_alarm_count monitored services have log-error z > z_thresh
            at that step, else 0. These give MCC/F1/precision/recall and the
            FA rate.
          * Alarm: fires after persist_k consecutive above-threshold steps and
            latches. The first firing at or after injection is the detection
            (detection rate, delay) and the onset of triggered RCA; a firing
            before injection is reported as a false alarm but does not block it.
          * RCA (oracle): mean node evidence over rca_window steps after the
            ground-truth injection step. The evidence is the raw-error z
            (rca_score=node_mean) or the top-k per-feature error z against
            the steps before the onset (rca_score=feature_topk).
          * RCA (triggered): same score, but the window starts
            rca_pre_trigger_sec before the first alarm — no ground truth.
        """
        save_pickles = bool(getattr(self.args, "save_pickles", False))
        sample_diag_data = {} if save_pickles and save_dir else None

        window_size = self.args.window_size
        warmup = int(self.args.warmup_steps)
        min_normal = int(self.args.min_normal_eval_steps)
        z_thresh = float(self.args.z_thresh)
        persist_k = int(self.args.persist_k)
        node_alarm_count = int(self.args.node_alarm_count)
        std_floor = float(self.args.z_std_floor)
        rca_window = int(self.args.rca_window)
        use_blame = bool(self.args.use_trace_blame)
        use_pagerank = bool(self.args.use_pagerank)
        if use_blame and use_pagerank:
            raise ValueError(
                "use_trace_blame and use_pagerank cannot both be enabled"
            )
        rca_score = self.args.rca_score
        if rca_score not in ("node_mean", "feature_topk"):
            raise ValueError(
                f"rca_score must be 'node_mean' or 'feature_topk', got {rca_score!r}"
            )
        if rca_score == "feature_topk":
            if self.args.rca_feature_topk is None:
                raise ValueError("rca_feature_topk is required for rca_score='feature_topk'")
            if self.args.rca_feature_std_floor is None:
                raise ValueError(
                    "rca_feature_std_floor is required for rca_score='feature_topk'"
                )
        freq_s = freq_to_seconds(self.args.input_freq)
        pre_trigger_steps = int(
            math.ceil(float(self.args.rca_pre_trigger_sec) / freq_s)
        )

        per_fault_stats = {}
        y_det_true = []  # per-timestep ground truth (1 = fault period)
        y_det_pred = []  # per-timestep alarm state
        normal_nll = []
        node_nll_norm: dict = {name: [] for name in self.node_registry}
        detailed_rows = []

        for rec in self.infer(loader_name):
            sample = rec["sample"]
            seq = rec["seq"]
            sample_idx = rec["sample_idx"]
            t_fault = rec["t_fault"]
            onset_gt = rec["onset_gt"]
            node_info = rec["node_info"]
            present = rec["present"]
            per_step_nll = rec["per_step_nll"]
            mu_h = rec["mu_h"]
            extra_h = rec["extra_h"]
            usable_len = per_step_nll.shape[0]
            feature_names = sample.feature_names
            seq_labels = sample.y
            fault_type = sample.fault_type

            if fault_type not in per_fault_stats:
                per_fault_stats[fault_type] = {
                    "y_true": [],
                    "y_pred": [],
                    "delays": [],
                    "detected": [],
                    "fa_rate": [],
                    "rca_ac1": [],
                    "rca_ac3": [],
                    "rca_ac5": [],
                    "rca_avg5": [],
                    "trig_ac1": [],
                    "trig_ac3": [],
                    "trig_ac5": [],
                    "trig_avg5": [],
                    "sample_nll": [],
                    "count": 0,
                }
            per_fault_stats[fault_type]["count"] += 1

            if onset_gt - warmup < min_normal:
                raise ValueError(
                    f"{sample.root_cause}/{fault_type}/{sample.run}: only "
                    f"{onset_gt - warmup} normal steps remain after window_size="
                    f"{window_size} and warmup_steps={warmup} (fault at step "
                    f"{t_fault}); min_normal_eval_steps={min_normal}. Lower "
                    "window_size/warmup_steps or min_normal_eval_steps."
                )

            normal_nll.append(per_step_nll[:onset_gt][:, present].flatten())
            for reg_idx, _nn in enumerate(self.node_registry):
                if present[reg_idx]:
                    node_nll_norm[_nn].append(per_step_nll[:onset_gt, reg_idx])

            # --- Per-run self-calibrated scores ---
            z_log = zscore_hist(
                per_step_nll,
                warmup,
                present,
                log=self.args.ad_use_log_error,
                std_floor=std_floor,
                standardize_scale=self.args.ad_use_std_scale,
            )
            z_raw = zscore_hist(
                per_step_nll, warmup, present, log=False, std_floor=std_floor
            )
            feature_err = None
            feature_mask = None
            if rca_score == "feature_topk":
                feature_err, feature_mask = self._registry_feature_error(
                    seq, mu_h, node_info, present, usable_len
                )
            z_rca = self._rca_node_scores(
                z_raw, feature_err, feature_mask, present, onset_gt
            )

            # --- Detection ---
            service = torch.tensor(
                [
                    bool(node_info[name][1]) if name in node_info else False
                    for name in self.node_registry
                ],
                dtype=torch.bool,
                device=z_log.device,
            )
            # Per-step prediction: after warm-up calibration every step is
            # compared with z_thresh as it arrives (1 above, 0 otherwise).
            # These drive MCC/F1/precision/recall and the FA rate.
            monitored = service if self.args.ad_service_only else present.to(z_log.device)
            step_pred, stat = step_alarms(
                z_log,
                warmup,
                z_thresh,
                present.to(z_log.device),
                monitored,
                node_alarm_count,
            )
            # Alarm: fires after persist_k consecutive above-threshold steps and
            # stays latched. `trigger` marks every step at which the persistence
            # condition holds (unlatched); the first trigger at or after
            # injection is the detection and the onset of triggered RCA, so a
            # latched false alarm before injection is reported but does not
            # block detection of the fault.
            detect_kwargs = dict(
                service_only=self.args.ad_service_only,
                use_persistence=self.args.ad_use_persistence,
                use_quorum=self.args.ad_use_quorum,
            )
            alarm, _ = detect(
                z_log, warmup, z_thresh, persist_k, present.to(z_log.device),
                service, node_alarm_count,
                latch_broadcasts=self.args.ad_latch_broadcasts, **detect_kwargs,
            )
            trigger, _ = detect(
                z_log, warmup, z_thresh, persist_k, present.to(z_log.device),
                service, node_alarm_count, latch_broadcasts=False, **detect_kwargs,
            )
            first_alarm = first_true(trigger)
            post_alarm = first_true(trigger, onset_gt)
            detected = post_alarm is not None
            delay = (post_alarm - onset_gt) if detected else None
            pre_window = step_pred[warmup:onset_gt]
            fa_rate = float(pre_window.float().mean()) if pre_window.numel() else 0.0
            false_alarm_before = first_alarm is not None and first_alarm < onset_gt

            trace_edges_by_onset = None
            if use_blame:
                trace_onsets = [onset_gt]
                if post_alarm is not None:
                    candidate = max(warmup, post_alarm - pre_trigger_steps)
                    if candidate not in trace_onsets:
                        trace_onsets.append(candidate)
                trace_edges_by_onset = self._trace_blame_edge_summaries(
                    sample, t_fault, trace_onsets
                )

            # --- RCA (oracle onset) ---
            root_cause = sample.root_cause
            if use_blame:
                order, probs, scores = self._rank_nodes_trace_blame(
                    z_rca, onset_gt, present, trace_edges_by_onset[onset_gt]
                )
            elif use_pagerank:
                order, probs, scores = self._rank_nodes_simple_pagerank(
                    z_rca, onset_gt, present, sample
                )
            else:
                order, probs, scores = rank_nodes(z_rca, onset_gt, rca_window, present)
            ranked_names = [self.node_registry[i] for i in order.tolist()]
            _rca_ac1 = 1.0 if root_cause in ranked_names[:1] else 0.0
            _rca_ac3 = 1.0 if root_cause in ranked_names[:3] else 0.0
            _rca_ac5 = 1.0 if root_cause in ranked_names[:5] else 0.0

            # --- RCA (triggered onset: first alarm after injection minus pre-trigger lead) ---
            trig_ranked_names = []
            trig_onset = None
            _trig_ac1 = _trig_ac3 = _trig_ac5 = 0.0
            if post_alarm is not None:
                trig_onset = max(warmup, post_alarm - pre_trigger_steps)
                z_trig = self._rca_node_scores(
                    z_raw, feature_err, feature_mask, present, trig_onset
                )
                if use_blame:
                    t_order, _, _ = self._rank_nodes_trace_blame(
                        z_trig,
                        trig_onset,
                        present,
                        trace_edges_by_onset[trig_onset],
                    )
                elif use_pagerank:
                    t_order, _, _ = self._rank_nodes_simple_pagerank(
                        z_trig, trig_onset, present, sample
                    )
                else:
                    t_order, _, _ = rank_nodes(z_trig, trig_onset, rca_window, present)
                trig_ranked_names = [self.node_registry[i] for i in t_order.tolist()]
                _trig_ac1 = 1.0 if root_cause in trig_ranked_names[:1] else 0.0
                _trig_ac3 = 1.0 if root_cause in trig_ranked_names[:3] else 0.0
                _trig_ac5 = 1.0 if root_cause in trig_ranked_names[:5] else 0.0

            # --- Bookkeeping ---
            avg_sample_nll = per_step_nll[:, present].mean()
            st = per_fault_stats[fault_type]
            st["sample_nll"].append(avg_sample_nll)
            st["rca_ac1"].append(_rca_ac1)
            st["rca_ac3"].append(_rca_ac3)
            st["rca_ac5"].append(_rca_ac5)
            st["rca_avg5"].append(np.mean([_rca_ac1, _rca_ac3, _rca_ac5]))
            st["trig_ac1"].append(_trig_ac1)
            st["trig_ac3"].append(_trig_ac3)
            st["trig_ac5"].append(_trig_ac5)
            st["trig_avg5"].append(np.mean([_trig_ac1, _trig_ac3, _trig_ac5]))
            st["detected"].append(1.0 if detected else 0.0)
            st["fa_rate"].append(fa_rate)
            if detected:
                st["delays"].append(delay)

            # Per-timestep labels/predictions over the evaluable axis.
            processed_labels = (
                (seq_labels[window_size : window_size + usable_len] == 1)
                .long()
                .tolist()
            )
            sample_pred = step_pred.long().tolist()
            # Class-balance PER SAMPLE: keep the whole post-warm-up normal
            # period and the same number of fault steps from the fault
            # onset, so precision/recall/F1 are not dominated by the long
            # fault tail and the alarm onset is never trimmed away.
            bal_true, bal_pred = balance_sample_labels(
                processed_labels, sample_pred, warmup, onset_gt
            )
            y_det_true.extend(bal_true)
            y_det_pred.extend(bal_pred)
            st["y_true"].extend(bal_true)
            st["y_pred"].extend(bal_pred)
            current_sample_fault_steps_gt = int(sum(processed_labels))

            if sample_diag_data is not None:
                if fault_type not in sample_diag_data:
                    sample_diag_data[fault_type] = []
                diag_entry = {
                    "sample_idx": sample_idx,
                    "run": sample.run,
                    "root_cause": sample.root_cause,
                    "fault_type": fault_type,
                    "t_fault": t_fault,
                    "detection_time": (post_alarm + window_size) if detected else None,
                    "first_alarm": (
                        (first_alarm + window_size) if first_alarm is not None else None
                    ),
                    "trig_onset": (
                        (trig_onset + window_size) if trig_onset is not None else None
                    ),
                    "node_names": list(self.node_registry),
                    "feature_names": feature_names,
                    "input_data": seq.detach().cpu().numpy(),
                    "node_info": node_info,
                    "mu_h": mu_h.detach().cpu().numpy(),
                    "per_step_nll": per_step_nll.numpy(),
                    "z_log_hist": z_log.numpy(),
                    "z_raw_hist": z_raw.numpy(),
                    "z_rca_hist": z_rca.numpy(),
                    "alarm": alarm.numpy(),
                    "step_pred": step_pred.numpy(),
                    "detect_stat": stat.numpy(),
                    "labels": np.array(processed_labels, dtype=np.int8),
                    "rc_ranking_order": ranked_names,
                    "rc_ranking_probs": probs.numpy().astype(np.float32),
                    "rc_scores": scores.numpy().astype(np.float32),
                    "trig_ranking_order": trig_ranked_names,
                    "ac1": _rca_ac1,
                    "ac3": _rca_ac3,
                    "ac5": _rca_ac5,
                    "trig_ac1": _trig_ac1,
                    "trig_ac3": _trig_ac3,
                    "trig_ac5": _trig_ac5,
                }
                for key, val in extra_h.items():
                    diag_entry[key] = val.detach().cpu().numpy()
                sample_diag_data[fault_type].append(diag_entry)

            if detected:
                det_status = "TP"
            elif false_alarm_before:
                det_status = "FA"  # alarm(s) before the fault, none after
            else:
                det_status = "FN"
            detailed_rows.append(
                [
                    sample_idx,
                    fault_type,
                    sample.run,
                    sample.root_cause,
                    len(seq),
                    current_sample_fault_steps_gt,
                    det_status,
                    delay if detected else "-",
                    "yes" if false_alarm_before else "no",
                    f"{fa_rate:.3f}",
                    f"{avg_sample_nll:.4f}",
                    f"{_rca_ac1:.0f}",
                    f"{_rca_ac3:.0f}",
                    f"{_rca_ac5:.0f}",
                    f"{_trig_ac1:.0f}",
                    f"{_trig_ac3:.0f}",
                    f"{_trig_ac5:.0f}",
                ]
            )

        # --- Reporting ---
        normal_nll_flat = (
            torch.cat([t for t in normal_nll if t.numel() > 0]).numpy()
            if any(t.numel() > 0 for t in normal_nll)
            else np.array([])
        )
        glob = generate_global_statistics(
            normal_nll_flat, y_det_true, y_det_pred, per_fault_stats
        )

        train_stats = getattr(
            self, "latest_train_metrics", {"counts": {}, "losses": {}}
        )
        normal_rows, fault_rows = generate_report_table(per_fault_stats, train_stats)
        if log_file:
            write_log(
                self.name, log_file, loader_name, detailed_rows, fault_rows, normal_rows
            )
        if csv_file:
            write_csv_file(self.name, csv_file, loader_name, fault_rows, normal_rows)
        if sample_diag_data:
            save_node_loss_map(
                self.name,
                loader_name,
                save_dir,
                sample_diag_data,
                node_registry=self.node_registry,
                node_feature_indices=self.node_feature_indices,
                horizon=self.recon_method.horizon,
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
            "val_rec_loss": glob["avg_rec_val"],
            "ad_f1_score": glob["ad_f1"],
            "ad_prec_score": glob["ad_prec"],
            "ad_rec_score": glob["ad_rec"],
            "avg_delay_steps": glob["avg_delay_steps"],
            "det_rate": glob["det_rate"],
            "fa_rate": glob["fa_rate"],
            "rca_acc": [
                glob["rca_glob_1"],
                glob["rca_glob_3"],
                glob["rca_glob_5"],
                glob["rca_avg"],
            ],
            "rca_macro_avg5": glob["rca_macro_avg"],
            "trig_acc": [
                glob["trig_glob_1"],
                glob["trig_glob_3"],
                glob["trig_glob_5"],
                glob["trig_avg"],
            ],
            "trig_macro_avg5": glob["trig_macro_avg"],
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


DETAILED_FIELDS = [
    "ID",
    "Fault",
    "Run",
    "Root Cause",
    "Len",
    "F-Steps",
    "Status",
    "Delay",
    "FA before",
    "FA rate",
    "Recon",
    "AC@1",
    "AC@3",
    "AC@5",
    "AC@1 trig",
    "AC@3 trig",
    "AC@5 trig",
]

FAULT_FIELDS = [
    "Fault Type",
    "Train #",
    "Train Loss",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "MCC",
    "F1",
    "Prec",
    "Rec",
    "Det Rate",
    "FA Rate",
    "Avg Delay",
    "Recon Loss",
    "AC@1",
    "AC@3",
    "AC@5",
    "Avg@5",
    "AC@1 trig",
    "AC@3 trig",
    "AC@5 trig",
    "Avg@5 trig",
]

NORMAL_FIELDS = [
    "Type",
    "Train #",
    "Train Loss",
    "Samples",
    "TP",
    "FN",
    "FP",
    "TN",
    "MCC",
    "F1",
    "Prec",
    "Rec",
    "Recon Loss",
]


def write_log(name, log_file, loader_name, detailed_rows, fault_rows, normal_rows):
    with open(log_file, "a") as f:
        f.write(f"\n[{name} - {loader_name.upper()}] Evaluation Results\n")
        if detailed_rows:
            t_det = PrettyTable()
            t_det.field_names = DETAILED_FIELDS
            for r in detailed_rows:
                t_det.add_row(r)
            f.write(f"\n[Detailed Sample Results]\n{t_det}\n")

        if fault_rows:
            t = PrettyTable()
            t.field_names = FAULT_FIELDS
            for r in fault_rows:
                t.add_row(r)
            f.write(f"\n[Validation Results - Faults]\n{t}\n")

        if normal_rows:
            t2 = PrettyTable()
            t2.field_names = NORMAL_FIELDS
            for r in normal_rows:
                t2.add_row(r)
            f.write(f"\n[Validation Results - Normal]\n{t2}\n")


def write_csv_file(name, csv_file, loader_name, fault_rows, normal_rows):
    colnames = ["Client", "Phase"] + FAULT_FIELDS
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
    horizon=1,
):
    """Write the per-sample reporting data (mu_h, std_h, per_step_nll,
    z_log_hist, z_raw_hist, alarm, RCA ranking, ...) to a single HDF5 file, grouped
    /{fault_type}/{sample_idx}/. Arrays are stored as datasets; everything
    else (run id, ground truth, ranking order, ...) as JSON-encoded attrs.

    `horizon` (also written as a file-level attr) is the prediction horizon
    the model was trained/evaluated with. mu_h/std_h/per_step_nll here are
    already the h=0 (next-step) slice — see ReconstructionMethod.compute —
    so they still align 1:1 with the real time axis, but the usable length is
    `seq_len - window_size - horizon + 1` rather than `seq_len - window_size`:
    when deriving window_size from shapes (e.g.
    `input_data.shape[0] - mu_h.shape[0]`), add back `horizon - 1` to recover
    the true window_size.

    Two index spaces coexist in this file and are NOT interchangeable:
      - registry index (0..len(node_registry)-1): axis 1 of mu_h/std_h/
        per_step_nll/z_log_hist/z_raw_hist. Position of a node
        in the sorted,
        SERVICE-nodes-only `node_registry` (this is the "node_names" attr
        already written per sample, and is also written once at the file
        root below for direct lookup without opening a sample group).
      - local/graph index (node_info[name][0]): axis 1 of input_data. Indexes
        into THIS SAMPLE's service-node-only node list (infra nodes are
        dropped from `x` upstream), which is why it can still disagree with
        the registry index and have a different length (this sample may be
        missing service nodes present elsewhere in `node_registry`).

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
        "z_log_hist",
        "z_raw_hist",
        "z_rca_hist",
        "alarm",
        "step_pred",
        "detect_stat",
        "rc_scores",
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
        "trig_ranking_order",
        "first_alarm",
        "trig_onset",
        "ac1",
        "ac3",
        "ac5",
        "trig_ac1",
        "trig_ac3",
        "trig_ac5",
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
        f.attrs["horizon"] = horizon

        for fault_type, samples in node_loss_sequences.items():
            fault_group = f.create_group(fault_type)
            for sample_data in samples:
                grp = fault_group.create_group(str(sample_data["sample_idx"]))
                for key in _BASE_ARRAY_KEYS:
                    grp.create_dataset(key, data=sample_data[key], compression="gzip")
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
                grp.attrs["trig_ranking_order"] = json.dumps(
                    sample_data["trig_ranking_order"]
                )
                grp.attrs["first_alarm"] = (
                    sample_data["first_alarm"]
                    if sample_data["first_alarm"] is not None
                    else -1
                )
                grp.attrs["trig_onset"] = (
                    sample_data["trig_onset"]
                    if sample_data["trig_onset"] is not None
                    else -1
                )
                for key in ("ac1", "ac3", "ac5", "trig_ac1", "trig_ac3", "trig_ac5"):
                    grp.attrs[key] = sample_data[key]


def balance_sample_labels(y_true, y_pred, warmup, onset):
    """Per-sample class balancing on the evaluable axis.

    Keeps every post-warm-up normal step [warmup, onset) and the same number
    of fault steps starting at `onset` (fewer if the run is shorter). Fault
    steps beyond that are dropped, so the two classes have equal weight
    without ever removing the alarm onset."""
    n_normal = onset - warmup
    if n_normal <= 0:
        raise ValueError(f"warmup={warmup} must be before onset={onset}")
    end = min(len(y_true), onset + n_normal)
    return list(y_true[warmup:end]), list(y_pred[warmup:end])


def compute_classification_stats(y_true, y_pred):
    """TP/FN/FP/TN, MCC and precision/recall/F1 on the (already per-sample
    balanced) per-timestep labels."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    mcc_d = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (tp * tn - fp * fn) / (mcc_d**0.5) if mcc_d > 0 else 0.0

    if len(np.unique(y_true)) > 1:
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
    else:
        prec = rec = f1 = 0.0

    return tp, fn, fp, tn, mcc, float(prec), float(rec), float(f1)


def generate_report_table(per_fault_stats, train_stats):
    fault_rows = []
    normal_rows = []
    for f_type, stats in per_fault_stats.items():
        tr_count = train_stats["counts"].get(f_type, 0)
        tr_loss_val = train_stats["losses"].get(f_type, 0.0)
        tr_loss_str = f"{tr_loss_val:.4f}" if tr_count > 0 else "-"

        _tp, _fn, _fp, _tn, _mcc, _prec, _rec, _f1 = compute_classification_stats(
            stats["y_true"], stats["y_pred"]
        )
        avg_l = np.mean(stats["sample_nll"]) if stats["sample_nll"] else 0.0

        if f_type == "Normal":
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
                    f"{_f1:.3f}",
                    f"{_prec:.3f}",
                    f"{_rec:.3f}",
                    f"{avg_l:.4f}",
                ]
            )
            continue

        # Avg delay over detected samples only; Det Rate says how many were detected.
        avg_d = np.mean(stats["delays"]) if stats["delays"] else 0.0
        det_rate = np.mean(stats["detected"]) if stats["detected"] else 0.0
        fa_rate = np.mean(stats["fa_rate"]) if stats["fa_rate"] else 0.0

        ac1 = np.mean(stats["rca_ac1"]) if stats["rca_ac1"] else 0.0
        ac3 = np.mean(stats["rca_ac3"]) if stats["rca_ac3"] else 0.0
        ac5 = np.mean(stats["rca_ac5"]) if stats["rca_ac5"] else 0.0
        t1 = np.mean(stats["trig_ac1"]) if stats["trig_ac1"] else 0.0
        t3 = np.mean(stats["trig_ac3"]) if stats["trig_ac3"] else 0.0
        t5 = np.mean(stats["trig_ac5"]) if stats["trig_ac5"] else 0.0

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
                f"{_f1:.3f}",
                f"{_prec:.3f}",
                f"{_rec:.3f}",
                f"{det_rate:.2f}",
                f"{fa_rate:.3f}",
                f"{avg_d:.2f}",
                f"{avg_l:.4f}",
                f"{ac1:.2f}",
                f"{ac3:.2f}",
                f"{ac5:.2f}",
                f"{np.mean([ac1, ac3, ac5]):.2f}",
                f"{t1:.2f}",
                f"{t3:.2f}",
                f"{t5:.2f}",
                f"{np.mean([t1, t3, t5]):.2f}",
            ]
        )
    return normal_rows, fault_rows


def generate_global_statistics(
    recon_losses_norm, y_det_true, y_det_pred, per_fault_stats
):
    """Dataset-level summary. RCA AC@k are means over all fault samples;
    the macro variants average the per-fault-type Avg@5 values."""
    avg_rec_val = (
        float(np.mean(recon_losses_norm)) if len(recon_losses_norm) > 0 else 0.0
    )

    if y_det_true and any(v > 0 for v in y_det_true):
        ad_prec, ad_rec, ad_f1, _ = precision_recall_fscore_support(
            y_det_true, y_det_pred, average="binary", zero_division=0
        )
    else:
        ad_prec = ad_rec = ad_f1 = 0.0

    def _pool(key):
        vals = []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal":
                vals.extend(stats[key])
        return vals

    def _macro(k1, k3, k5):
        per_type = []
        for f_type, stats in per_fault_stats.items():
            if f_type != "Normal" and stats[k1]:
                per_type.append(
                    np.mean(
                        [np.mean(stats[k1]), np.mean(stats[k3]), np.mean(stats[k5])]
                    )
                )
        return float(np.mean(per_type)) if per_type else 0.0

    def _mean(vals):
        return float(np.mean(vals)) if vals else 0.0

    rca_glob_1 = _mean(_pool("rca_ac1"))
    rca_glob_3 = _mean(_pool("rca_ac3"))
    rca_glob_5 = _mean(_pool("rca_ac5"))
    trig_glob_1 = _mean(_pool("trig_ac1"))
    trig_glob_3 = _mean(_pool("trig_ac3"))
    trig_glob_5 = _mean(_pool("trig_ac5"))

    return {
        "avg_rec_val": avg_rec_val,
        "ad_f1": float(ad_f1),
        "ad_prec": float(ad_prec),
        "ad_rec": float(ad_rec),
        "avg_delay_steps": _mean(_pool("delays")),
        "det_rate": _mean(_pool("detected")),
        "fa_rate": _mean(_pool("fa_rate")),
        "rca_glob_1": rca_glob_1,
        "rca_glob_3": rca_glob_3,
        "rca_glob_5": rca_glob_5,
        "rca_avg": float(np.mean([rca_glob_1, rca_glob_3, rca_glob_5])),
        "rca_macro_avg": _macro("rca_ac1", "rca_ac3", "rca_ac5"),
        "trig_glob_1": trig_glob_1,
        "trig_glob_3": trig_glob_3,
        "trig_glob_5": trig_glob_5,
        "trig_avg": float(np.mean([trig_glob_1, trig_glob_3, trig_glob_5])),
        "trig_macro_avg": _macro("trig_ac1", "trig_ac3", "trig_ac5"),
    }


def _build_transition_matrix(graph, N, dtype, device):
    """Row-normalize `graph` [N,N] into a PageRank transition matrix, falling
    back to a fully-connected graph (no self-links) when `graph` is None and
    to a uniform row when a node has no outgoing edges."""
    if graph is None:
        graph = torch.ones(N, N, dtype=dtype, device=device)
        graph.fill_diagonal_(0)
    else:
        if graph.shape != (N, N):
            raise ValueError(f"graph must have shape [{N}, {N}], " f"got {graph.shape}")
        graph = graph.to(device=device, dtype=dtype)

    row_sum = graph.sum(dim=1, keepdim=True)
    return torch.where(
        row_sum > 0,
        graph / row_sum,
        torch.ones_like(graph) / N,
    )


def _power_iterate_pagerank(transition, personalization, alpha, max_iter=100, tol=1e-8):
    """Personalized PageRank power iteration; returns the normalized
    stationary vector."""
    pagerank = personalization.clone()
    for _ in range(max_iter):
        new_pagerank = alpha * transition.T @ pagerank + (1 - alpha) * personalization
        if torch.max(torch.abs(new_pagerank - pagerank)) < tol:
            pagerank = new_pagerank
            break
        pagerank = new_pagerank
    return pagerank / pagerank.sum()


def find_root_cause(calibrated_nll_hist, alpha, graph, time_injected):
    """
    calibrated_nll_hist [T,N], the FULL calibrated NLL trajectory of nlls (not
        truncated to any detection window)
    alpha: float, pagerank dump factor
    graph: [N,N] matrix, adjacency matrix of dependancy graph, if not available assume fully connected
    time_injected: int, ground-truth fault injection step (index into
        calibrated_nll_hist) used as the anomaly onset every node's series is
        split on

    returns: sorted list of nodes based on theri probability of root cause along with the value

    """
    T, N = calibrated_nll_hist.shape

    if not (0 <= time_injected <= T):
        raise ValueError(f"time_injected must be within [0, {T}], got {time_injected}")

    transition = _build_transition_matrix(
        graph, N, calibrated_nll_hist.dtype, calibrated_nll_hist.device
    )

    # ---------------------------------------------------------
    # Per-node anomaly score: at each post-onset step, scale the
    # current loss against the median prefault (before-onset) loss,
    # then aggregate the per-step scores into a single node score.
    # ---------------------------------------------------------

    before = calibrated_nll_hist[:time_injected]
    after = calibrated_nll_hist[time_injected:]

    before_level = before.median(dim=0).values if before.shape[0] > 0 else None

    if before_level is None:
        raise ValueError(
            "time_injected leaves no 'before' segment; cannot compute a scale"
        )
    if after.shape[0] == 0:
        raise ValueError(
            "time_injected leaves no 'after' segment; cannot compute a scale"
        )

    # [T_after, N] ratio of current loss to prefault median loss, one score
    # per post-onset step rather than a single score for the whole fault.
    per_step_scores = after / before_level

    scores = per_step_scores.mean(dim=0)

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

    pagerank = _power_iterate_pagerank(transition, personalization, alpha)

    # Sort nodes by PageRank
    probabilities, nodes = torch.sort(
        pagerank,
        descending=True,
    )

    root_causes = [
        (node.item(), probability.item())
        for node, probability in zip(nodes, probabilities)
    ]

    return root_causes, pagerank


def find_root_cause_over_time(calibrated_nll_hist, alpha, graph, time_injected):
    """
    Same personalized-PageRank root-cause scoring as `find_root_cause`, but
    projected through time instead of collapsed into one ranking: each
    post-onset timestep's per-node score (that step's calibrated NLL over
    the prefault median, undiluted by averaging across the whole fault
    window) seeds its own power iteration, so the returned trajectory shows
    how the PageRank mass over nodes shifts step by step as the fault
    unfolds.

    calibrated_nll_hist [T,N], the FULL calibrated NLL trajectory (not
        truncated to any detection window)
    alpha: float, pagerank damping factor
    graph: [N,N] adjacency matrix of the dependency graph, or None to assume
        fully connected
    time_injected: int, ground-truth fault injection step (index into
        calibrated_nll_hist) every node's series is split on

    returns: pagerank_hist [T,N] tensor — zero for steps before
        time_injected (no fault to attribute yet), one PageRank vector per
        step from time_injected onward.
    """
    T, N = calibrated_nll_hist.shape

    if not (0 <= time_injected <= T):
        raise ValueError(f"time_injected must be within [0, {T}], got {time_injected}")

    transition = _build_transition_matrix(
        graph, N, calibrated_nll_hist.dtype, calibrated_nll_hist.device
    )

    before = calibrated_nll_hist[:time_injected]
    after = calibrated_nll_hist[time_injected:]

    before_level = before.median(dim=0).values if before.shape[0] > 0 else None

    if before_level is None:
        raise ValueError(
            "time_injected leaves no 'before' segment; cannot compute a scale"
        )
    if after.shape[0] == 0:
        raise ValueError(
            "time_injected leaves no 'after' segment; cannot compute a scale"
        )

    # [T_after, N] ratio of current loss to prefault median loss, one score
    # per post-onset step (not averaged, unlike find_root_cause's `scores`).
    per_step_scores = after / before_level

    pagerank_hist = torch.zeros(
        (T, N), dtype=calibrated_nll_hist.dtype, device=calibrated_nll_hist.device
    )
    for step, scores in enumerate(per_step_scores):
        score_sum = scores.sum()
        personalization = (
            scores / score_sum if score_sum > 0 else torch.ones_like(scores) / N
        )
        pagerank_hist[time_injected + step] = _power_iterate_pagerank(
            transition, personalization, alpha
        )

    return pagerank_hist
